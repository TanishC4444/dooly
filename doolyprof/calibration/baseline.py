"""CPU replay over the exact padded baseline; stale residuals get a new identity."""
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
from .records import canonical, digest, deployment_key, positive, replay, validate_measurement, validate_scheduler, save_residual


class IncompletePrediction(BaseException):
    """Cannot be swallowed by the simulator's permissive operation fallbacks."""


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def source_identity():
    import subprocess
    root = Path(__file__).resolve().parents[2]
    paths = sorted(p for folder in ('doolyprof', 'doolysim') for p in (root/folder).rglob('*.py') if '__pycache__' not in p.parts)
    tree = digest({str(p.relative_to(root)): file_hash(p) for p in paths})
    try:
        commit = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        from doolyprof.profiler.db import _revision
        commit = _revision(str(root/'doolyprof')) or 'unavailable'
    return dict(commit=commit, python_tree_sha256=tree)


def make_predictor(db, cache_dir, measurement):
    validate_measurement(measurement)
    import torch
    from doolysim.core.simulation_predictor import SimulationPredictor
    from doolysim.core.padding_policy import PaddingPolicy, PaddingAwarePredictor
    d = measurement['deployment']
    base = SimulationPredictor(model_name=d['model'], tensor_parallel_size=d['tp'], dtype=getattr(torch, d['dtype']),
        backend=d['backend'], vllm_config=None, cache_dir=str(cache_dir), db_path=str(db),
        device=d['device'], engine=d['engine'], topology=d.get('topology'), fallback_duration_ms=float('nan'))
    policy = PaddingPolicy(tuple(measurement['capture_sizes']), tuple(d['padding_operation_keys']))
    wrapper = PaddingAwarePredictor(base, policy)
    files = sorted(Path(cache_dir).glob('*_predictions.csv'))
    if not files:
        raise ValueError('Generate operation prediction tables before computing residuals')
    inventory = dict(operations=sorted((op, sig, count) for (op, sig), count in base.model_operations.items()),
                     collectives=base.model_collectives, configs=sorted(((list(k),v) for k,v in base.collective_configs.items()),key=canonical),
                     context_split=sorted(base.context_split_ops))
    identity = dict(schema_version=1, padding=True, deployment_key=deployment_key(d),
        capture_sizes=list(policy.capture_sizes), operation_keys=list(policy.operation_keys),
        cache_sha256=digest({p.name: file_hash(p) for p in files}), inventory_sha256=digest(inventory),
        simulator_source=source_identity(),
        timing_cache_provenance='Existing operation tables retain their own provenance; separate full-model probes do not relabel legacy operation timings')
    return base, wrapper, identity


def predict_strict(base, padded, measurement, *, require_evidence=True, step_id=-1):
    if require_evidence:
        validate_measurement(measurement)
    else:
        # Future CPU predictions have no measured runtime or device trace.
        # The calibrated deployment/policy is already fixed by the artifact.
        validate_scheduler(measurement['scheduler'])
        if type(measurement['graph_eligible']) is not bool:
            raise ValueError('Need dispatcher-derived graph eligibility')
        if padded.policy.resolve(measurement['scheduler']['total_tokens'],eligible=measurement['graph_eligible'])!=measurement['physical_rows']:
            raise ValueError('Prediction rows disagree with the padding policy')
    s = measurement['scheduler']; calls = set()
    expected = set()
    for op, sig in base.model_operations:
        if (op, sig) in base.context_split_ops:
            if s['prefill']: expected.add(f'{op}_prefill_{sig[:8]}')
            if s['decode']: expected.add(f'{op}_decode_{sig[:8]}')
        else:
            expected.add(f'{op}_{sig[:8]}')
    for op, dim, ndims, count in base.model_collectives:
        value = 'None' if dim is None or (isinstance(dim, float) and math.isnan(dim)) else str(int(dim))
        expected.add(f'{op}_dim{value}_ndims{int(ndims)}')
    original = base.latency_predictor.predict_simple
    def checked(name, *args, **kwargs):
        try:
            value = positive(original(name, *args, **kwargs)); calls.add(name); return value
        except Exception as error:
            raise IncompletePrediction(f'{name}: {error}') from error
    base.latency_predictor.predict_simple = checked
    try:
        value = positive(padded.estimate_step_latency(replay(s),step_id, eligible=measurement['graph_eligible']))
        if calls != expected:
            raise IncompletePrediction(f'Missing/unexpected operation lookups: {expected ^ calls}')
        return value
    finally:
        base.latency_predictor.predict_simple = original


def _compute_residuals(db, cache_dir, records):
    import sqlite3
    prepared = {}; ids = set()
    # Compute first; one transaction writes all rows only after every lookup passes.
    for record in records:
        key = deployment_key(record['deployment']), tuple(record['capture_sizes'])
        if key not in prepared:
            prepared[key] = make_predictor(db, cache_dir, record)
        base, padded, identity = prepared[key]
        ids.add(digest(identity))
    with sqlite3.connect(db) as con:
        for record in records:
            base, padded, identity = prepared[deployment_key(record['deployment']), tuple(record['capture_sizes'])]
            save_residual(con, record, identity, predict_strict(base, padded, record))
    return sorted(ids)


def compute_residuals(db, cache_dir, records):
    # Existing simulator methods print per-operation debug output. Keep the
    # preparation CLI readable while preserving every exception/traceback.
    with open(os.devnull, 'w') as quiet, contextlib.redirect_stdout(quiet):
        return _compute_residuals(db, cache_dir, records)
