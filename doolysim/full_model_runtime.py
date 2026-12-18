"""Deployment-bound, CPU-only full engine-step timing for DoolySim.

The RF's labels already include scheduling and output processing. They replace
an entire step, including fallback steps; host timings must never be added again.
"""
import argparse
import copy
import json
import os
import pickle
import sqlite3
from pathlib import Path
from types import SimpleNamespace as N

from doolyprof.calibration.records import (
    canonical, digest, load_residuals, positive, scheduler_state, validate_measurement,
)
from doolyprof.calibration.baseline import make_predictor, predict_strict, file_hash
from doolysim.full_model_rf import correct


class RecordedDispatcher:
    """Use vLLM's own runner/dispatcher with the recorded capture configuration.

    Scope matches the collector: no LoRA/speculation/DP/EP/prefix cache,
    sequence parallelism or encoder/cascade attention. No CUDA graph is captured.
    Every calibration dispatch must be reproduced before publishing a bundle.
    """
    def __init__(self, measurement):
        import vllm
        from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode
        from vllm.v1.cudagraph_dispatcher import CudagraphDispatcher
        from vllm.v1.worker.gpu_model_runner import GPUModelRunner
        d = measurement['deployment']; runtime = d['runtime']
        if vllm.__version__ != '0.17.1' or d['engine'] != 'vllm-0.17.1':
            raise ValueError('Full-model step adapter supports vLLM 0.17.1 only')
        if d['backend'] != 'FLASHINFER' or d['model'] != 'Qwen/Qwen3-32B':
            raise ValueError('Need a verified dispatcher adapter for this model/backend')
        if runtime.get('timing_protocol') != 'synchronous-engine-step-v1':
            raise ValueError('RF requires synchronous clean engine-step labels')
        if runtime.get('sampling') != dict(temperature=0, ignore_eos=True, detokenize=False):
            raise ValueError('Unsupported calibration sampling protocol')
        if runtime['capture_sizes'] != measurement['capture_sizes']:
            raise ValueError('Runtime capture sizes disagree with evidence')
        mode = CUDAGraphMode[runtime['cudagraph_mode'].split('.')[-1]]
        compilation = CompilationConfig(
            mode=CompilationMode[runtime['compilation_mode'].split('.')[-1]],
            cudagraph_mode=mode, cudagraph_capture_sizes=list(measurement['capture_sizes']),
            max_cudagraph_capture_size=max(measurement['capture_sizes']),
            splitting_ops=list(CompilationConfig._attention_ops),
        )
        config = N(compilation_config=compilation, speculative_config=None, lora_config=None,
                   scheduler_config=N(max_num_seqs=runtime['max_num_seqs']))
        dispatcher = CudagraphDispatcher(config)
        dispatcher.initialize_cudagraph_keys(mode)
        self.runner = N(
            uniform_decode_query_len=1, model_config=N(is_encoder_decoder=False),
            input_batch=N(lora_id_to_lora_request={}), compilation_config=compilation,
            vllm_config=N(parallel_config=N(data_parallel_size=1, tensor_parallel_size=d['tp']),
                          observability_config=N(cudagraph_metrics=False)),
            observability_config=N(cudagraph_metrics=False), cudagraph_dispatcher=dispatcher,
            _is_uniform_decode=GPUModelRunner._is_uniform_decode,
        )
        self.runner._pad_for_sequence_parallelism = lambda n: GPUModelRunner._pad_for_sequence_parallelism(self.runner, n)
        self.determine = GPUModelRunner._determine_batch_execution_and_padding

    def resolve(self, output):
        import numpy as np
        state = scheduler_state(output)
        counts = [p[0] for p in state['prefill']] + [1]*len(state['decode'])
        mode, descriptor, *_ = self.determine(
            self.runner, num_tokens=state['total_tokens'], num_reqs=len(counts),
            num_scheduled_tokens_np=np.asarray(counts), max_num_scheduled_tokens=max(counts),
            use_cascade_attn=False,
        )
        return dict(scheduler=state, physical_rows=int(descriptor.num_tokens),
                    graph_eligible=str(mode).split('.')[-1] != 'NONE', dispatch_mode=str(mode))


def _require_fingerprints():
    if os.environ.get('DOOLY_EXECUTION_FINGERPRINT') != '1':
        raise ValueError('Set DOOLY_EXECUTION_FINGERPRINT=1 for full-model RF simulation')


def prepare_bundle(artifact_path, db, cache_dir, output, *, variant=None):
    """Bind trusted saved RF to current code only after exact calibration replay.

    The old artifact stays untouched. A changed baseline must be recalibrated,
    not silently assigned the old forest. No test labels are used here.
    """
    _require_fingerprints()
    with Path(artifact_path).open('rb') as stream:
        saved = pickle.load(stream)
    artifact = saved['variants'][variant]['artifact'] if variant else saved
    old_id = artifact['baseline_id']
    with sqlite3.connect(f'file:{Path(db).resolve()}?mode=ro', uri=True) as con:
        # load_residuals creates indexes; read from a private in-memory copy.
        memory = sqlite3.connect(':memory:'); con.backup(memory)
    identities = [tuple(v) for v in memory.execute(
        'SELECT measurement_id,predicted_ms,residual_ms,log_ratio FROM full_model_residuals WHERE baseline_id=? ORDER BY measurement_id', (old_id,))]
    if digest(dict(baseline_id=old_id,data=identities,settings=artifact['settings'])) != artifact['training_key']:
        raise ValueError('Calibration database does not match the frozen RF training data')
    rows = load_residuals(memory, old_id)
    memory.close()
    if not rows:
        raise ValueError('No calibration records for this RF baseline')
    base, padded, identity = make_predictor(db, cache_dir, rows[0]['measurement'])
    dispatcher = RecordedDispatcher(rows[0]['measurement'])
    from doolyprof.calibration.records import deployment_key, replay
    seen = set(); maximum = 0.
    for row in rows:
        m = validate_measurement(row['measurement'])
        if deployment_key(m['deployment']) != identity['deployment_key'] or m['capture_sizes'] != identity['capture_sizes']:
            raise ValueError('Mixed deployment/padding records cannot bind an RF')
        state_key = digest(dict(scheduler=m['scheduler'], physical_rows=m['physical_rows'], graph_eligible=m['graph_eligible']))
        if state_key in seen:
            continue
        seen.add(state_key)
        dispatched = dispatcher.resolve(replay(m['scheduler']))
        if any(dispatched[k] != m[k] for k in ('physical_rows', 'graph_eligible')):
            raise ValueError('Recorded deployment dispatcher does not reproduce calibration evidence')
        prediction = predict_strict(base, padded, m)
        difference = abs(prediction-row['predicted_ms']); maximum=max(maximum,difference)
        if difference > 1e-10:
            raise ValueError('Baseline predictions changed; recompute residuals and retrain RF')
    bound = copy.deepcopy(artifact)
    bound['baseline_id'] = digest(identity)
    binding = dict(original_artifact_sha256=file_hash(artifact_path), original_baseline_id=old_id,
                   current_baseline_id=bound['baseline_id'], variant=variant,
                   calibration_records=len(rows), distinct_states=len(seen), max_baseline_difference_ms=maximum,
                   method='Exact calibration baseline and native dispatcher replay; frozen forest unchanged')
    bundle = dict(schema_version=1, timing_kind='clean_synchronized_engine_step',
                  artifact=bound, identity=identity, reference_measurement=rows[0]['measurement'], binding=binding)
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('wb') as stream:pickle.dump(bundle,stream)
    output.with_suffix('.json').write_text(json.dumps(dict(binding=binding,identity=identity),indent=2)+'\n')
    return bundle


class FullModelStepTiming:
    """One timing boundary for corrected AND bounded-fallback engine steps."""
    timing_kind = 'clean_synchronized_engine_step'

    def __init__(self, bundle_path, db, cache_dir, *, allow_extrapolation=False):
        _require_fingerprints()
        with Path(bundle_path).open('rb') as stream:self.bundle=pickle.load(stream)
        if self.bundle.get('schema_version') != 1 or self.bundle.get('timing_kind') != self.timing_kind:
            raise ValueError('Invalid full-model runtime bundle')
        self.base, self.padded, identity = make_predictor(db, cache_dir, self.bundle['reference_measurement'])
        if identity != self.bundle['identity'] or digest(identity) != self.bundle['artifact']['baseline_id']:
            raise ValueError('Runtime source/cache/inventory changed: prepare a new verified RF bundle')
        if type(allow_extrapolation) is not bool:raise ValueError('Explicit boolean extrapolation required')
        self.allow_extrapolation=allow_extrapolation
        self.dispatcher=RecordedDispatcher(self.bundle['reference_measurement'])

    def validate_simulator(self, simulator):
        import vllm
        d=self.bundle['reference_measurement']['deployment'];r=d['runtime'];c=simulator.vllm_config
        if vllm.__version__ != '0.17.1' or simulator.model_name != d['model'] or simulator.backend != d['backend']:
            raise ValueError('Simulator model/backend/runtime differs from calibrated deployment')
        if simulator.tensor_parallel_size != d['tp'] or str(c.model_config.dtype).split('.')[-1] != d['dtype']:
            raise ValueError('Simulator TP/dtype differs from calibrated deployment')
        if c.scheduler_config.async_scheduling:
            raise ValueError('Synchronous full-model RF cannot time asynchronous scheduling')
        if c.cache_config.enable_prefix_caching or c.speculative_config or c.lora_config:
            raise ValueError('Prefix cache, speculation and LoRA are outside full-model RF scope')
        if c.parallel_config.data_parallel_size != 1 or c.parallel_config.enable_expert_parallel:
            raise ValueError('DP/EP are outside full-model RF scope')
        for attr in ('max_model_len',):
            if getattr(c.model_config,attr) != r[attr]:raise ValueError('Calibrated '+attr+' differs')
        for attr in ('max_num_seqs','max_num_batched_tokens'):
            if getattr(c.scheduler_config,attr) != r[attr]:raise ValueError('Calibrated '+attr+' differs')
        if simulator.block_size != r['engine_args']['block_size'] or simulator.num_blocks != r['engine_args']['num_gpu_blocks_override']:
            raise ValueError('KV block configuration differs from calibration')
        if str(c.cache_config.cache_dtype) != 'auto':raise ValueError('Uncalibrated KV cache dtype')

    def estimate(self, output, step_id=-1):
        _require_fingerprints()
        if getattr(output,'preempted_req_ids',None):raise ValueError('Preemption is outside full-model RF scope')
        row=self.dispatcher.resolve(output)
        from doolyprof.calibration.baseline import IncompletePrediction
        try:
            baseline=predict_strict(self.base,self.padded,row,require_evidence=False,step_id=step_id)
        except IncompletePrediction as error:raise ValueError('Incomplete padded baseline: '+str(error)) from error
        predicted=correct(self.bundle['artifact'],digest(self.bundle['identity']),row,baseline,
                          allow_extrapolation=self.allow_extrapolation)
        return dict(**row,baseline_ms=baseline,engine_step_ms=positive(predicted),
                    timing_kind=self.timing_kind,cpu_included=True,additional_cpu_ms=0.,
                    execution_rows=self.padded.policy.execution_rows(row['scheduler']['total_tokens'],eligible=row['graph_eligible']),
                    baseline_id=digest(self.bundle['identity']))

    def metadata(self):
        return dict(timing_kind=self.timing_kind,allow_extrapolation=self.allow_extrapolation,
                    binding=self.bundle['binding'],baseline=self.bundle['identity'],
                    deployment=self.bundle['reference_measurement']['deployment'],
                    flags=dict(DOOLY_EXECUTION_FINGERPRINT=os.environ.get('DOOLY_EXECUTION_FINGERPRINT')),
                    request_admission_time_included=False, host_time_added_to_engine_step=False)


def main():
    parser=argparse.ArgumentParser(description='Prepare deployment-bound full-model RF from a trusted local pickle')
    parser.add_argument('--artifact',required=True);parser.add_argument('--variant')
    parser.add_argument('--db-path',required=True);parser.add_argument('--cache-dir',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    bundle=prepare_bundle(args.artifact,args.db_path,args.cache_dir,args.output,variant=args.variant)
    print(json.dumps(bundle['binding'],indent=2))


if __name__=='__main__':main()
