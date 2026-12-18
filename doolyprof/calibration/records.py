"""Portable, immutable calibration records; no torch, serving engine or GPU imports."""
import hashlib
import json
import math
import sqlite3
from pathlib import Path


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def deployment_key(deployment):
    """Collector revision is provenance, not a reason to discard compatible GPU labels."""
    return digest({k:v for k,v in deployment.items() if k != "source"})


def positive(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError('Latency must be finite and positive')
    return float(value)


def scheduler_state(output):
    pre, dec = [], []
    for req in output.scheduled_new_reqs:
        n = output.num_scheduled_tokens.get(req.req_id, 0)
        if n:
            pre.append([int(n), int(req.num_computed_tokens)])
    cached = output.scheduled_cached_reqs
    for i, rid in enumerate(cached.req_ids):
        n = output.num_scheduled_tokens.get(rid, 0)
        if not n:
            continue
        if cached.num_output_tokens[i] == 0:
            pre.append([int(n), int(cached.num_computed_tokens[i])])
        else:
            if n != 1:
                raise ValueError('Multitoken/speculative decode is not supported')
            dec.append(int(cached.num_computed_tokens[i]))
    return validate_scheduler(dict(prefill=pre, decode=dec, total_tokens=int(output.total_num_scheduled_tokens)))


def validate_scheduler(s):
    if set(s) != {'prefill', 'decode', 'total_tokens'}:
        raise ValueError('Incomplete scheduler state')
    ints = [s['total_tokens']] + s['decode'] + [v for p in s['prefill'] for v in p]
    if any(type(v) is not int or v < 0 for v in ints) or any(len(p) != 2 or p[0] <= 0 for p in s['prefill']):
        raise ValueError('Invalid scheduler dimensions')
    if s['total_tokens'] <= 0 or s['total_tokens'] != sum(p[0] for p in s['prefill']) + len(s['decode']):
        raise ValueError('Scheduler token accounting differs')
    return s


def replay(s):
    from types import SimpleNamespace as N
    validate_scheduler(s)
    new = [N(req_id=f'p{i}', num_computed_tokens=kv) for i, (_, kv) in enumerate(s['prefill'])]
    ids = [f'd{i}' for i in range(len(s['decode']))]
    tokens = {r.req_id: s['prefill'][i][0] for i, r in enumerate(new)}
    tokens.update({rid: 1 for rid in ids})
    return N(scheduled_new_reqs=new, scheduled_cached_reqs=N(req_ids=ids,
        num_computed_tokens=list(s['decode']), num_output_tokens=[1]*len(ids), num_reqs=len(ids)),
        num_scheduled_tokens=tokens, total_num_scheduled_tokens=s['total_tokens'])


def phase(s):
    return 'mixed' if s['prefill'] and s['decode'] else 'prefill' if s['prefill'] else 'decode'


def validate_measurement(r):
    if r.get('schema_version') != 1 or r.get('timing_kind') != 'clean_synchronized_engine_step':
        raise ValueError('Need a clean full-model timing record')
    if r.get('profiler_active') is not False or r.get('real_weights') is not True:
        raise ValueError('Traced or dummy-weight timings cannot be calibration labels')
    positive(r['actual_ms']); validate_scheduler(r['scheduler'])
    d = r['deployment']
    for key in ('model', 'checkpoint', 'engine', 'device', 'tp', 'dtype', 'backend', 'source', 'runtime', 'padding_operation_keys'):
        if not d.get(key):
            raise ValueError('Missing deployment identity: '+key)
    if r.get('flags', {}).get('DOOLY_EXECUTION_FINGERPRINT') != '1':
        raise ValueError('Execution fingerprints must be enabled')
    if type(r.get('graph_eligible')) is not bool:
        raise ValueError('Need dispatcher-derived graph eligibility')
    from doolysim.core.padding_policy import PaddingPolicy
    policy = PaddingPolicy(tuple(r['capture_sizes']), tuple(d['padding_operation_keys']))
    if policy.resolve(r['scheduler']['total_tokens'], eligible=r['graph_eligible']) != r['physical_rows']:
        raise ValueError('Physical rows disagree with runtime padding policy')
    if type(d['tp']) is not int or d['tp']<=0 or type(r['physical_rows']) is not int or r['physical_rows']<=0:
        raise ValueError('Invalid real rank count or physical rows')
    evidence = r.get('execution_evidence', [])
    if len(evidence) != d['tp'] or sorted(v['rank'] for v in evidence) != list(range(d['tp'])):
        raise ValueError('Need execution evidence from every real TP rank')
    for v in evidence:
        fp = v['fingerprint']; payload = {k: value for k, value in fp.items() if k != 'sha256'}
        if fp.get('sha256') != digest(payload) or not fp.get('streams') or not any(e.get('kind')=='kernel' for stream in fp['streams'] for e in stream):
            raise ValueError('Invalid/empty device fingerprint')
        if v.get('scheduler') != r['scheduler'] or v.get('physical_rows') != r['physical_rows'] or v.get('graph_eligible') != r['graph_eligible']:
            raise ValueError('Probe must match the exact clean scheduler state and physical rows')
    return r


def init_schema(con):
    statements = '''
      CREATE TABLE IF NOT EXISTS full_model_measurements (
        measurement_id TEXT PRIMARY KEY, deployment_key TEXT NOT NULL,
        scheduler_key TEXT NOT NULL, workload TEXT NOT NULL, record_json TEXT NOT NULL);
      CREATE INDEX IF NOT EXISTS full_model_measurement_lookup
        ON full_model_measurements(deployment_key, scheduler_key);
      CREATE TABLE IF NOT EXISTS full_model_residuals (
        measurement_id TEXT NOT NULL REFERENCES full_model_measurements(measurement_id),
        baseline_id TEXT NOT NULL, predicted_ms REAL NOT NULL, residual_ms REAL NOT NULL,
        log_ratio REAL NOT NULL, baseline_json TEXT NOT NULL,
        PRIMARY KEY(measurement_id, baseline_id));
      CREATE INDEX IF NOT EXISTS full_model_residual_lookup ON full_model_residuals(baseline_id);
    '''
    for statement in statements.split(';'):
        if statement.strip():con.execute(statement)


def save_measurement(con, record):
    validate_measurement(record); init_schema(con)
    key = digest(record)
    con.execute('INSERT OR IGNORE INTO full_model_measurements VALUES (?,?,?,?,?)',
                (key, deployment_key(record['deployment']), digest(record['scheduler']), record['workload'], canonical(record)))
    return key


def save_residual(con, record, baseline, predicted_ms):
    prediction = positive(predicted_ms); key = save_measurement(con, record)
    if (baseline.get('padding') is not True or baseline.get('deployment_key')!=deployment_key(record['deployment'])
            or baseline.get('capture_sizes')!=record['capture_sizes'] or baseline.get('operation_keys')!=record['deployment']['padding_operation_keys']
            or not baseline.get('cache_sha256') or not baseline.get('inventory_sha256') or not baseline.get('simulator_source')):
        raise ValueError('Missing or mismatched padded baseline identity')
    baseline_id = digest(baseline)
    con.execute('INSERT OR IGNORE INTO full_model_residuals VALUES (?,?,?,?,?,?)',
                (key, baseline_id, prediction, record['actual_ms']-prediction,
                 math.log(record['actual_ms']/prediction), canonical(baseline)))
    row = con.execute('SELECT predicted_ms FROM full_model_residuals WHERE measurement_id=? AND baseline_id=?',
                      (key, baseline_id)).fetchone()
    if row[0] != prediction:
        raise ValueError('Same baseline identity produced a different prediction')
    return baseline_id


def load_residuals(con, baseline_id):
    init_schema(con)
    return [dict(measurement_id=k, measurement=json.loads(r), predicted_ms=p, residual_ms=e, log_ratio=y)
            for k, r, p, e, y in con.execute('''SELECT m.measurement_id, m.record_json, r.predicted_ms,
              r.residual_ms, r.log_ratio FROM full_model_measurements m JOIN full_model_residuals r
              USING(measurement_id) WHERE r.baseline_id=? ORDER BY m.measurement_id''', (baseline_id,))]


def export_records(con, path):
    exists = con.execute("SELECT 1 FROM sqlite_master WHERE name='full_model_measurements'").fetchone()
    if not exists:
        return 0
    rows = con.execute('SELECT record_json FROM full_model_measurements ORDER BY measurement_id').fetchall()
    if rows:
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w') as f:
            for (raw,) in rows:
                key = digest(json.loads(raw))
                residuals = [dict(baseline=json.loads(b), predicted_ms=p) for b, p in con.execute(
                    'SELECT baseline_json,predicted_ms FROM full_model_residuals WHERE measurement_id=? ORDER BY baseline_id', (key,))]
                f.write(canonical(dict(measurement=json.loads(raw), residuals=residuals))+'\n')
    return len(rows)


def import_records(con, path):
    path = Path(path)
    if not path.exists():
        return 0
    n = 0
    for line in path.read_text().splitlines():
        r = json.loads(line); save_measurement(con, r['measurement'])
        for residual in r['residuals']:
            save_residual(con, r['measurement'], residual['baseline'], residual['predicted_ms'])
        n += 1
    return n
