"""CLI integration; GPU collection and CPU residual fitting are separate subprocesses."""
import argparse
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
from .records import load_residuals, save_measurement


def validate_config(c):
    for key in ('model','checkpoint','tp','dtype','backend','padding_operation_keys','workloads'):
        if not c.get(key):raise ValueError('Calibration config requires '+key)
    if type(c['tp']) is not int or c['tp']<=0:raise ValueError('TP must be a positive integer')
    if c['backend']!='FLASHINFER':raise ValueError('The initial clean runtime adapter is validated for FLASHINFER only')
    if c['dtype'] not in ('bfloat16','float16','float32'):raise ValueError('Unsupported dtype')
    if c.get('warmups',2)<1 or c.get('repeats',3)<1:raise ValueError('Need warmups and clean repetitions')
    if any(not isinstance(k,str) or not re.fullmatch(r'aten::linear_[0-9a-f]{8}',k) for k in c['padding_operation_keys']):
        raise ValueError('Provide the deployment-audited dense linear policy keys')
    names=set()
    for w in c['workloads']:
        if not re.fullmatch(r'[A-Za-z0-9_-]+',w['name']) or w['name'] in names:raise ValueError('Workload names must be unique safe path components')
        names.add(w['name'])
        if not w['requests']:raise ValueError('Empty calibration workload')
        for r in w['requests']:
            n=len(r['token_ids']) if r.get('token_ids') else r.get('prompt_tokens',0)
            if type(n) is not int or n<=0 or type(r.get('output_tokens')) is not int or r['output_tokens']<=0:raise ValueError('Invalid calibration request lengths')
            if type(r.get('arrival_step',0)) is not int or r.get('arrival_step',0)<0:raise ValueError('arrival_step must be a nonnegative integer')
    return c


def finalize(db,cache_dir,steps,rf_cache,deployment_id=None):
    from .baseline import compute_residuals
    if steps:
        records=[json.loads(line) for line in Path(steps).read_text().splitlines() if line.strip()]
    else:
        from .records import init_schema
        with sqlite3.connect(db) as con:
            init_schema(con)
            keys=[row[0] for row in con.execute('SELECT DISTINCT deployment_key FROM full_model_measurements')]
            if deployment_id is None:
                if len(keys)!=1:raise ValueError('Select --deployment-key from stored deployments: '+', '.join(keys))
                deployment_id=keys[0]
            records=[json.loads(row[0]) for row in con.execute('SELECT record_json FROM full_model_measurements WHERE deployment_key=? ORDER BY measurement_id',(deployment_id,))]

    if not records:raise ValueError('No clean measurements')
    ids=compute_residuals(db,cache_dir,records)
    artifacts=[]
    if rf_cache:
        from doolysim.full_model_rf import fit_cached
        with sqlite3.connect(db) as con:
            for baseline_id in ids:
                artifact,path=fit_cached(con,baseline_id,rf_cache)
                artifacts.append(dict(baseline_id=baseline_id,path=str(path),validation=artifact['validation']))
    result=dict(baseline_ids=ids,measurements=len(records),rf_artifacts=artifacts)
    if steps:Path(steps).with_name('residuals.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def cpu_main(argv):
    p=argparse.ArgumentParser(description='Compute/recompute residuals without a GPU; preserve all historical baselines.')
    p.add_argument('--db',required=True);p.add_argument('--cache-dir',required=True);p.add_argument('--steps',help='Clean JSONL; omit to reuse stored database measurements')
    p.add_argument('--deployment-key',help='Select a stored deployment when --steps is omitted')
    p.add_argument('--rf-cache',default=None,help='Train/load a validated full-model RF cache from the resulting records')
    a=p.parse_args(argv)
    # Set before torch/vLLM imports. Fingerprinting remains enabled for provenance.
    os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['DOOLY_EXECUTION_FINGERPRINT']='1'
    print(json.dumps(finalize(a.db,a.cache_dir,a.steps,a.rf_cache,a.deployment_key),indent=2))
    return 0


def collect_stage(config_path,db,out,gpu):
    c=validate_config(json.loads(Path(config_path).read_text()))
    os.makedirs(out,exist_ok=True)
    path=Path(out)/'config.json';path.write_text(json.dumps(c,indent=2)+'\n')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,DOOLY_EXECUTION_FINGERPRINT='1',VLLM_ENABLE_V1_MULTIPROCESSING='0')
    for k in ('VLLM_FAKE_TP','VLLM_FAKE_DP','VLLM_FAKE_EP'):env.pop(k,None)
    with (Path(out)/'collection.log').open('w') as log:
        proc=subprocess.run([sys.executable,'-m','doolyprof.calibration.worker',str(path.resolve()),str(Path(db).resolve()),str(Path(out).resolve())],
                            env=env,stdout=log,stderr=subprocess.STDOUT)
    if proc.returncode:raise RuntimeError(f'Clean calibration failed; see {out}/collection.log')
    return Path(out)/'clean-steps.jsonl'


def cmd_calibrate(argv):
    from doolyprof import cli
    p=argparse.ArgumentParser(prog='dooly calibrate',description='Real-weight clean calibration, separate from tracing and operation profiling.')
    p.add_argument('--config',required=True);p.add_argument('--db',required=True);p.add_argument('--out',required=True)
    p.add_argument('--cache-dir',required=True,help='Existing padded-baseline operation prediction tables')
    p.add_argument('--rf-cache',default=None)
    a=p.parse_args(argv);c=validate_config(json.loads(Path(a.config).read_text()))
    gpu,locks,why=cli._choose_gpus(c['tp'])
    if gpu is None:raise RuntimeError(why)
    try:steps=collect_stage(a.config,a.db,a.out,gpu)
    finally:cli._release(locks)
    args=['--db',a.db,'--cache-dir',a.cache_dir,'--steps',str(steps)]
    if a.rf_cache:args+=['--rf-cache',a.rf_cache]
    return subprocess.run([sys.executable,'-m','doolyprof.calibration.commands']+args,
                          env=dict(os.environ,CUDA_VISIBLE_DEVICES='',DOOLY_EXECUTION_FINGERPRINT='1')).returncode


if __name__=='__main__':sys.exit(cpu_main(sys.argv[1:]))
