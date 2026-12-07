"""PR acceptance first, then stateful Attention timing accuracy diagnostics.

Each stage is isolated; a failed preservation check remains failed while
independent Attention evidence can still be collected. Production is unchanged.
"""
import argparse
from collections import defaultdict
from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import itertools
import json
import os
import queue
from pathlib import Path
import statistics
import sys
import threading
import traceback

REPO=Path(__file__).resolve().parents[2]
TESTS=Path(__file__).resolve().parent
sys.path.insert(0,str(REPO))


def write(path,value):
    Path(path).write_text(json.dumps(value,indent=2,default=str)+'\n')


def source_digest():
    digest=hashlib.sha256()
    for folder in ('profiler','tracer','tests'):
        for file in sorted((REPO/'doolyprof'/folder).rglob('*.py')):
            digest.update(str(file.relative_to(REPO)).encode());digest.update(file.read_bytes())
    return digest.hexdigest()


def attention_cells(models,backends,dtypes,processes):
    return itertools.product(models,backends,dtypes,range(processes))


def run_gpu_queue(jobs,gpus,run,cancel):
    """One serial queue per physical GPU; independent GPU queues run together.

    Optional third job field pins repeated Attention cases to a GPU. Unpinned
    PR tasks are taken by the next free GPU. No process shares its assigned GPU
    with another process launched by this coordinator.
    """
    if not gpus or len(set(gpus))!=len(gpus) or min(gpus)<0:
        raise ValueError('GPU IDs must be distinct nonnegative integers')
    shared=queue.Queue()
    pinned={gpu:queue.Queue() for gpu in gpus}
    for job in jobs:
        if len(job)==3:
            if job[2] not in pinned:raise ValueError('Task pinned to an unselected GPU')
            pinned[job[2]].put(job[:2])
        else:shared.put(job)
    def worker(gpu):
        while not cancel.is_set():
            try:job=pinned[gpu].get_nowait()
            except queue.Empty:
                try:job=shared.get_nowait()
                except queue.Empty:return
            run(*job,gpu_id=gpu)
    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futures=[pool.submit(worker,gpu) for gpu in gpus]
        try:
            for future in as_completed(futures):future.result()
        except BaseException:
            cancel.set()
            raise


def summarize(rows):
    groups=defaultdict(list)
    for row in rows:
        key=tuple(row[k] for k in ('model','backend','dtype','workload','gap_us','warmup','method'))+(row.get('physical_gpu',-1),)
        groups[key].append(row)
    result=[]
    for key,values in sorted(groups.items()):
        medians=[v['measured_us'] for v in values]
        errors={target:statistics.median(v[target] for v in values if v[target] is not None)
                if any(v[target] is not None for v in values) else None
                for target in ('eager_event_relative_error','eager_wall_relative_error','graph_relative_error')}
        result.append(dict(condition=key,blocks=len(values),processes=len({v['process'] for v in values}),
            physical_gpu=key[-1],
            median_us=statistics.median(medians),min_block_us=min(medians),max_block_us=max(medians),
            median_relative_errors=errors,
            graph_correctness_passed=all(v['graph_correctness_passed'] for v in values)))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=['all','pr','attention'],default='all')
    devices=p.add_mutually_exclusive_group()
    devices.add_argument('--gpu',type=int,default=None)
    devices.add_argument('--gpus',type=int,nargs='+',help='One isolated benchmark queue per physical GPU')
    p.add_argument('--out',type=Path)
    p.add_argument('--resume',type=Path)
    p.add_argument('--processes',type=int,default=3)
    p.add_argument('--blocks',type=int,default=3)
    p.add_argument('--models',nargs='+',default=['Qwen/Qwen2.5-0.5B-Instruct','Qwen/Qwen2.5-7B-Instruct'])
    p.add_argument('--backends',nargs='+',choices=['FLASH_ATTN','FLASHINFER'],default=['FLASH_ATTN','FLASHINFER'])
    p.add_argument('--dtypes',nargs='+',choices=['bfloat16','float16'],default=['bfloat16','float16'])
    p.add_argument('--campaign',type=Path,default=Path('/mnt/nfs/tchauhan/dooly-v3-factorial'))
    p.add_argument('--runner',type=Path,default=Path('/mnt/nfs/tchauhan/Dooly_V3_Staged'))
    p.add_argument('--quant-jobs',nargs='+',default=['factorial-5c5e79fa933972fe4836e9cd'],
                   help='Completed original embedded-quantized campaign job IDs; add AWQ/FP8 jobs explicitly')
    a=p.parse_args()
    gpus=a.gpus or [a.gpu if a.gpu is not None else 0]
    if len(set(gpus))!=len(gpus) or min(gpus)<0:
        p.error('GPU IDs must be distinct nonnegative integers')
    a.gpu=gpus[0]
    a.gpus=gpus
    if a.processes<2 or a.blocks<1 or a.resume and a.out:
        p.error('At least two processes and positive blocks required; --resume and --out are exclusive')
    from doolyprof.tests.diagnostic_matrix import require_idle,run_child,gpu_snapshot
    root=(a.resume or a.out or Path.home()/('dooly-pr-attention-'+datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S'))).resolve()
    identity=source_digest()
    tasks={}
    if a.resume:
        saved=json.loads((root/'plan.json').read_text())['arguments']
        current=json.loads(json.dumps(vars(a),default=str))
        for key in ('models','backends','dtypes','processes','blocks','quant_jobs','runner','campaign','gpus'):
            if saved[key]!=current[key]:
                raise RuntimeError('Resume dimensions/inputs changed: '+key)
        previous=json.loads((root/'report.json').read_text())
        if previous['source_digest']!=identity:
            raise RuntimeError('Source changed since collection; start a new output directory')
        tasks=previous['tasks']
    else:
        root.mkdir(parents=True,exist_ok=False)
        write(root/'plan.json',dict(arguments=vars(a),source_digest=identity,
            attention_processes=len(a.models)*len(a.backends)*len(a.dtypes)*a.processes,
            attention_timing_blocks=len(a.models)*len(a.backends)*len(a.dtypes)*a.processes*8*2*2*a.blocks*3,
            default_quant_scope='One original GPTQ model. Add original AWQ/FP8 job IDs with --quant-jobs.',
            no_production_timer_or_cache_changes=True))
    env=dict(os.environ,DOOLY_EXECUTION_FINGERPRINT='1',VLLM_ENABLE_V1_MULTIPROCESSING='0')
    env.pop('PYTHONPATH',None)
    lock=threading.RLock()
    cancel=threading.Event()
    def report():
        with lock:
            temporary=root/'report.json.tmp'
            write(temporary,dict(collection_complete=False,source_digest=identity,tasks=tasks))
            temporary.replace(root/'report.json')
    def run(label,command,gpu=True,gpu_id=None):
        with lock:
            if label in tasks:
                if tasks[label]['passed']:
                    print('Keeping completed',label,flush=True)
                    return
                print('Keeping failed evidence',label,'(use a new output to repeat)',flush=True)
                return
        logs=root/('logs-'+label);logs.mkdir()
        output=root/label
        command=[str(output) if part=='{OUT}' else str(part) for part in command]
        selected=a.gpu if gpu_id is None else gpu_id
        child_env=dict(env)
        if gpu:
            command[command.index('--gpu')+1]=str(selected)
            child_env['CUDA_VISIBLE_DEVICES']=str(selected)
        with lock:
            tasks[label]=dict(passed=False,status='running',command=command,output=str(output),
                              physical_gpu=selected if gpu else None)
            report()
        print('Running',label,'on GPU '+str(selected) if gpu else '(CPU)',flush=True)
        try:
            if gpu:
                write(logs/'gpu-before.json',dict(snapshot=require_idle(selected)))
            run_child(command,child_env,logs,REPO,timeout_seconds=43200,cancel_event=cancel)
            if output.exists() and (output/'report.json').exists():
                result=json.loads((output/'report.json').read_text())
                if not any(result.get(k) is True for k in ('pass','passed')):
                    raise RuntimeError('Child completed without an acceptance pass')
            if gpu:
                write(logs/'gpu-after.json',dict(snapshot=gpu_snapshot(selected)))
            with lock:tasks[label].update(passed=True,status='passed')
        except BaseException as exc:
            with lock:tasks[label].update(passed=False,status='cancelled' if isinstance(exc,KeyboardInterrupt)
                                          else 'failed',error=traceback.format_exc())
            if isinstance(exc,(KeyboardInterrupt,SystemExit)):
                cancel.set()
                raise
        finally:report()
    py=sys.executable
    if a.phase in ('pr','all'):
        cpu=['execution_fingerprint_test.py','execution_noninterference_test.py','execution_broad_check_test.py',
             'native_execution_integration_test.py','theta_reuse_test.py','rope_timing_reuse_test.py',
             'theta_final_check_test.py','diagnostic_matrix_test.py','timing_release_matrix_test.py',
             'model_variants_test.py','pr_attention_matrix_test.py']
        run('pr-cpu',[py,'-m','pytest',*[str(TESTS/n) for n in cpu],'-q'],gpu=False)
        jobs=[('pr-native',[py,TESTS/'native_execution_integration.py','--gpu',a.gpu,'--out','{OUT}']),
              ('pr-theta',[py,TESTS/'theta_reuse_integration.py','--gpu',a.gpu,'--out','{OUT}']),
              ('pr-broad',[py,TESTS/'execution_broad_check.py','--gpu',a.gpu,'--repeats',a.processes,'--out','{OUT}'])]
        for i,jid in enumerate(a.quant_jobs):
            jobs.append(('pr-quant-variant-'+str(i),[py,TESTS/'quantized_variant_check.py','--campaign',a.campaign,
                '--runner',a.runner,'--job',jid,'--builder','pr','--gpu',a.gpu,'--out','{OUT}']))
            jobs.append(('workflow-quant-variant-'+str(i),[py,TESTS/'quantized_variant_check.py','--campaign',a.campaign,
                '--runner',a.runner,'--job',jid,'--builder','installed','--gpu',a.gpu,'--out','{OUT}']))
        run_gpu_queue(jobs,gpus,run,cancel)
    if a.phase in ('attention','all'):
        jobs=[]
        for i,(model,backend,dtype,process) in enumerate(attention_cells(a.models,a.backends,a.dtypes,a.processes)):
            jobs.append(('attention-'+str(i),[py,TESTS/'attention_accuracy_probe.py','--model',model,'--backend',backend,
                '--dtype',dtype,'--process',process,'--blocks',a.blocks,'--gpu',a.gpu,'--out','{OUT}'],
                gpus[process%len(gpus)]))
        run_gpu_queue(jobs,gpus,run,cancel)
    rows=[]
    for folder in root.glob('attention-*'):
        file=folder/'timings.jsonl'
        if file.exists():
            rows.extend(json.loads(line) for line in file.read_text().splitlines())
    write(root/'attention-summary.json',summarize(rows))
    pr_tasks={k:v for k,v in tasks.items() if k.startswith('pr-')}
    attention_tasks={k:v for k,v in tasks.items() if k.startswith('attention-')}
    workflow_tasks={k:v for k,v in tasks.items() if k.startswith('workflow-')}
    pr_expected=4+len(a.quant_jobs)
    attn_expected=len(a.models)*len(a.backends)*len(a.dtypes)*a.processes
    pr_passed=len(pr_tasks)==pr_expected and all(v['passed'] for v in pr_tasks.values())
    attn_passed=len(attention_tasks)==attn_expected and all(v['passed'] for v in attention_tasks.values())
    workflow_passed=len(workflow_tasks)==len(a.quant_jobs) and all(v['passed'] for v in workflow_tasks.values())
    requested_pass=(pr_passed and workflow_passed if a.phase=='pr' else attn_passed if a.phase=='attention'
                    else pr_passed and workflow_passed and attn_passed)
    write(root/'report.json',dict(collection_complete=True,passed=requested_pass,source_digest=identity,
        pr_acceptance_passed=pr_passed if pr_tasks else None,
        installed_workflow_preservation_passed=workflow_passed if workflow_tasks else None,
        attention_correctness_and_collection_passed=attn_passed if attention_tasks else None,tasks=tasks,
        production_timer_approved=False,
        interpretation='Accuracy is relative to the named eager-window or graph-window reference. '
            'Do not select a timer solely because it returns a smaller number. '
            'These layer references do not establish full-model serving accuracy.'))
    print('Report:',root/'report.json',flush=True)
    print('Attention accuracy:',root/'attention-summary.json',flush=True)
    if not requested_pass:raise SystemExit(1)


if __name__=='__main__':main()
