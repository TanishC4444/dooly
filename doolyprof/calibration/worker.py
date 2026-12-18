"""Real-weight vLLM 0.17.1 adapter. Profiler and clean labels use separate passes."""
import collections
import json
import os
from pathlib import Path
import sys
import time
import uuid
from .records import canonical, digest, scheduler_state, save_measurement, validate_measurement


def scope_fingerprint(trace, marker, probe):
    """Attribute by CPU launch correlation, including CUDA graphs; never time overlap."""
    from doolyprof.profiler.execution import describe_execution
    from doolyprof.profiler.parser import Event
    events=trace['traceEvents']
    scopes=[e for e in events if e.get('cat')=='user_annotation' and e.get('name')==marker and 'dur' in e]
    if len(scopes)!=1:raise ValueError('Missing or ambiguous execution scope')
    s=scopes[0]
    anchor=Event(cat='module',name=marker,ts=s['ts'],dur=s['dur'],ev_idx=None,external_id=None,
        python_id=None,python_parent_id=None,pid=s['pid'],tid=s['tid'])
    launches={}
    for e in events:
        if e.get('cat') not in ('cuda_runtime','cuda_driver') or 'dur' not in e:continue
        if (e.get('pid'),e.get('tid'))!=(s['pid'],s['tid']):continue
        if not s['ts']<=e['ts'] or e['ts']+e['dur']>s['ts']+s['dur']:continue
        corr=e.get('args',{}).get('correlation')
        if corr is None:continue
        if corr in launches:raise ValueError('Ambiguous runtime correlation')
        node=Event(cat='cpu_op',name=e['name'],ts=e['ts'],dur=e['dur'],ev_idx=None,external_id=None,
            python_id=None,python_parent_id=None,pid=e['pid'],tid=e['tid'],args=e.get('args',{}))
        node.parent=anchor;anchor.children[len(anchor.children)]=node;launches[corr]=node
    gpu_external=set()
    for e in events:
        if e.get('cat') not in ('kernel','gpu_memcpy','gpu_memset'):continue
        parent=launches.get(e.get('args',{}).get('correlation'))
        if parent is None:continue
        node=Event(cat=e['cat'],name=e['name'],ts=e['ts'],dur=e.get('dur',0),ev_idx=None,external_id=None,
            python_id=None,python_parent_id=None,pid=e.get('pid'),tid=e.get('tid'),args=e.get('args',{}))
        node.parent=parent;parent.children[len(parent.children)]=node
        if e.get('cat')=='kernel':
            gpu_external.add(e.get('args',{}).get('External id'))
            gpu_external.add(parent.args.get('External id'))
    mm=[e for e in events if e.get('cat')=='cpu_op' and e.get('name')=='aten::mm'
        and (e.get('pid'),e.get('tid'))==(s['pid'],s['tid'])
        and s['ts']<=e.get('ts',-1) and e['ts']+e.get('dur',0)<=s['ts']+s['dur']]
    if any(e.get('args',{}).get('External id') not in gpu_external for e in mm):
        raise ValueError('Incomplete GPU matmul coverage in diagnostic scope')
    return describe_execution(anchor,probe)


def arm(worker, config):
    import torch
    worker=getattr(worker,'worker',worker)
    if getattr(worker,'_cal_prof',None) is not None:raise ValueError('Previous diagnostic profiler is still active')
    worker._cal_records=[];worker._cal_config=config
    if config.get('profile'):
        worker._cal_prof=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA],record_shapes=True)
        worker._cal_prof.__enter__()


def clear(worker):
    worker=getattr(worker,'worker',worker);worker._cal_records=[]


def drain(worker):
    worker=getattr(worker,'worker',worker)
    return dict(rank=int(worker.rank),records=worker._cal_records)


def stop_probe(worker):
    import torch
    worker=getattr(worker,'worker',worker);torch.cuda.synchronize()
    prof=worker._cal_prof
    if prof is None:raise ValueError('No active diagnostic profiler')
    prof.__exit__(None,None,None);worker._cal_prof=None
    path=Path(worker._cal_config['out'])/f'rank-{worker.rank}.trace.json';path.parent.mkdir(parents=True,exist_ok=True)
    prof.export_chrome_trace(str(path));trace=json.loads(path.read_text())
    rows=[]
    for row in worker._cal_records:
        try:
            fp=scope_fingerprint(trace,row['marker'],dict(scheduler=row['scheduler'],physical_rows=row['physical_rows'],scope='worker model forward; engine sampling/output handling is outside this fingerprint'))
        except ValueError as error:
            return dict(rank=int(worker.rank),error=str(error),records=[])
        rows.append(dict(rank=int(worker.rank),scheduler=row['scheduler'],physical_rows=row['physical_rows'],
            graph_eligible=row['graph_eligible'],fingerprint=fp,trace_file=str(path),marker=row['marker']))
    return dict(rank=int(worker.rank),records=rows)


def __getattr__(name):
    if name!='CalibrationWorker':raise AttributeError(name)
    from vllm.v1.worker.gpu_worker import Worker
    class CalibrationWorker(Worker):
        def execute_model(self,*args,**kwargs):
            import torch
            output=args[0] if args else kwargs.get('scheduler_output')
            if not getattr(self,'_cal_ready',False):
                self._cal_ready=True
                self._cal_records=getattr(self,'_cal_records',[])
                self._cal_config=getattr(self,'_cal_config',{})
                self._cal_prof=getattr(self,'_cal_prof',None)
                self._cal_seq=getattr(self,'_cal_seq',0)
                original=self.model_runner._determine_batch_execution_and_padding
                def dispatch(*a,**k):
                    result=original(*a,**k);mode,desc=result[:2]
                    self._cal_dispatch=dict(mode=str(mode),physical_rows=int(desc.num_tokens),graph_eligible='NONE' not in str(mode).upper())
                    return result
                self.model_runner._determine_batch_execution_and_padding=dispatch
            if output is None or not getattr(output,'total_num_scheduled_tokens',0):return super().execute_model(*args,**kwargs)
            if getattr(output,'preempted_req_ids',None):raise ValueError('Calibration cannot contain preemption')
            state=scheduler_state(output);self._cal_seq+=1;marker=f'CALIBRATION_STEP_{self._cal_seq}'
            if self._cal_prof is not None:
                with torch.profiler.record_function(marker):result=super().execute_model(*args,**kwargs)
            else:result=super().execute_model(*args,**kwargs)
            # Synchronous engine-step labels, not asynchronous throughput/ITL labels.
            torch.cuda.synchronize()
            self._cal_records.append(dict(scheduler=state,marker=marker,**self._cal_dispatch))
            return result
    return CalibrationWorker


def collect(config, db, out):
    import sqlite3
    import torch
    import vllm
    from vllm import LLM,SamplingParams
    from .baseline import file_hash, source_identity
    if vllm.__version__!='0.17.1':raise ValueError('Clean runtime adapter currently supports vLLM 0.17.1 only')
    if os.environ.get('DOOLY_EXECUTION_FINGERPRINT')!='1':raise ValueError('Set DOOLY_EXECUTION_FINGERPRINT=1 before collection')
    for name in ('VLLM_FAKE_TP','VLLM_FAKE_DP','VLLM_FAKE_EP'):
        if os.environ.get(name) not in (None,'','0'):
            raise ValueError('Real calibration cannot use emulated parallelism')
        os.environ.pop(name,None)
    if torch.cuda.device_count()<config['tp']:raise ValueError('Clean calibration requires all real tensor-parallel GPUs')
    allowed={'max_model_len','max_num_seqs','max_num_batched_tokens','num_gpu_blocks_override','gpu_memory_utilization','block_size'}
    kwargs=config.get('engine_args',{})
    if set(kwargs)-allowed:raise ValueError('Unsupported clean-engine argument(s): '+str(set(kwargs)-allowed))
    # No fake-TP patches, taint hooks, dummy weights, speculative decoding or LoRA.
    llm=LLM(model=config['checkpoint'],revision=config.get('revision'),dtype=config['dtype'],
        tensor_parallel_size=config['tp'],attention_backend=config['backend'],load_format='safetensors',
        enable_prefix_caching=False,enable_chunked_prefill=True,enforce_eager=False,async_scheduling=False,
        worker_cls='doolyprof.calibration.worker.CalibrationWorker',seed=0,**kwargs)
    runtime=llm.llm_engine.vllm_config;captures=sorted(set(runtime.compilation_config.cudagraph_capture_sizes))
    # A local checkpoint is identified by the bytes of its trained weight shards, not its directory name.
    checkpoint=Path(config['checkpoint'])
    if checkpoint.is_dir():
        shards=sorted(checkpoint.glob('*.safetensors'))
        if not shards:raise ValueError('Local clean checkpoint must contain real safetensors shards')
        weights={p.name:file_hash(p) for p in shards}
        identity=digest(weights)
    else:
        revision=getattr(runtime.model_config.hf_config,'_commit_hash',None)
        if not revision:raise ValueError('Cannot establish the loaded checkpoint revision')
        identity=revision
    from doolyprof.profiler.utils.topology import device_label,group_topology
    from importlib import metadata
    versions={}
    for package in ('vllm','torch','triton','flashinfer-python','transformers'):
        try:versions[package]=metadata.version(package)
        except metadata.PackageNotFoundError:pass
    devices=[dict(name=torch.cuda.get_device_name(i),uuid=str(torch.cuda.get_device_properties(i).uuid)) for i in range(config['tp'])]
    if len({v['name'] for v in devices})!=1:raise ValueError('Mixed GPU models require a separate calibration adapter')
    deployment=dict(model=config['model'],checkpoint=identity,tp=config['tp'],dtype=config['dtype'],backend=config['backend'],
        engine='vllm-'+vllm.__version__,device=device_label(),topology=group_topology(config['tp']),source=source_identity(),
        runtime=dict(torch=torch.__version__,devices=devices,versions=versions,engine_args=kwargs,
                     timing_protocol='synchronous-engine-step-v1',sampling=dict(temperature=0,ignore_eos=True,detokenize=False),
                     capture_sizes=captures,compilation_mode=str(runtime.compilation_config.mode),
                     cudagraph_mode=str(runtime.compilation_config.cudagraph_mode),
                     max_model_len=runtime.model_config.max_model_len,
                     max_num_seqs=runtime.scheduler_config.max_num_seqs,
                     max_num_batched_tokens=runtime.scheduler_config.max_num_batched_tokens),
        padding_operation_keys=config['padding_operation_keys'])
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    (out/'deployment.json').write_text(canonical(dict(deployment=deployment,capture_sizes=captures))+'\n')
    run_id=uuid.uuid4().hex;records=[]
    def run(workload,prefix,timed):
        engine=llm.llm_engine;requests=workload['requests'];pending=sorted(enumerate(requests),key=lambda p:p[1].get('arrival_step',0))
        observed={};times=[];step=0;start=time.monotonic()
        while pending or engine.has_unfinished_requests():
            if time.monotonic()-start>config.get('timeout_seconds',600):raise TimeoutError('Calibration workload timed out')
            while pending and pending[0][1].get('arrival_step',0)<=step:
                i,r=pending.pop(0);rid=f'{prefix}-{i}'
                ids=r.get('token_ids') or [config.get('token_id',1)]*r['prompt_tokens']
                engine.add_request(rid,ids,SamplingParams(max_tokens=r['output_tokens'],ignore_eos=True,temperature=0,detokenize=False))
            if not engine.has_unfinished_requests():step+=1;continue
            begin=time.perf_counter();outputs=engine.step();duration=(time.perf_counter()-begin)*1000
            if timed:times.append(duration)
            for output in outputs:
                if output.finished:observed[output.request_id]=len(output.outputs[0].token_ids)
            step+=1
        if sorted(observed.values())!=sorted(r['output_tokens'] for r in requests):raise ValueError('Incomplete clean workload')
        return times
    for workload in config['workloads']:
        name=workload['name'];evidence=None
        for attempt in range(3):
            target=out/'probes'/name/f'attempt-{attempt}'
            llm.llm_engine.collective_rpc(method=arm,args=(dict(profile=True,out=str(target)),))
            # Real-model warmups prime CUPTI before any target evidence is accepted.
            for w in range(config.get('warmups',2)):run(workload,f'warm-{run_id}-{w}',False)
            llm.llm_engine.collective_rpc(method=clear)
            run(workload,f'probe-{run_id}',False)
            try:
                ranks=llm.llm_engine.collective_rpc(method=stop_probe)
                evidence={}
                for rank in ranks:
                    for rec in rank['records']:evidence.setdefault(digest(rec['scheduler']),{})[rec['rank']]=rec
                if evidence and not any(r.get('error') for r in ranks) and all(len(v)==config['tp'] for v in evidence.values()):break
                evidence=None
            except ValueError:
                if attempt==2:raise
        if not evidence:raise ValueError('Missing full-model execution evidence')
        for repeat in range(config.get('repeats',3)):
            llm.llm_engine.collective_rpc(method=arm,args=(dict(profile=False),))
            for w in range(config.get('warmups',2)):run(workload,f'clean-warm-{run_id}-{w}',False)
            llm.llm_engine.collective_rpc(method=clear)
            times=run(workload,f'clean-{run_id}-{repeat}',True)
            ranks=llm.llm_engine.collective_rpc(method=drain)
            if sorted(v['rank'] for v in ranks)!=list(range(config['tp'])):raise ValueError('Missing clean rank')
            if any(len(v['records'])!=len(times) for v in ranks):raise ValueError('Timing/dispatch step counts differ')
            for i,actual in enumerate(times):
                ds=[v['records'][i] for v in ranks];state=ds[0]['scheduler']
                if any((v['scheduler'],v['physical_rows'],v['graph_eligible'])!=(state,ds[0]['physical_rows'],ds[0]['graph_eligible']) for v in ds):raise ValueError('Ranks disagree on execution shape')
                probe=evidence.get(digest(state),{})
                row=dict(schema_version=1,run_id=run_id,workload=name,repeat=repeat,step=i,
                    timing_kind='clean_synchronized_engine_step',profiler_active=False,real_weights=True,
                    actual_ms=actual,scheduler=state,physical_rows=ds[0]['physical_rows'],graph_eligible=ds[0]['graph_eligible'],
                    capture_sizes=captures,deployment=deployment,flags=dict(DOOLY_EXECUTION_FINGERPRINT='1'),
                    execution_evidence=[probe[r] for r in sorted(probe)])
                validate_measurement(row);records.append(row)
                with sqlite3.connect(db) as con:save_measurement(con,row)
            print(f'[calibration] {name} clean repeat {repeat+1}: {len(times)} steps',flush=True)
    path=out/'clean-steps.jsonl'
    path.write_text(''.join(canonical(r)+'\n' for r in records))
    return path


def main():
    config=json.loads(Path(sys.argv[1]).read_text());collect(config,sys.argv[2],sys.argv[3])

if __name__=='__main__':main()
