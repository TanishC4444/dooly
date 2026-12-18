"""Synthetic CPU contracts for clean calibration; these are not GPU measurements."""
import copy
import contextlib
import types
import io
import json
import math
from pathlib import Path
import sqlite3
import sys
import tempfile
from types import SimpleNamespace as N
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from doolyprof.calibration import records as r
from doolyprof.calibration.baseline import predict_strict, IncompletePrediction
from doolyprof.calibration.commands import validate_config
from doolysim.core.padding_policy import PaddingPolicy,PaddingAwarePredictor


def record(n=257,workload='one',repeat=0):
    scheduler=dict(prefill=[[n,0]],decode=[],total_tokens=n)
    fp=dict(schema_version=1,probe=dict(scheduler=scheduler),streams=[[dict(kind='kernel',name='synthetic-test-kernel')]])
    fp['sha256']=r.digest(fp)
    return dict(schema_version=1,timing_kind='clean_synchronized_engine_step',profiler_active=False,
        real_weights=True,synthetic_contract=True,actual_ms=90.,scheduler=scheduler,
        graph_eligible=True,physical_rows=((n+15)//16)*16,capture_sizes=list(range(16,1025,16)),
        flags=dict(DOOLY_EXECUTION_FINGERPRINT='1'),workload=workload,repeat=repeat,
        deployment=dict(model='test',checkpoint='test-weights',engine='test-engine',device='test-device',tp=1,
            dtype='bfloat16',backend='test',source=dict(commit='synthetic'),runtime=dict(version=1),
            padding_operation_keys=['aten::linear_aaaaaaaa']),
        execution_evidence=[dict(rank=0,fingerprint=fp,scheduler=scheduler,physical_rows=((n+15)//16)*16,graph_eligible=True)])


def baseline(row,cache='cache-one'):
    return dict(padding=True,deployment_key=r.deployment_key(row['deployment']),capture_sizes=row['capture_sizes'],
        operation_keys=row['deployment']['padding_operation_keys'],cache_sha256=cache,inventory_sha256='inventory',simulator_source='test-source')


class CalibrationTests(unittest.TestCase):
    def test_roundtrip_signed_residual_and_stale_baseline(self):
        con=sqlite3.connect(':memory:');row=record();b=baseline(row)
        k=r.save_residual(con,row,b,100.)
        rs=r.load_residuals(con,k);self.assertEqual(rs[0]['residual_ms'],-10.);self.assertAlmostEqual(rs[0]['log_ratio'],math.log(.9))
        other=r.save_residual(con,row,baseline(row,'changed-cache'),110.)
        self.assertNotEqual(k,other);self.assertEqual(len(r.load_residuals(con,k)),1)
        with self.assertRaises(ValueError):r.save_residual(con,row,b,99.)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'records.jsonl';r.export_records(con,p);two=sqlite3.connect(':memory:');r.import_records(two,p);r.import_records(two,p)
            self.assertEqual(r.load_residuals(two,k),rs)

    def test_reject_traced_dummy_missing_evidence_and_wrong_padding(self):
        for field,value in [('profiler_active',True),('real_weights',False),('execution_evidence',[]),('physical_rows',264),('actual_ms',float('nan'))]:
            row=record();row[field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):r.validate_measurement(row)
        row=record();row['execution_evidence'][0]['fingerprint']['streams'][0][0]['name']='tampered'
        with self.assertRaises(ValueError):r.validate_measurement(row)
        row=record();b=baseline(row);b['padding']=False
        with self.assertRaises(ValueError):r.save_residual(sqlite3.connect(':memory:'),row,b,100.)

    def test_scheduler_replay_retains_mixed_context(self):
        state=dict(prefill=[[257,32]],decode=[1024,2048],total_tokens=259)
        self.assertEqual(r.scheduler_state(r.replay(state)),state)
        bad=copy.deepcopy(state);bad['total_tokens']=258
        with self.assertRaises(ValueError):r.replay(bad)

    def test_strict_prediction_no_fallback_and_physical_rows(self):
        row=record();calls=[]
        def lookup(key,**kwargs):calls.append(kwargs['num_tokens']);return 100.
        base=N(model_operations={('aten::linear','aaaaaaaa'):1},context_split_ops=set(),model_collectives=[],latency_predictor=N(predict_simple=lookup))
        def estimate(s,step_id=-1,execution_rows=None):
            return base.latency_predictor.predict_simple('aten::linear_aaaaaaaa',num_tokens=execution_rows['aten::linear_aaaaaaaa'])
        base.estimate_step_latency=estimate
        padded=PaddingAwarePredictor(base,PaddingPolicy(tuple(row['capture_sizes']),('aten::linear_aaaaaaaa',)))
        self.assertEqual(predict_strict(base,padded,row),100.);self.assertEqual(calls,[272])
        base.latency_predictor.predict_simple=lambda *a,**k:float('nan')
        with self.assertRaises(IncompletePrediction):predict_strict(base,padded,row)
        base.estimate_step_latency=lambda *a,**k:100.
        with self.assertRaises(IncompletePrediction):predict_strict(base,padded,row)

    def test_fitting_cache_baseline_guard_and_cpu_prediction(self):
        from doolysim.full_model_rf import fit_cached,correct
        con=sqlite3.connect(':memory:');key=None
        for i,n in enumerate(range(128,896,32)):
            row=record(n,workload='workload-'+str(i%4));key=r.save_residual(con,row,baseline(row),100.)
        with tempfile.TemporaryDirectory() as d:
            model,path=fit_cached(con,key,d,trees=8)
            self.assertIn('prefill',model['models']);mtime=path.stat().st_mtime_ns
            self.assertGreater(model['coverage']['prefill'][0],128)
            self.assertLess(model['coverage']['prefill'][1],864)
            self.assertGreaterEqual(model['validation']['prefill']['validated_correction_states'],4)
            con.row_factory=sqlite3.Row
            cached,p=fit_cached(con,key,d,trees=8);self.assertEqual(path.stat().st_mtime_ns,mtime)
            row=record(512);row.pop('actual_ms');row.pop('execution_evidence')
            self.assertAlmostEqual(correct(cached,key,row,100.),90.,places=6)
            from doolysim.full_model_rf import FullModelResidualPredictor
            base=N(model_operations={('aten::linear','aaaaaaaa'):1},context_split_ops=set(),model_collectives=[],latency_predictor=N(predict_simple=lambda *a,**k:100.))
            base.estimate_step_latency=lambda sched,step_id=-1,execution_rows=None:base.latency_predictor.predict_simple('aten::linear_aaaaaaaa',num_tokens=execution_rows['aten::linear_aaaaaaaa'])
            padded=PaddingAwarePredictor(base,PaddingPolicy(tuple(record()['capture_sizes']),('aten::linear_aaaaaaaa',)))
            facade=FullModelResidualPredictor(padded,cached,key,allow_extrapolation=True)
            self.assertAlmostEqual(facade.estimate_step_latency(r.replay(row['scheduler']),eligible=True),90.,places=6)
            base.latency_predictor.predict_simple=lambda *a,**k:float('nan')
            with self.assertRaises(ValueError):facade.estimate_step_latency(r.replay(row['scheduler']),eligible=True)

            with self.assertRaises(ValueError):correct(cached,'stale',row,100.)
            row['scheduler']['prefill']=[[2048,0]];row['scheduler']['total_tokens']=2048;row['physical_rows']=2048
            self.assertEqual(correct(cached,key,row,100.),100.)
            self.assertAlmostEqual(correct(cached,key,row,100.,allow_extrapolation=True),90.,places=6)
            row['physical_rows']=2047
            with self.assertRaises(ValueError):correct(cached,key,row,100.,allow_extrapolation=True)

    def test_selectivity_reduces_overshoot_and_retains_large_corrections(self):
        from doolysim.full_model_rf import select_correction_policy,shrink_log_ratio
        # Synthetic held-out labels: weak corrections are harmful, strong
        # corrections are useful. Shared-state repetitions must not gain votes.
        obs=[(i,100.,100.,.003) for i in range(12)]
        obs += [(i,100.,110.,math.log(1.12)) for i in range(12,13)]
        policy,report=select_correction_policy(obs)
        self.assertLess(report['selected']['regressions'],report['unselective']['regressions'])
        self.assertLessEqual(report['selected']['mape'],report['unselective']['mape']+.01+1e-10)
        self.assertEqual(shrink_log_ratio(.001,policy),0.)
        self.assertGreater(shrink_log_ratio(math.log(1.1),policy),0.)
        self.assertAlmostEqual(shrink_log_ratio(-math.log(1.1),policy),-shrink_log_ratio(math.log(1.1),policy))
        repeated=obs+[obs[0]]*30
        self.assertEqual(select_correction_policy(repeated)[0],policy)
        self.assertEqual(select_correction_policy(repeated)[1]['states'],13)
        # Very strong phase-wide gain and little added error: preserve the RF.
        strong=[(i,100.,150.,math.log(1.5)) for i in range(20)]
        strong.append((20,100.,100.,.001))
        policy2,report2=select_correction_policy(strong)
        self.assertFalse(report2['risk_triggered'])
        self.assertEqual(policy2,dict(alpha=1.,deadband=0.))
        with self.assertRaises(ValueError):select_correction_policy([])

    def test_export_import_includes_calibration(self):
        from doolyprof.profiler.db import init_schema
        from doolyprof.profiles import export_db,import_tree,verify_tree
        with tempfile.TemporaryDirectory() as d:
            db=str(Path(d)/'one.db');con=sqlite3.connect(db);init_schema(con);row=record();key=r.save_residual(con,row,baseline(row),100.);con.commit();con.close()
            export_db(db,Path(d)/'tree');self.assertTrue((Path(d)/'tree/calibration/records.jsonl').exists())
            other=str(Path(d)/'two.db');import_tree(Path(d)/'tree',other)
            con=sqlite3.connect(other);self.assertEqual(len(r.load_residuals(con,key)),1)
            self.assertFalse(verify_tree(Path(d)/'tree')[0])

    def test_cpu_replay_can_use_stored_measurements_without_sidecar(self):
        from doolyprof.calibration.commands import finalize
        with tempfile.TemporaryDirectory() as d:
            db=str(Path(d)/'records.db');row=record()
            with sqlite3.connect(db) as con:r.save_measurement(con,row)
            with patch('doolyprof.calibration.baseline.compute_residuals',return_value=['baseline']) as compute:
                self.assertEqual(finalize(db,'cache',None,None)['measurements'],1)
                self.assertEqual(compute.call_args.args[2],[row])
            other=record();other['deployment']['checkpoint']='different-real-weights'
            with sqlite3.connect(db) as con:r.save_measurement(con,other)
            with self.assertRaises(ValueError):finalize(db,'cache',None,None)

    def test_first_worker_call_preserves_armed_profiler(self):
        from doolyprof.calibration import worker
        class FakeWorker:
            def execute_model(self, output):
                self.model_runner._determine_batch_execution_and_padding()
                return 'completed'
        module=types.ModuleType('vllm.v1.worker.gpu_worker');module.Worker=FakeWorker
        with patch.dict(sys.modules,{'vllm.v1.worker.gpu_worker':module}):
            cls=worker.__getattr__('CalibrationWorker')
        w=cls();w.rank=0
        w.model_runner=N(_determine_batch_execution_and_padding=lambda:('NONE',N(num_tokens=257)))
        active=object();w._cal_prof=active;w._cal_records=[];w._cal_config=dict(profile=True)
        import torch
        with patch.object(torch.cuda,'synchronize'),patch.object(torch.profiler,'record_function',return_value=contextlib.nullcontext()):
            self.assertEqual(w.execute_model(r.replay(record()['scheduler'])),'completed')
        self.assertIs(w._cal_prof,active);self.assertEqual(len(w._cal_records),1)

    def test_device_attribution_uses_launch_ownership_not_gpu_time_overlap(self):
        from doolyprof.calibration.worker import scope_fingerprint
        es=[dict(cat='user_annotation',name='step',ts=0,dur=100,pid=1,tid=1),
            dict(cat='cpu_op',name='aten::mm',ts=5,dur=10,pid=1,tid=1,args={'External id':7}),
            dict(cat='cuda_runtime',name='cudaLaunchKernel',ts=8,dur=1,pid=1,tid=1,args={'correlation':11,'External id':7}),
            dict(cat='kernel',name='actual-gpu-kernel',ts=1000,dur=5,pid=0,tid=9,args={'correlation':11,'External id':7,'stream':3})]
        fp=scope_fingerprint(dict(traceEvents=es),'step',{});self.assertTrue(fp['streams'])
        with self.assertRaises(ValueError):scope_fingerprint(dict(traceEvents=es[:-1]),'step',{})

    def test_cli_collect_requires_real_gpu_count_and_keeps_flag(self):
        from doolyprof import cli
        with tempfile.TemporaryDirectory() as d:
            config=dict(model='model',checkpoint='checkpoint',tp=2,dtype='bfloat16',backend='FLASHINFER',
                padding_operation_keys=['aten::linear_aaaaaaaa'],workloads=[dict(name='prefill',requests=[dict(prompt_tokens=128,output_tokens=1)])])
            path=Path(d)/'config.json';path.write_text(json.dumps(config))
            argv=['--model','model','--tp','2','--attention-backend','FLASHINFER','--out',d,
                  '--calibration-config',str(path),'--calibration-cache-dir',str(Path(d)/'cache')]
            with patch.object(cli,'_choose_gpus',return_value=('0,1',[],None)) as choose,patch.object(cli,'_run',return_value=0),patch.object(cli,'_release'):
                self.assertEqual(cli.cmd_run(argv),0);self.assertEqual(choose.call_args.args,(2,))
            config['workloads'][0]['name']='../unsafe'
            with self.assertRaises(ValueError):validate_config(config)


if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(CalibrationTests))
    sys.exit(not result.wasSuccessful())
