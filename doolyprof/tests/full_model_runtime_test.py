"""Synthetic deployment contracts; real scheduling/accuracy is checked separately."""
import copy
import math
import os
import pickle
import sqlite3
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as N
from unittest.mock import patch
import pytest

from doolyprof.calibration import records as records
from doolyprof.tests.calibration_test import record, baseline
from doolysim import full_model_runtime as runtime


class ConstantRatio:
    def predict(self, rows):return [math.log(1.1)]*len(rows)


def artifact(row, identity):
    return dict(baseline_id=records.digest(identity),padding_policy=dict(capture_sizes=row['capture_sizes'],operation_keys=row['deployment']['padding_operation_keys']),
                models=dict(prefill=ConstantRatio()),coverage=dict(prefill=[1,1024]),
                feature_bounds=dict(prefill=dict(low=[-100]*10,high=[100]*10)))


def test_fingerprint_flag_required_before_loading():
    with patch.dict(os.environ,{'DOOLY_EXECUTION_FINGERPRINT':'0'}),pytest.raises(ValueError,match='FINGERPRINT'):
        runtime.FullModelStepTiming('missing','missing','missing')


def test_changed_baseline_cannot_rebind_saved_forest():
    row=record();identity=baseline(row);art=artifact(row,identity)
    with tempfile.TemporaryDirectory() as directory:
        db=Path(directory)/'data.db';saved=Path(directory)/'model.pkl';out=Path(directory)/'bound.pkl'
        with sqlite3.connect(db) as con:
            records.save_residual(con,row,identity,100.)
            identities=[tuple(v) for v in con.execute('SELECT measurement_id,predicted_ms,residual_ms,log_ratio FROM full_model_residuals ORDER BY measurement_id')]
        art['settings']={};art['training_key']=records.digest(dict(baseline_id=art['baseline_id'],data=identities,settings={}))
        saved.write_bytes(pickle.dumps(art))
        dispatcher=N(resolve=lambda s:dict(physical_rows=row['physical_rows'],graph_eligible=True))
        with patch.dict(os.environ,{'DOOLY_EXECUTION_FINGERPRINT':'1'}), \
             patch.object(runtime,'make_predictor',return_value=(None,None,identity)), \
             patch.object(runtime,'RecordedDispatcher',return_value=dispatcher), \
             patch.object(runtime,'predict_strict',return_value=101.), \
             pytest.raises(ValueError,match='recompute residuals'):
            runtime.prepare_bundle(saved,db,'unused',out)
        assert not out.exists()
        assert pickle.loads(saved.read_bytes())['baseline_id']==art['baseline_id']


def test_changed_runtime_identity_rejected():
    row=record();identity=baseline(row)
    bundle=dict(schema_version=1,timing_kind='clean_synchronized_engine_step',
                artifact=artifact(row,identity),identity=identity,reference_measurement=row)
    with tempfile.TemporaryDirectory() as directory:
        path=Path(directory)/'runtime.pkl';path.write_bytes(pickle.dumps(bundle))
        with patch.dict(os.environ,{'DOOLY_EXECUTION_FINGERPRINT':'1'}), \
             patch.object(runtime,'make_predictor',return_value=(None,None,dict(identity,cache_sha256='changed'))), \
             pytest.raises(ValueError,match='source/cache/inventory'):
            runtime.FullModelStepTiming(path,'unused','unused')


@pytest.mark.parametrize('bounded_fallback',[False,True])
def test_corrected_and_fallback_steps_keep_whole_step_boundary(bounded_fallback):
    from doolysim.core.padding_policy import PaddingPolicy
    row=record();identity=baseline(row);art=artifact(row,identity)
    if bounded_fallback:art['coverage']['prefill']=[1,128]
    timing=runtime.FullModelStepTiming.__new__(runtime.FullModelStepTiming)
    timing.bundle=dict(artifact=art,identity=identity)
    timing.allow_extrapolation=False;timing.base=N()
    timing.padded=N(policy=PaddingPolicy(tuple(row['capture_sizes']),tuple(row['deployment']['padding_operation_keys'])))
    timing.dispatcher=N(resolve=lambda output:dict(scheduler=row['scheduler'],physical_rows=row['physical_rows'],graph_eligible=True,dispatch_mode='synthetic'))
    with patch.dict(os.environ,{'DOOLY_EXECUTION_FINGERPRINT':'1'}),patch.object(runtime,'predict_strict',return_value=100.):
        result=timing.estimate(N())
    assert result['engine_step_ms']==pytest.approx(100. if bounded_fallback else 110.)
    assert result['cpu_included'] is True and result['additional_cpu_ms']==0
    assert result['execution_rows']=={'aten::linear_aaaaaaaa':272}


def test_async_and_wrong_capacity_rejected():
    timing=runtime.FullModelStepTiming.__new__(runtime.FullModelStepTiming)
    deployment=dict(model='Qwen/Qwen3-32B',backend='FLASHINFER',tp=2,dtype='bfloat16',runtime=dict(
        max_model_len=16384,max_num_seqs=256,max_num_batched_tokens=8192,
        engine_args=dict(block_size=16,num_gpu_blocks_override=10000)))
    timing.bundle=dict(reference_measurement=dict(deployment=deployment))
    config=N(model_config=N(dtype='bfloat16',max_model_len=16384),scheduler_config=N(async_scheduling=True,max_num_seqs=256,max_num_batched_tokens=8192),
             cache_config=N(enable_prefix_caching=False,cache_dtype='auto'),speculative_config=None,lora_config=None,
             parallel_config=N(data_parallel_size=1,enable_expert_parallel=False))
    sim=N(model_name=deployment['model'],backend='FLASHINFER',tensor_parallel_size=2,vllm_config=config,block_size=16,num_blocks=10000)
    with patch.dict(sys.modules,{'vllm':N(__version__='0.17.1')}):
        with pytest.raises(ValueError,match='asynchronous'):timing.validate_simulator(sim)
        config.scheduler_config.async_scheduling=False
        timing.validate_simulator(sim)
        sim.num_blocks=9999
        with pytest.raises(ValueError,match='KV block'):timing.validate_simulator(sim)
