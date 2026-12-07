import copy
import unittest
from pathlib import Path
import sys
import tempfile
import threading
from doolyprof.tests.pr_attention_matrix import attention_cells,summarize,run_gpu_queue
from doolyprof.tests.quantized_variant_check import preservation
from doolyprof.tests.attention_accuracy_probe import relative_error


class PRAttentionMatrixTest(unittest.TestCase):
    def test_variant_keeps_quantization_and_unrelated_configuration(self):
        config={'rope_theta':10000,'max_position_embeddings':32768,'hidden_size':896,
                'quantization_config':{'quant_method':'gptq','bits':4,'group_size':128}}
        original=copy.deepcopy(config)
        for name,key in [('theta_x2','rope_theta'),('table_x2','max_position_embeddings')]:
            variant,changes=preservation(config,name)
            self.assertEqual(variant['quantization_config'],config['quantization_config'])
            self.assertEqual(variant[key],config[key]*2)
            self.assertEqual(len(changes),1)
        self.assertEqual(config,original)

    def test_accuracy_is_reference_specific(self):
        self.assertAlmostEqual(relative_error(10,10),0)
        self.assertAlmostEqual(relative_error(10,100),.9)
        self.assertAlmostEqual(relative_error(100,10),9)
        for reference in (0,-1,float('nan')):
            with self.assertRaises(ValueError):relative_error(10,reference)

    def test_independent_model_backend_dtype_process_cells(self):
        self.assertEqual(len(list(attention_cells(['small','large'],['fa','fi'],['bf16','fp16'],3))),24)

    def test_summary_keeps_target_gap_and_workload_separate(self):
        rows=[]
        for gap in (0,200):
            for method in ('busy','graph'):
                rows.append(dict(model='m',backend='fa',dtype='bf16',workload=0,gap_us=gap,warmup=100,
                    method=method,process=0,measured_us=10,eager_event_relative_error=.9,
                    eager_wall_relative_error=.9,graph_relative_error=None,graph_correctness_passed=False))
        result=summarize(rows)
        self.assertEqual(len(result),4)
        self.assertTrue(all(r['median_relative_errors']['graph_relative_error'] is None for r in result))
        self.assertTrue(all(not r['graph_correctness_passed'] for r in result))

    def test_gpu_queues_overlap_but_never_share_one_device(self):
        barrier=threading.Barrier(2)
        lock=threading.Lock()
        active={0:0,1:0}
        seen=[]
        def run(label,command,gpu_id):
            with lock:
                active[gpu_id]+=1
                self.assertEqual(active[gpu_id],1)
                seen.append((label,gpu_id))
            barrier.wait(timeout=5)
            with lock:active[gpu_id]-=1
        jobs=[('r0',[],0),('r1',[],1),('r2',[],0),('r3',[],1)]
        run_gpu_queue(jobs,[0,1],run,threading.Event())
        self.assertEqual(sorted(seen),[('r0',0),('r1',1),('r2',0),('r3',1)])

    def test_duplicate_gpu_ids_cannot_launch_overlapping_queues(self):
        with self.assertRaises(ValueError):
            run_gpu_queue([], [0,0], lambda *a,**k:None,threading.Event())

    def test_cancellation_stops_own_child_process(self):
        from doolyprof.tests.diagnostic_matrix import run_child
        cancel=threading.Event()
        trigger=threading.Timer(.1,cancel.set)
        with tempfile.TemporaryDirectory() as temp:
            trigger.start()
            try:
                with self.assertRaises(KeyboardInterrupt):
                    run_child([sys.executable,'-c','import time; time.sleep(30)'],{},Path(temp),
                              Path(temp),timeout_seconds=10,cancel_event=cancel)
            finally:trigger.cancel()

    def test_summaries_do_not_pool_devices(self):
        row=dict(model='m',backend='fa',dtype='bf16',workload=0,gap_us=0,warmup=100,method='graph',
                 process=0,measured_us=10,eager_event_relative_error=.9,eager_wall_relative_error=.9,
                 graph_relative_error=.01,graph_correctness_passed=True)
        result=summarize([dict(row,physical_gpu=0),dict(row,physical_gpu=1)])
        self.assertEqual(len(result),2)
        self.assertEqual({r['physical_gpu'] for r in result},{0,1})


if __name__=='__main__':unittest.main()
