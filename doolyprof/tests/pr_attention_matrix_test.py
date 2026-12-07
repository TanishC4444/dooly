import copy
import unittest
from doolyprof.tests.pr_attention_matrix import attention_cells,summarize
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


if __name__=='__main__':unittest.main()
