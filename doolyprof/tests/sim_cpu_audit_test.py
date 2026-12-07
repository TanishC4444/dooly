"""Accounting guards: nested CPU work and waits must not be double counted."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from doolyprof.tests.sim_cpu_audit import HostRecorder


class HostRecorderTest(unittest.TestCase):
    def test_nested_exclusive_cpu_and_wall_time(self):
        r=HostRecorder()
        with patch('time.perf_counter_ns',side_effect=[0,10,40,100]), \
             patch('time.thread_time_ns',side_effect=[0,10,20,40]):
            with r.measure('outer'):
                with r.measure('inner'):pass
        inner,outer=r.rows
        self.assertEqual(inner['cpu_ms'],10/1e6)
        self.assertEqual(outer['cpu_ms'],40/1e6)
        self.assertEqual(outer['self_cpu_ms'],30/1e6)
        self.assertEqual(outer['self_wall_ms'],70/1e6)
        self.assertEqual(sum(x['self_cpu_ms'] for x in r.rows),outer['cpu_ms'])

    def test_wrappers_preserve_arguments_results_and_exceptions(self):
        def call(x,*,extra):return x+extra
        owner=SimpleNamespace(call=call);r=HostRecorder();r.wrap(owner,'call','component')
        self.assertEqual(owner.call(2,extra=3),5)
        with self.assertRaises(TypeError):owner.call(2)
        self.assertEqual(len(r.rows),2)
        r.restore();self.assertIs(owner.call,call);self.assertEqual(r.stack,[])

    def test_missing_component_cannot_be_replaced_by_zero(self):
        with self.assertRaises(AttributeError):HostRecorder().wrap(SimpleNamespace(),'missing','required')


if __name__=='__main__':unittest.main()
