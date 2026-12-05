"""CPU checks for conservative RoPE latency-sharing screening."""
import unittest
from doolyprof.tests.rope_timing_reuse import assess


def rows(times, kernel="rope"):
    return [dict(median_us=t, device_work=[[dict(kind="kernel", name=kernel)]],
                 module_state_hash="state", output_sample=[0.5]) for t in times]


class ReuseScreenTest(unittest.TestCase):
    def test_same_time_and_device_work_is_candidate(self):
        self.assertTrue(assess(rows([10, 10.1, 10.2]), rows([10.1, 10.2, 10.3]))["candidate"])

    def test_same_kernel_but_large_table_cost_is_rejected(self):
        self.assertFalse(assess(rows([30, 30.1, 30.2]), rows([100, 100.1, 100.2]))["candidate"])

    def test_noise_or_missing_repeats_rejected(self):
        self.assertFalse(assess(rows([10, 14, 10]), rows([10, 10, 10]))["candidate"])
        self.assertFalse(assess(rows([10, 10]), rows([10, 10, 10]))["candidate"])

    def test_changed_execution_rejected_even_with_same_time(self):
        self.assertFalse(assess(rows([10, 10, 10]), rows([10, 10, 10], "different"))["candidate"])


if __name__ == "__main__":
    unittest.main()
