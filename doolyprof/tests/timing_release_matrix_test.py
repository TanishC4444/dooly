import unittest
from doolyprof.tests.timing_release_matrix import cells, validate_samples


class TimingReleaseMatrixTest(unittest.TestCase):
    def test_full_unique_matrix_includes_transfers_and_both_layouts(self):
        planned = list(cells())
        self.assertEqual(len(planned), 216)
        self.assertEqual(len(set(planned)), 216)
        for op in ('linear', 'copy', 'cast'):
            self.assertIn((op, 'bfloat16', 512, 'strided', 'copy'), planned)
        self.assertEqual(len(planned)*4*3*3, 7776)

    def test_invalid_timings_cannot_be_reported_as_success(self):
        for samples in ([], [0], [-1], [float('nan')], [float('inf')]):
            with self.subTest(samples=samples), self.assertRaises(AssertionError):
                validate_samples(samples)
        validate_samples([.001, .004])


if __name__ == '__main__':
    unittest.main()
