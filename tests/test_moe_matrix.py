import io
import math
from pathlib import Path
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from moe_matrix import compare_logit_rows

try:
    import numpy
except ImportError:
    numpy = None


@unittest.skipUnless(numpy is not None, 'MoE KL study requires NumPy')
class LogitRows(unittest.TestCase):
    def stream(self, *values):
        return io.BytesIO(struct.pack(f'{len(values)}f', *values))

    def test_masked_rows_and_different_winners(self):
        ref = self.stream(100, 100, -math.inf, 0, math.log(3), -math.inf)
        candidate = self.stream(100, 100, -math.inf, math.log(3), 0, -math.inf)
        result = compare_logit_rows(ref, candidate, 3, 2)
        self.assertAlmostEqual(result['kl'], math.log(3) / 4, places=5)
        self.assertEqual(result['top1'], 0.5)

    def test_bad_rows_do_not_enter_results(self):
        for row in [(1,), (1, 0, 0), (1, float('nan')), (1, -math.inf), (-math.inf, -math.inf)]:
            with self.subTest(row=row), self.assertRaises(ValueError):
                compare_logit_rows(self.stream(1, 0), self.stream(*row), 2, 1)


if __name__ == '__main__':
    unittest.main()
