"""Each depth counts experts absent from the whole preceding window."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from draft_routes import adjacent_order, cold_profile, new_counts, vocabulary_order


class DraftRoutes(unittest.TestCase):
    def test_adjacent(self):
        rows = [[[2, 0, 8], [0, 2, 8], [1, 3, 8]]]
        self.assertEqual(list(adjacent_order([1]*9, [4, 4, 1, 4, 4, 4, 4, 4, 4], rows)),
                         [2, 0, 1, 3, 4, 5, 6, 7, 8])

    def test_vocabulary(self):
        self.assertEqual(vocabulary_order(["4 4 1 4 2", "2 4 0"], 6), [4, 0, 1, 2, 3, 5])
        for bad in ([], ["0"], ["1 -1"], ["2 3"], ["1 6"]):
            with self.assertRaises(ValueError):
                vocabulary_order(bad, 6)

    def test_constant_and_disjoint(self):
        self.assertEqual(new_counts([[1, 2]] * 9), [4] + [0] * 7)
        self.assertEqual(new_counts([[i] for i in range(10)]), [3] * 8)

    def test_resident_mass_and_boundaries(self):
        profile = cold_profile([[[0]] * 104, [[1]] * 104], [2, 1, 3])
        self.assertEqual(profile[0], [0] + [1] * 8)
        self.assertEqual(profile[1:], [[.25] + [0] * 8] * 3)
        with self.assertRaises(ValueError):
            cold_profile([[[0]] * 103], [1])

    def test_reuse_after_gap(self):
        rows = [[0, 3]] * 5 + [[0, 2], [0, 1], [1, 2]]
        self.assertEqual(new_counts(rows), [2, 1, 0, 0, 0, 0, 0, 0])
        with self.assertRaises(ValueError):
            new_counts(rows[:-1])


if __name__ == "__main__":
    unittest.main()
