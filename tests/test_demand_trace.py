"""Causal deadline accounting for the optional early-router probe."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from demand_trace import early_router


class EarlyRouter(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"position": 42, "route": 3, "enter": 1, "exit": 8,
             "early_router": {"plan": 5, "start": 4, "end": 7, "candidates": [[1, 16], [2, 16]]}},
            {"position": 42, "plan": 5, "enter": 9,
             "experts": [{"id": 1, "source": "miss", "bytes": 16, "eligible": 10, "submit": 10, "ready": 20},
                         {"id": 3, "source": "slot_ready", "bytes": 16}]}]

    def test_correct_cold_prediction_can_still_miss_the_deadline(self):
        r = early_router(self.rows, 1, 4)
        self.assertEqual((r["predicted"], r["hits"], r["matched_late_misses"]), (2, 1, 1))
        self.assertEqual((r["unused_candidate_bytes"], r["late_misses_with_service_within_lead"]), (16, 0))
        self.rows[1]["experts"][0]["ready"] = 12
        self.assertEqual(early_router(self.rows, 1, 4)["late_misses_with_service_within_lead"], 1)

    def test_a_probe_must_precede_the_matching_visit_in_the_same_token(self):
        for field, value in [("plan", 6), ("position", 43), ("enter", 6)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                altered = deepcopy(self.rows)
                altered[1][field] = value
                early_router(altered, 1, 4)


if __name__ == "__main__":
    unittest.main()
