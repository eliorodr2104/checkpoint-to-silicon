import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

from tools.certify import evidence
from tools.certify.plan import overlap
from tools.measurement import guard


class Provenance(unittest.TestCase):
    def test_overlap_is_never_claimed_without_cohort_ids(self):
        self.assertIn("no search or gate cohort ids", overlap({"search_cohort": {"ids_sha256": None}}))
        full = {"search_cohort": {"ids_sha256": "a"}, "workload_cohorts": {"gate_ids_sha256": "b"}}
        self.assertIn("no overlap checker", overlap(full))

    def test_run_refuses_a_dirty_tree_unless_allowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = Namespace(command="run", out=str(Path(tmp) / "run"), allow_dirty=False)
            self.assertEqual(evidence.run(args, {}, lambda o: {"evaluator": {"dirty": True}}), 7)
            self.assertFalse((Path(tmp) / "run").exists())

    def test_power_reads_the_source_name(self):
        out = "Now drawing from 'Battery Power'\n -InternalBattery-0\t26%"
        original = guard.output
        guard.output = lambda *a: out
        try:
            self.assertEqual(guard.power(), "Battery Power")
        finally:
            guard.output = original


if __name__ == "__main__":
    unittest.main()
