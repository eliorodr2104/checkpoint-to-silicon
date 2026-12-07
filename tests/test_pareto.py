#!/usr/bin/env python3
"""Use the compiler report schema to test the C-search Pareto screening CLI."""
from contextlib import redirect_stdout
from io import StringIO
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import pareto


def report(weights, losses, checkpoint="0"):
    def scores(tokens):
        return {
            domain: {"nll_reference": 2, "nll": round(2 + math.log1p(delta / 100), 6),
                     "tokens": tokens, "delta_perplexity_pct": delta}
            for domain, delta in losses.items()
        }

    return {
        "architecture": "inkling2_loop", "languages": list(losses), "weights_bytes": weights,
        "sha256": {"checkpoint": [checkpoint * 64], "config.json": "1" * 64, "payload": "2" * 64},
        "search_cohort": {"version": 1, "ids_sha256": "a" * 64, "readout_mask_sha256": "b" * 64},
        "target": {"name": "Apple M4", "cpu": "apple-m4", "source": "probe", "memory": 16 * 1024**3,
                   "p_cores": 4, "e_cores": 6, "gpu_cores": 10},
        "vocabulary": {"tokens": 320, "readout_rows": 300},
        "quality": scores(18 * 511),
        "panels": {panel: scores(6 * 511) for panel in pareto.PANELS},
        "tuning": {"native_memory_bytes": 1},
    }


class ParetoTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)

    def write(self, name, data):
        path = self.root / (name + ".json")
        path.write_text(json.dumps(data), encoding="utf-8")
        return str(path)

    def run_archive(self, *args):
        output = StringIO()
        with redirect_stdout(output):
            status = pareto.main(["--study", "test-corpus-and-host", *args])
        return status, json.loads(output.getvalue())

    def test_strict_dominance_with_tradeoffs_and_ties_ignores_gate(self):
        best = report(100, {"en": 2, "code": 3})
        best.update(passed_quality_gate=False, gate={"decode": {"code": {"delta_perplexity_pct": 50}}})
        worse = report(110, {"en": 2, "code": 4})
        worse.update(passed_quality_gate=True, gate={"decode": {"code": {"delta_perplexity_pct": 0}}})
        files = [self.write("best", best), self.write("worse", worse),
                 self.write("tie", best), self.write("tradeoff", report(110, {"en": 1, "code": 4}))]
        status, result = self.run_archive(*files)
        self.assertEqual(status, 0)
        self.assertEqual(result["cohorts"][0]["frontier"], [files[0], files[2], files[3]])

    def test_panel_reversal_keeps_both_candidates(self):
        baseline = self.write("baseline", report(110, {"en": 2, "code": 2}))
        candidate = report(100, {"en": 1, "code": 1})
        for panel in ("heldout", "second_test"):
            candidate["panels"][panel]["code"].update(nll=2, delta_perplexity_pct=0)
        gap = 3 * math.log1p(.01)
        candidate["panels"]["audit"]["code"].update(nll=round(2 + gap, 6), delta_perplexity_pct=round(100 * math.expm1(gap), 3))
        contender = self.write("candidate", candidate)
        _, means = self.run_archive(baseline, contender)
        self.assertEqual(means["cohorts"][0]["frontier"], [contender])
        options = ["--panel-consensus", baseline, contender]
        _, consensus = self.run_archive(*options)
        self.assertEqual(consensus["cohorts"][0]["frontier"], [baseline, contender])
        self.write("candidate", report(100, {"en": 1, "code": 1}))
        _, consensus = self.run_archive(*options)
        self.assertEqual(consensus["cohorts"][0]["frontier"], [contender])

    def test_search_only_disagreement_excludes_removed_binary(self):
        baseline = report(110, {"en": 2, "code": 2})
        baseline.update(passed_quality_gate=False, verification={"mode": "search", "full_gate": "deferred",
                                                                "native_c_agrees": True})
        mismatch = report(100, {"en": 1, "code": 1})
        mismatch.update(passed_quality_gate=False, verification={"mode": "search", "full_gate": "deferred",
                                                                "native_c_agrees": False})
        files = [self.write("baseline", baseline), self.write("mismatch", mismatch)]
        status, result = self.run_archive(*files)
        self.assertEqual(status, 0)
        self.assertEqual(result["cohorts"][0]["frontier"], files[:1])
        self.assertIn("native/C disagreement", result["excluded"][0]["reason"])

    def test_explicit_domain_limit_and_missing_domain(self):
        kept = self.write("kept", report(110, {"en": 4, "code": 5}))
        loses_code = self.write("loses-code", report(100, {"en": 0, "code": 5.1}))
        absent_code = self.write("absent", report(90, {"en": -5}))
        status, result = self.run_archive("--max-ppl", "code=5", kept, loses_code, absent_code)
        self.assertEqual(status, 0)
        self.assertEqual(result["cohorts"][0]["frontier"], [kept])
        self.assertEqual([entry["report"] for entry in result["excluded"]], [loses_code, absent_code])

    def test_checkpoints_and_reference_scores_are_incompatible(self):
        original = self.write("original", report(100, {"en": 2}))
        checkpoint = self.write("checkpoint", report(90, {"en": 2}, checkpoint="3"))
        changed = report(110, {"en": 1})
        changed["panels"]["audit"]["en"]["nll_reference"] = 2.1
        different_reference = self.write("reference", changed)
        _, result = self.run_archive(original, checkpoint, different_reference)
        self.assertEqual([group["frontier"] for group in result["cohorts"]],
                         [[original], [checkpoint], [different_reference]])

    def test_equal_counts_and_teacher_do_not_join_different_search_inputs(self):
        baseline = self.write("baseline", report(110, {"en": 2}))
        changed_ids = report(90, {"en": 1})
        changed_ids["search_cohort"]["ids_sha256"] = "c" * 64
        changed_mask = report(90, {"en": 1})
        changed_mask["search_cohort"]["readout_mask_sha256"] = "d" * 64
        ids, mask = self.write("different-ids", changed_ids), self.write("different-mask", changed_mask)
        status, result = self.run_archive(baseline, ids, mask)
        self.assertEqual(status, 0)
        self.assertEqual([group["frontier"] for group in result["cohorts"]], [[baseline], [ids], [mask]])

    def test_legacy_reports_are_visible_without_a_frontier(self):
        certified = self.write("certified", report(110, {"en": 2}))
        first, second = report(100, {"en": 1}), report(120, {"en": 3})
        del first["search_cohort"], second["search_cohort"]
        legacy = [self.write("legacy-first", first), self.write("legacy-second", second)]
        status, result = self.run_archive(*legacy)
        self.assertEqual(status, 1)
        for path, group in zip(legacy, result["cohorts"]):
            self.assertEqual(group["status"], "unverified")
            self.assertEqual(group["candidates"][0]["report"], path)
            self.assertIsNone(group["frontier"])
        self.assertEqual(len(result["cohorts"]), 2)
        status, result = self.run_archive(*legacy, certified)
        self.assertEqual(status, 0)
        self.assertEqual([group["frontier"] for group in result["cohorts"]], [None, None, [certified]])

    def test_missing_gpu_energy_invalidates_axis_for_cohort(self):
        first = report(100, {"en": 2})
        first["performance"] = {
            "decode": {"prompt": 128, "tokens": 256, "drafts": "none (teacher-forced)",
                       "tokens_per_second": 100, "mj_per_token": 16, "gpu_mj_per_token": -1},
            "energy": "ri_energy_nj and IOReport",
        }
        no_gpu = self.write("no-gpu", first)
        first["performance"]["decode"]["gpu_mj_per_token"] = 1
        with_gpu = self.write("with-gpu", first)
        status, result = self.run_archive("--metric", "decode-cpu-gpu-mj", no_gpu, with_gpu)
        self.assertEqual(status, 1)
        group, = result["cohorts"]
        self.assertEqual(group["status"], "incomplete")
        self.assertIsNone(group["frontier"])
        self.assertIn("decode-cpu-gpu-mj", group["candidates"][0]["unavailable"])
        self.assertEqual(group["candidates"][1]["measurements"]["decode-cpu-gpu-mj"], 17)

    def test_decode_throughput_is_maximized(self):
        data = report(100, {"en": 2})
        data["performance"] = {
            "decode": {"prompt": 128, "tokens": 256, "drafts": "none (teacher-forced)", "tokens_per_second": 100}
        }
        slow = self.write("slow", data)
        data["performance"]["decode"]["tokens_per_second"] = 200
        fast = self.write("fast", data)
        _, result = self.run_archive("--metric", "decode-tps", slow, fast)
        self.assertEqual(result["cohorts"][0]["frontier"], [fast])

    def test_modeled_cost_dominates_only_beyond_both_residuals(self):
        faster = {"report": "faster", "weight_bytes": 100, "search_delta_ppl_pct": {"en": 2},
                  "predicted_ms_per_token": 3}
        slower = {"report": "slower", "weight_bytes": 110, "search_delta_ppl_pct": {"en": 2},
                  "predicted_ms_per_token": 4}
        self.assertEqual(pareto.frontier([faster, slower], (), latency_error=.51), ["faster", "slower"])
        self.assertEqual(pareto.frontier([faster, slower], (), latency_error=.49), ["faster"])

    def test_rss_requires_observation_and_is_independent_of_cap(self):
        small = self.write("small", report(100, {"en": 2}))
        large = self.write("large", report(110, {"en": 1}))
        cap = ["--max-rss-bytes", "4096"]
        status, result = self.run_archive(*cap, "--rss", small, "3000", small, large)
        self.assertEqual(status, 1)
        self.assertIn("peak-rss-bytes", result["cohorts"][0]["candidates"][1]["unavailable"])
        status, result = self.run_archive(*cap, "--rss", small, "3000", "--rss", large, "5000", small, large)
        self.assertEqual(status, 0)
        self.assertEqual(result["cohorts"][0]["frontier"], [small])
        self.assertEqual(result["excluded"][0]["report"], large)

    def test_rejects_malformed_and_nonfinite_search(self):
        invalid = report(100, {"en": 2})
        invalid["quality"]["en"]["nll"] = float("nan")
        path = self.write("nonfinite", invalid)
        duplicate = self.root / "duplicate.json"
        duplicate.write_text('{"weights_bytes":10,"weights_bytes":20}', encoding="utf-8")
        invalid_digest = report(100, {"en": 2})
        invalid_digest["search_cohort"]["ids_sha256"] = "def"
        invalid_version = report(100, {"en": 2})
        invalid_version["search_cohort"]["version"] = True
        status, result = self.run_archive(path, str(duplicate), self.write("bad-digest", invalid_digest),
                                          self.write("bad-version", invalid_version))
        self.assertEqual(status, 1)
        self.assertEqual(len(result["excluded"]), 4)
        self.assertFalse(result["cohorts"])


if __name__ == "__main__":
    unittest.main()
