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


def plan(index, loss):
    value = report(100, {"en": loss, "code": loss})
    value["sha256"].update(binary=f"{index:064x}", payload=f"{index + 10:064x}", experts=f"{index + 20:064x}")
    value["verification"] = {"native_c_agrees": True}
    return value


def ablation(a, b, decode=(2, 3), prefill=(-2, -3)):
    cap = 64 << 20
    case = {
        "schema": 1, "comparison": "equal-weight-plans", "mode": "teacher-forced", "process": "fresh-per-request",
        "order": "ABBA", "repetitions": len(decode), "warmup_per_variant": 1, "max_load": None,
        "host": {"platform": "macOS", "architecture": "arm64", "hardware": {"model": "Mac16,1", "cpu": "Apple M4"}},
        "energy_meter": None, "timeout_seconds": 300,
        "weight_payload_bytes": 100, "memory_budget_bytes": cap, "memory_budget_bytes_by_role": {"A": cap, "B": cap},
        "input": {"sha256": "f" * 64, "prompt_tokens": 64, "continuation_tokens": 16, "generation_limit": None},
        "artifacts": {}, "controls": {}, "repeatability_checks": [], "samples": [],
    }
    for role, value in zip("AB", (a, b)):
        sha = value["sha256"]
        path = f"{role}.experts"
        case["artifacts"][role] = {
            "binary": {"sha256": sha["binary"]}, "core": {"sha256": sha["payload"], "bytes": 60},
            "sidecar": {"path": path, "sha256": sha["experts"], "bytes": 40},
            "search_cohort": dict(value["search_cohort"]), "weight_payload_bytes": 100,
        }
        case["controls"][role] = {"MODEL_EXPERT_FILE": path, "MODEL_MEMORY": "64M", "MODEL_THREADS": "4",
                                  "MODEL_REUSE": "0", "MODEL_DRAFT": "0", "MODEL_SKIP": "0", "MODEL_KV": "0",
                                  "MODEL_BENCH_STEP": "1", "MODEL_PREFILL": "neon", "MODEL_DECODE": "cpu", "MODEL_SME_DECODE": "0"}

    def sample(role):
        return {"role": role, "native": {"prompt_tokens": 64, "decode_steps": 16, "reused_tokens": 0,
                                        "memory_budget_bytes": cap, "weights_bytes": 60}}

    for role in "ABBA":
        proof = sample(role)
        checksum = ("a" if role == "A" else "b") * 16
        proof["native"]["bench_checksum"] = checksum
        proof["output"] = {"bench_checksum": checksum, "generated_tokens": 0}
        case["repeatability_checks"].append(proof)
    for block, (p, d) in enumerate(zip(prefill, decode), 1):
        for position, role in enumerate("ABBA", 1):
            timed = sample(role)
            timed.update(block=block, position=position)
            timed["native"].update(prefill_ms=10 + (p if role == "B" else 0), decode_ms=20 + (d if role == "B" else 0))
            case["samples"].append(timed)
    return case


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

    def test_paired_phase_axis_and_role_reversal(self):
        a, b = plan(1, 1), plan(2, 2)
        a["passed_quality_gate"], b["passed_quality_gate"] = False, True
        paths = [self.write("a", a), self.write("b", b)]
        first = self.write("ab", ablation(a, b))
        second = self.write("ba", ablation(b, a, decode=(-1, -2), prefill=(2, 3)))
        cases = ["--ablation", first, "--ablation", second, *paths]
        _, result = self.run_archive("--ablation-phase", "decode", *cases)
        group, = result["cohorts"]
        self.assertEqual(group["frontier"], paths[:1])
        self.assertEqual(group["ablation"]["pairs"][0]["b_minus_a_ms"], [2, 3, 1, 2])
        _, result = self.run_archive("--ablation-phase", "prefill", *cases)
        self.assertEqual(result["cohorts"][0]["frontier"], paths)

    def test_abba_inversion_and_missing_pair_keep_candidates(self):
        a, b, c = plan(1, 1), plan(2, 2), plan(3, 3)
        paths = [self.write("a", a), self.write("b", b), self.write("c", c)]
        case = self.write("pair", ablation(a, b, decode=(4, -1)))
        args = ["--ablation-phase", "decode", "--ablation", case, *paths]
        _, result = self.run_archive(*args)
        group, = result["cohorts"]
        self.assertEqual(group["frontier"], paths)
        self.assertEqual(group["ablation"]["pairs"][0]["range_ms"], [-1, 4])
        self.assertEqual(group["ablation"]["equal_byte_pairs_with_evidence"], 1)
        self.assertEqual(group["ablation"]["equal_byte_pairs_without_evidence"], 2)
        self.write("pair", ablation(a, b, decode=(4, 1)))
        _, result = self.run_archive(*args)
        self.assertEqual(result["cohorts"][0]["frontier"], [paths[0], paths[2]])

    def test_unmatched_or_incomplete_paired_evidence(self):
        a, b = plan(1, 1), plan(2, 2)
        paths = [self.write("a", a), self.write("b", b)]
        for field in ("binary", "core", "sidecar", "cohort", "proof", "budget", "blocks", "order", "host"):
            with self.subTest(field=field):
                case = ablation(a, b)
                if field in ("binary", "core", "sidecar"):
                    case["artifacts"]["B"][field]["sha256"] = "4" * 64
                elif field == "cohort":
                    case["artifacts"]["B"]["search_cohort"]["ids_sha256"] = "4" * 64
                elif field == "proof":
                    case["repeatability_checks"][-1]["output"]["bench_checksum"] = "e" * 16
                elif field == "budget":
                    case["samples"][3]["native"]["memory_budget_bytes"] *= 2
                elif field == "blocks":
                    case["repetitions"] = 1
                    case["samples"] = case["samples"][:4]
                elif field == "host":
                    case["host"]["hardware"] = None
                else:
                    case["samples"][0], case["samples"][1] = case["samples"][1], case["samples"][0]
                _, result = self.run_archive("--ablation-phase", "decode", "--ablation", self.write(field, case), *paths)
                self.assertEqual(result["cohorts"][0]["frontier"], paths)
                self.assertEqual(len(result["rejected_receipts"]), 1)
                self.assertEqual(result["cohorts"][0]["ablation"]["equal_byte_pairs_without_evidence"], 1)

    def test_receipts_from_different_workloads_cannot_supply_one_frontier(self):
        a, b = plan(1, 1), plan(2, 2)
        paths = [self.write("a", a), self.write("b", b)]
        first = self.write("first", ablation(a, b))
        for field in ("input", "hardware"):
            with self.subTest(field=field):
                second = ablation(a, b)
                if field == "input":
                    second["input"]["sha256"] = "4" * 64
                else:
                    second["host"]["hardware"]["cpu"] = "Apple M4 Pro"
                _, result = self.run_archive("--ablation-phase", "decode", "--ablation", first,
                                             "--ablation", self.write("second", second), *paths)
                self.assertEqual(result["cohorts"][0]["frontier"], paths)
                self.assertEqual(len(result["rejected_receipts"]), 2)

    def test_cyclic_paired_evidence_keeps_the_cycle(self):
        candidates = [{"report": key, "weight_bytes": 100, "search_delta_ppl_pct": {"en": 1}} for key in "ABCD"]
        evidence = {("A", "B"), ("B", "C"), ("C", "A"), ("A", "D")}
        self.assertEqual(pareto.frontier(candidates, (), paired_latency=evidence), list("ABC"))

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
