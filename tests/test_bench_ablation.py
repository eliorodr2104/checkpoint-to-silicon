#!/usr/bin/env python3
"""Exercise ABBA with a native-protocol mock and no model checkpoint."""

import argparse
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import bench_ablation as ablation
from pareto import archive, paired_receipt
from test_pareto import report as compile_report


NATIVE = r'''
import json
import os
import sys

env = os.environ
mode = sys.argv[1]
plan_pair = env.get("MOCK_PLAN_PAIR")
plan_b = plan_pair and os.path.basename(sys.argv[0]) == "candidate"
expert_bytes = 2 if plan_b and env.get("MOCK_MORE_EXPERTS") else 1
if mode == "info":
    print(json.dumps(dict(weights_bytes=3, expert_file_bytes=expert_bytes, vocab_size=60, readout_rows=60,
                          layers=2, context_limit=20, kv_formats=0x3f, expert_schedule_available=not env.get("MOCK_LEGACY"))))
    sys.exit(0)
assert env.get("QWEN_MEMORY") is None and env.get("MODEL_MTP_DIR") is None
assert env["MODEL_DRAFT"] == "0" and env["MODEL_REUSE"] == "0"
assert env["MODEL_EXPERT_FILE"] == (sys.argv[0] + ".experts" if plan_pair else env["MOCK_EXPERTS"])
if plan_pair:
    assert env["MODEL_SME_DECODE"] == "0"
assert env["MODEL_MEMORY"] in ("64M", "96M") and env["MODEL_THREADS"] == "2" and env["MODEL_KV"] == "0"
assert env["MODEL_PREFILL"] == "neon" and env["MODEL_DECODE"] == "cpu"
ids = [int(x) for x in sys.stdin.read().split()]
proof = env.get("MODEL_BENCH_VERIFY_CHECK") == "1"
variant = 1 + bool(plan_b) if plan_pair else int(env["MODEL_UNIT_BYTES"])
with open(env["MOCK_LOG"], "a") as logfile:
    logfile.write(json.dumps(dict(mode=mode, ids=ids, proof=proof, variant=variant)) + "\n")
if mode == "generate":
    assert ids == [4, 10, 11, 12, 13]
    for token in [31 if variant == 2 and env.get("MOCK_DIVERGE") else 30, 0]:
        print("TOKEN", token, flush=True)
    steps = 1  # Includes the pass that emitted EOS. The first token came from prefill.
else:
    assert mode == "bench" and sys.argv[2] == "4"
    assert ids == [6, 10, 11, 12, 13, 14, 15] or (env.get("MOCK_SUITE") and ids == [6, 21, 22, 23, 24, 25, 26])
    steps = 2 if not env.get("MOCK_BAD_STEPS") else 0
metrics = dict(prompt_tokens=4, reused_tokens=0, memory_budget_bytes=int(env["MODEL_MEMORY"][:-1]) * (1 << 20), weights_bytes=3,
               decode_steps=steps, accepted_drafts=0, prefill_ms=12 - variant,
               decode_ms=20 - 2 * variant, peak_rss_bytes=200, memory_bytes=180, footprint_bytes=190,
               kv_capacity_bytes=50, decode_experts=dict(read_bytes=3 * steps))
if env.get("MODEL_SME_CAPPED") == "1" and not env.get("MOCK_NO_CAPPED"):
    metrics["sme_capped_batches"] = 2
if "MODEL_EXPERT_SCHEDULER" in env:
    enabled = env["MODEL_EXPERT_SCHEDULER"] == "1"
    metrics["decode_experts"]["wait_ms"] = 4 if enabled else 12
    if enabled:
        busy = bool(env.get("MOCK_URGENT"))
        metrics["expert_scheduler"] = dict(visits=8, considered=int(not (busy or env.get("MOCK_NO_CANDIDATES"))),
                                          denied_busy=int(busy))
if proof:
    metrics["bench_checksum"] = "093fe8298467543a" if variant == 1 and env.get("MOCK_DIVERGE") else "28bee3673e77fffa"
print("METRICS " + json.dumps(metrics))
if env.get("MODEL_ATTN_HIERARCHY") == "1":
    print("ATTENTION_HIERARCHY " + json.dumps(dict(queries=2, superpage_bounds_scored=int(not env.get("MOCK_FLAT")),
          page_bounds_scored=4, page_bounds_pruned=0, flat_fallbacks=0)), file=sys.stderr)
if env.get("MODEL_ATTN_PREFETCH") == "1" and not env.get("MOCK_NO_PREFETCH"):
    print('ATTENTION_PREFETCH {"steps":1,"kv_head_pages":2,"read_hints":64}', file=sys.stderr)
'''


class BenchAblation(unittest.TestCase):
    def setUp(self):
        testdir = Path(__file__).resolve().parent
        self.tmp = tempfile.TemporaryDirectory(prefix="ablation-test-", dir=testdir)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.mock = self.root / "native"
        self.mock.write_text(f"#!{sys.executable}\n" + NATIVE)
        self.mock.chmod(0o700)
        self.ids = self.root / "ids"
        self.ids.write_text("6 10 11 12 13 14 15\n")
        self.experts = self.root / "weights.experts"
        self.experts.write_bytes(b"e")
        self.log = self.root / "calls.jsonl"
        env = patch.dict(os.environ, {"MOCK_LOG": str(self.log), "MOCK_EXPERTS": str(self.experts),
                                     "MODEL_MTP_DIR": "inherited", "QWEN_MEMORY": "inherited"}, clear=False)
        env.start()
        self.addCleanup(env.stop)
        core = patch.object(ablation, "embedded_payload", return_value={"bytes": 3, "sha256": "same"})
        self.core = core.start()
        self.addCleanup(core.stop)

    def args(self, **kw):
        data = dict(baseline=self.mock, candidate=None, experts=self.experts, input=self.ids, mode="teacher-forced",
                    prompt=4, tokens=None, memory="64M", candidate_memory=None, threads=2, kv=0, control=[("MODEL_UNIT_BYTES", "1")],
                    change=("MODEL_UNIT_BYTES", "2"), warmup=1, reps=2, max_load=None, timeout=5, energy_meter=None)
        return argparse.Namespace(**dict(data, **kw))

    def calls(self):
        return [json.loads(row) for row in self.log.read_text().splitlines()]

    def test_teacher_forced_reports_only_timed_abba_blocks(self):
        report = ablation.run_ablation(self.args())
        self.assertEqual([x["role"] for x in report["samples"]], list("ABBAABBA"))
        self.assertEqual([x["proof"] for x in self.calls()], [True] * 2 + [False] * 10 + [True] * 2)
        self.assertEqual([x["variant"] for x in self.calls() if not x["proof"]], [1, 2] + [1, 2, 2, 1] * 2)
        self.assertEqual(report["input"]["sha256"], hashlib.sha256(self.ids.read_bytes()).hexdigest())
        self.assertEqual(report["summary"]["A"]["decode_tokens_per_s"]["n"], 4)
        self.assertAlmostEqual(report["summary"]["B"]["decode_tokens_per_s"]["median"], 125.0)
        self.assertEqual(report["summary"]["B"]["decode_expert_read_bytes"]["median"], 6)
        self.assertEqual(report["paired_delta_b_minus_a"]["decode_ms"]["blocks"], [-2, -2])
        self.assertIsNone(report["samples"][0]["ttft_ms"])
        self.assertIsNone(report["samples"][0]["energy"])
        self.assertIsNone(report["samples"][0]["output"]["bench_checksum"])
        self.assertTrue(report["parity_checks"][0]["output"]["bench_checksum"])

    def test_old_binary_cannot_silently_ignore_driver_switch(self):
        with self.assertRaisesRegex(ValueError, "no interpreted block program"):
            ablation.run_ablation(self.args(control=[("MODEL_BLOCK_PROGRAM", "0")], change=("MODEL_BLOCK_PROGRAM", "1")))
        self.assertFalse(self.log.exists())

    def test_old_binary_cannot_silently_ignore_workspace_switch(self):
        with self.assertRaisesRegex(ValueError, "no switchable block workspace plan"):
            ablation.run_ablation(self.args(control=[("MODEL_REUSE_WORKSPACE", "0")], change=("MODEL_REUSE_WORKSPACE", "1")))
        self.assertFalse(self.log.exists())

    def test_equal_weight_host_identity_probe(self):
        hardware = {"model": "Mac16,1", "cpu": "Apple M4"}
        with patch.object(ablation.platform, "system", return_value="Darwin"), \
             patch.object(ablation.subprocess, "check_output", return_value="Mac16,1\nApple M4\n") as sysctl:
            self.assertEqual(ablation.plan_hardware(), hardware)
            self.assertEqual(sysctl.call_args.args[0], ("/usr/sbin/sysctl", "-n", "hw.model", "machdep.cpu.brand_string"))
            sysctl.side_effect = subprocess.TimeoutExpired("sysctl", 1)
            self.assertIsNone(ablation.plan_hardware())
        with patch.object(ablation.platform, "system", return_value="Linux"), patch.object(ablation.subprocess, "check_output") as sysctl:
            self.assertIsNone(ablation.plan_hardware())
            sysctl.assert_not_called()

    def test_prefetch_ablation_requires_and_retains_native_counts(self):
        controls = [("MODEL_UNIT_BYTES", "1"), ("MODEL_ATTN_TOP_PAGES", "1"), ("MODEL_ATTN_PREFETCH", "0")]
        args = self.args(control=controls, change=("MODEL_ATTN_PREFETCH", "1"), warmup=0, reps=1)
        report = ablation.run_ablation(args)
        self.assertNotIn("attention_prefetch", report["samples"][0])
        self.assertEqual(report["samples"][1]["attention_prefetch"], {"steps": 1, "kv_head_pages": 2, "read_hints": 64})
        with patch.dict(os.environ, {"MOCK_NO_PREFETCH": "1"}):
            with self.assertRaisesRegex(ValueError, "expected exactly one ATTENTION_PREFETCH line"):
                ablation.run_ablation(args)

    def test_expert_scheduler_pairs_exposed_wait_even_when_all_candidates_are_rejected(self):
        controls = [("MODEL_UNIT_BYTES", "1"), ("MODEL_EXPERT_SCHEDULER", "0")]
        args = self.args(control=controls, change=("MODEL_EXPERT_SCHEDULER", "1"), warmup=0, reps=1)
        report = ablation.run_ablation(args)
        waits = [s["expert_wait_ms_per_decode_step"] for s in report["samples"]]
        self.assertEqual(waits, [6, 2, 2, 6])
        self.assertEqual(report["paired_delta_b_minus_a"]["expert_wait_ms_per_decode_step"]["blocks"], [-4])
        with patch.dict(os.environ, {"MOCK_URGENT": "1"}):
            protected = ablation.run_ablation(args)
            self.assertEqual(protected["samples"][1]["native"]["expert_scheduler"]["denied_busy"], 1)
        with patch.dict(os.environ, {"MOCK_NO_CANDIDATES": "1"}), self.assertRaisesRegex(ValueError, "made no prefetch decisions"):
            ablation.run_ablation(args)
        with patch.dict(os.environ, {"MOCK_LEGACY": "1"}), self.assertRaisesRegex(ValueError, "no compiled expert visit schedule"):
            ablation.run_ablation(args)

    def test_cap_is_the_only_change_and_native_honors_each_cap(self):
        report = ablation.run_ablation(self.args(change=None, candidate_memory="96M", reps=1, warmup=0))
        budgets = [s["native"]["memory_budget_bytes"] >> 20 for s in report["samples"]]
        self.assertEqual(budgets, [64, 96, 96, 64])
        self.assertIsNone(report["memory_budget_bytes"])
        self.assertEqual(report["memory_budget_bytes_by_role"]["B"], 96 << 20)
        for args in (self.args(candidate_memory="96M"), self.args(candidate_memory="64M", change=None)):
            with self.assertRaisesRegex(ValueError, "vary only the memory"):
                ablation.run_ablation(args)

    def test_suite_reuses_identity_and_keeps_each_prompt_and_cap_separate(self):
        other = self.root / "other.ids"
        other.write_text("6 21 22 23 24 25 26\n")
        args = self.args(case=[("4", str(other))], also_at=["96M"], warmup=0, reps=1)
        with patch.dict(os.environ, {"MOCK_SUITE": "1"}), patch.object(ablation, "file_identity", wraps=ablation.file_identity) as digest:
            report = ablation.run_suite(args)
        self.assertEqual(self.core.call_count, 1)
        self.assertEqual(digest.call_count, 2)  # executable and sidecar, once each
        self.assertEqual([x["memory_budget_bytes"] >> 20 for x in report["cases"]], [64, 64, 96, 96])
        self.assertEqual(len({x["input"]["sha256"] for x in report["cases"]}), 2)
        self.assertEqual(len(self.calls()), 32)
        self.assertTrue(all([x["role"] for x in c["samples"]] == list("ABBA") for c in report["cases"]))
        other.write_bytes(self.ids.read_bytes())
        with self.assertRaisesRegex(ValueError, "repeat of an existing prompt"):
            ablation.run_suite(args)

    def test_cached_identity_rejects_artifact_changes(self):
        receipts = {}
        self.assertEqual(ablation.identify(self.experts, lambda: "recorded", receipts), "recorded")
        self.experts.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed during"):
            ablation.identify(self.experts, lambda: "unexpected", receipts)

    def test_greedy_parity_and_first_token_latency(self):
        self.ids.write_text("4 10 11 12 13\n")
        report = ablation.run_ablation(self.args(mode="greedy", tokens=3, reps=1))
        first = report["samples"][0]
        self.assertEqual(report["mode"], "greedy")
        self.assertEqual(report["input"]["continuation_tokens"], 0)
        self.assertEqual(first["output"]["generated_tokens"], 2)
        self.assertIsNotNone(first["output"]["token_sha256"])
        self.assertLessEqual(first["ttft_ms"], first["request_wall_ms"])
        with patch.dict(os.environ, {"MOCK_DIVERGE": "1"}):
            with self.assertRaisesRegex(ValueError, "failed native output parity"):
                ablation.run_ablation(self.args(mode="greedy", tokens=3))

    def test_hierarchy_requires_a_bound_evaluation_and_can_prune_zero_pages(self):
        args = self.args(control=[("MODEL_UNIT_BYTES", "1"), ("MODEL_ATTN_HIERARCHY", "0")],
                         change=("MODEL_ATTN_HIERARCHY", "1"), warmup=0, reps=1)
        report = ablation.run_ablation(args)
        self.assertEqual(report["samples"][1]["attention_hierarchy"]["page_bounds_pruned"], 0)
        with patch.dict(os.environ, {"MOCK_FLAT": "1"}):
            with self.assertRaisesRegex(ValueError, "did not evaluate a superpage"):
                ablation.run_ablation(args)

    def test_softcapped_sme_requires_an_executed_expert_batch(self):
        args = self.args(control=[("MODEL_UNIT_BYTES", "1"), ("MODEL_SME_CAPPED", "0")],
                         change=("MODEL_SME_CAPPED", "1"), warmup=0, reps=1)
        report = ablation.run_ablation(args)
        self.assertEqual(report["samples"][1]["native"]["sme_capped_batches"], 2)
        with patch.dict(os.environ, {"MOCK_NO_CAPPED": "1"}):
            with self.assertRaisesRegex(ValueError, "no expert batches"):
                ablation.run_ablation(args)

    def test_reject_different_payloads_even_if_equal_size(self):
        other = self.root / "other-native"
        other.write_bytes(self.mock.read_bytes() + b"\n")
        other.chmod(0o700)
        self.core.side_effect = [{"bytes": 3, "sha256": h} for h in ("A", "B")]
        with self.assertRaisesRegex(ValueError, "identical embedded weight payload"):
            ablation.run_ablation(self.args(candidate=other, change=None))
        self.assertFalse(self.log.exists())

    def test_equal_weight_plans_verify_own_payload_and_report_logit_difference(self):
        candidate = self.root / "candidate"
        candidate.write_bytes(self.mock.read_bytes() + b"\n")
        candidate.chmod(0o700)
        paths = []
        self.core.side_effect = lambda binary: {"bytes": 3, "sha256": ("a" if binary == self.mock else "b") * 64}
        for binary, operand, expert in ((self.mock, "a", b"A"), (candidate, "b", b"B")):
            side = self.root / (binary.name + ".experts")
            side.write_bytes(expert)
            data = compile_report(4, {"en": 2, "code": 3})
            data["verification"] = {"mode": "search", "native_c_agrees": True}
            data["sha256"].update(binary=ablation.file_identity(binary)["sha256"], payload=operand * 64,
                                  experts=ablation.file_identity(side)["sha256"])
            path = binary.with_suffix(".json")
            path.write_text(json.dumps(data))
            paths.append(path)
        args = self.args(candidate=candidate, plan_reports=paths, change=None, experts=None, reps=2, warmup=0)
        hardware = {"model": "Mac16,1", "cpu": "Apple M4"}
        with patch.dict(os.environ, {"MOCK_PLAN_PAIR": "1", "MOCK_DIVERGE": "1"}), \
             patch.object(ablation, "plan_hardware", return_value=hardware) as probe:
            report = ablation.run_ablation(args)
            self.assertEqual(report["comparison"], "equal-weight-plans")
            self.assertEqual(report["host"]["hardware"], hardware)
            probe.assert_called_once()
            self.assertTrue(report["independent_full_gate_required"])
            self.assertFalse(report["cross_plan_logit_checksum_equal"])
            self.assertEqual(report["weight_payload_bytes"], 4)
            self.assertEqual([x["role"] for x in report["samples"]], list("ABBAABBA"))
            self.assertEqual([x["role"] for x in report["repeatability_checks"]], list("ABBA"))
            self.assertNotEqual(report["artifacts"]["A"]["sidecar"], report["artifacts"]["B"]["sidecar"])
            receipt = self.root / "receipt.json"
            receipt.write_text(json.dumps(report))
            ranked = archive(paths, "mock", {}, None, None, (), {}, ablations=[receipt], ablation_phase="decode")
            self.assertEqual(ranked["rejected_receipts"], [])
            self.assertEqual(ranked["cohorts"][0]["frontier"], [str(paths[1])])
            side.write_bytes(b"X")
            with self.assertRaisesRegex(ValueError, "does not match the expert sidecar"):
                ablation.run_ablation(args)
            side.write_bytes(b"BB")
            data["weights_bytes"] = 5
            data["sha256"]["experts"] = ablation.file_identity(side)["sha256"]
            paths[1].write_text(json.dumps(data))
            with patch.dict(os.environ, {"MOCK_MORE_EXPERTS": "1"}), self.assertRaisesRegex(ValueError, "equal actual weight"):
                ablation.run_ablation(args)
            side.write_bytes(b"B")
            data["weights_bytes"] = 4
            data["sha256"]["experts"] = ablation.file_identity(side)["sha256"]
            data["search_cohort"]["readout_mask_sha256"] = "c" * 64
            paths[1].write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "different checkpoint, target or search cohorts"):
                ablation.run_ablation(args)
        self.assertEqual(len(self.calls()), 12)

    def test_attested_runtime_pair_is_checked_but_cannot_rank_compile_reports(self):
        candidate = self.root / "candidate"
        candidate.write_bytes(self.mock.read_bytes() + b"\n")
        candidate.chmod(0o700)
        self.core.side_effect = lambda binary: {"bytes": 3, "sha256": ("a" if binary == self.mock else "b") * 64}
        evidence = {"paired_search_sha256": "1" * 64, "independent_gate_report_sha256": {"A": "2" * 64, "B": "3" * 64}}
        attestation = {"evidence": evidence, "artifacts": {}}
        for role, binary in zip("AB", (self.mock, candidate), strict=True):
            side = binary.with_suffix(".experts")
            side.write_bytes(role.encode())
            attestation["artifacts"][role] = dict(binary=ablation.file_identity(binary), core=ablation.embedded_payload(binary),
                                                   experts=ablation.file_identity(side))
        args = self.args(candidate=candidate, change=None, experts=None, reps=2, warmup=0)
        with patch.dict(os.environ, {"MOCK_PLAN_PAIR": "1", "MOCK_DIVERGE": "1"}), \
             patch.object(ablation, "plan_hardware", return_value={"model": "Mac16,1", "cpu": "Apple M4"}):
            report = ablation.run_ablation(args, plan_attestation=attestation)
            self.assertEqual(report["comparison"], "attested-equal-weight-plans")
            self.assertEqual(report["plan_evidence"], evidence)
            self.assertFalse(report["cross_plan_logit_checksum_equal"])
            self.assertEqual([x["role"] for x in report["samples"]], list("ABBAABBA"))
            receipt = self.root / "receipt.json"
            receipt.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "expected one qualified --plan-reports"):
                paired_receipt(receipt, {}, "decode")
            calls = len(self.calls())
            with patch.dict(evidence, {"paired_search_sha256": "missing"}), self.assertRaisesRegex(ValueError, "digests"):
                ablation.run_ablation(args, plan_attestation=attestation)
            with patch.dict(evidence, {"independent_gate_report_sha256": {"A": "2" * 64}}), self.assertRaisesRegex(ValueError, "digests"):
                ablation.run_ablation(args, plan_attestation=attestation)
            art = attestation["artifacts"]["B"]
            binary = art["binary"]
            art["binary"] = dict(binary, sha256="4" * 64)
            with self.assertRaisesRegex(ValueError, "differs from the plan attestation"):
                ablation.run_ablation(args, plan_attestation=attestation)
            art["binary"] = binary
            side.write_bytes(b"X")
            with self.assertRaisesRegex(ValueError, "differs from the plan attestation"):
                ablation.run_ablation(args, plan_attestation=attestation)
            side.write_bytes(b"BB")
            art["experts"] = ablation.file_identity(side)
            with patch.dict(os.environ, {"MOCK_MORE_EXPERTS": "1"}), self.assertRaisesRegex(ValueError, "equal actual weight"):
                ablation.run_ablation(args, plan_attestation=attestation)
            self.assertEqual(len(self.calls()), calls)

    def test_reject_bad_checksum_workload_or_control(self):
        with patch.dict(os.environ, {"MOCK_DIVERGE": "1"}):
            with self.assertRaisesRegex(ValueError, "failed native output parity"):
                ablation.run_ablation(self.args())
        with patch.dict(os.environ, {"MOCK_BAD_STEPS": "1"}):
            with self.assertRaisesRegex(ValueError, "did not consume the supplied continuation"):
                ablation.run_ablation(self.args())
        with self.assertRaisesRegex(ValueError, "one explicit common control"):
            ablation.run_ablation(self.args(change=("MODEL_MEMORY", "8G")))
        with self.assertRaisesRegex(ValueError, "greedy input must contain only the prompt"):
            ablation.run_ablation(self.args(mode="greedy", tokens=3))

    def test_cli_writes_new_json_report(self):
        report = self.root / "result.json"
        command = ["--baseline", str(self.mock), "--experts", str(self.experts), "--input", str(self.ids),
                   "--mode", "teacher-forced", "--prompt", "4", "--memory", "64M", "--threads", "2",
                   "--control", "MODEL_UNIT_BYTES=1", "--change", "MODEL_UNIT_BYTES=2",
                   "--warmup", "0", "--reps", "1", "--out", str(report)]
        ablation.main(command)
        self.assertEqual(len(json.loads(report.read_text())["samples"]), 4)
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                ablation.main(command)

    def test_energy_receipt_is_separate_and_timeout_ends_child(self):
        helper = self.root / "meter"
        helper.write_text(f"#!{sys.executable}\n" + '''
import subprocess
import sys
assert sys.argv[1:3] == ["--json", "--"]
subprocess.run(sys.argv[3:], check=True)
print('ENERGY {"process":{"joules":1.25},"pmgr_live":false}')
''')
        helper.chmod(0o700)
        report = ablation.run_ablation(self.args(energy_meter=helper, warmup=0, reps=1))
        self.assertIsNone(report["parity_checks"][0]["energy"])
        self.assertEqual(report["samples"][0]["energy"]["process"]["joules"], 1.25)
        with self.assertRaises(subprocess.TimeoutExpired):
            ablation.launch([sys.executable, "-c", "import time; time.sleep(10)"], b"", os.environ, 0.1)


class EmbeddedPayload(unittest.TestCase):
    def test_macho_core_digest_and_truncation(self):
        weights = b"packed weights"
        head = struct.pack("<IiiIIIII", 0xfeedfacf, 0x0100000c, 0, 2, 1, 72 + 80, 0, 0)
        start = len(head) + 72 + 80
        cmd = struct.pack("<II16sQQQQiiII", 0x19, 72 + 80, b"__MODEL", 0, len(weights), start, len(weights), 1, 1, 1, 0)
        section = struct.pack("<16s16sQQIIIIIIII", b"__weights", b"__MODEL", 0, len(weights), start,
                              0, 0, 0, 0, 0, 0, 0)
        with tempfile.TemporaryDirectory(prefix="ablation-macho-", dir=Path(__file__).resolve().parent) as work:
            path = Path(work) / "fixture"
            path.write_bytes(head + cmd + section + weights)
            self.assertEqual(ablation.embedded_payload(path), {"bytes": len(weights), "sha256": hashlib.sha256(weights).hexdigest()})
            path.write_bytes(head + cmd + section + weights[:-1])
            with self.assertRaisesRegex(ValueError, "invalid or repeated __MODEL,__weights"):
                ablation.embedded_payload(path)


if __name__ == "__main__":
    unittest.main()
