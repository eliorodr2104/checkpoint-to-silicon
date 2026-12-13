from unittest import TestCase
from unittest.mock import patch

from tools.certify.performance import block, order
from tools.measurement import counters


class Performance(TestCase):
    def test_denominators(self):
        m = {"prompt_tokens": 64, "reused_tokens": 32, "prefill_ms": 1000, "decode_ms": 1000}
        row = {
            "metrics": m,
            "tokens": [1, 2, 3],
            "token_ns": [10, 20, 30],
            "submitted_ns": 5,
            "finished_ns": 99,
        }
        summary = counters.summarize([row] * 100)
        self.assertEqual(summary["prefill_tokens_s"], 32)
        self.assertEqual(summary["decode_tokens_s"], 2)
        self.assertNotIn("p99", summary["request_ms"])
        self.assertEqual(summary["ttft_ms"]["p95"], 5 / 1e6)
        self.assertEqual(counters.summarize([dict(row, continuation=9)], True)["decode_tokens_s"], 9)
        self.assertEqual(order("gpu"), ["default", "gpu", "gpu", "default"] * 2)

    def test_counters(self):
        self.assertEqual(counters.experts({"hits": 6, "slot_hits": 1, "misses": 3}, 4)["hit_fraction"], 0.7)
        self.assertEqual(counters.backend({}, "gpu"), "unsupported")
        m = {
            "metal_requested_backend": "gpu",
            "metal_executed_backend": "gpu",
            "metal_available": True,
            "metal_commands": 1,
            "metal_dispatches": 0,
        }
        self.assertEqual(counters.backend(m), "zero dispatch")
        meter = {"status": 0, "seconds": 2, "pmgr_live": False, "joules": {"cpu": 1, "gpu": 0}, "pid": None}
        self.assertFalse(counters.energy(meter, None, 10, 9))
        r = counters.energy(dict(meter, pid={"joules": 10}), dict(meter, pid={"joules": 1}), 10, 9)
        self.assertEqual(r["process"]["decode_mj_per_token"], 1000)

    def test_fake_block(self):
        s = {"limit": 100, "sched": 100, "lowpower": 0, "cpus": 8, "swap": 0, "pressure": 1, "power": "AC"}
        plan = {"options": {"model": "fake"}, "protocol": {"energy": False}}
        with (
            patch("tools.certify.performance.Session") as fake,
            patch("tools.measurement.guard.calm", return_value=s),
            patch("tools.measurement.guard.snapshot", return_value=dict(s, swap=350)),
        ):
            server = fake.return_value.__enter__.return_value
            server.launch = 0
            server.request.return_value = {"metrics": {}, "tokens": [1], "token_ns": [10]}
            b = block(plan, "default", [[1]] * 3, [2] * 200, [64], 3)
            self.assertIn("swap growth", b["reasons"])
            self.assertEqual(server.request.call_count, 5)
            self.assertNotIn("MODEL_PROFILE", fake.call_args.args[1])

    def test_complete_retries(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from tools.certify.identity import ROOT
        from tools.certify.performance import performance

        m = {"prompt_tokens": 64, "reused_tokens": 0, "prefill_ms": 1000, "decode_ms": 1000}
        row = {"metrics": m, "tokens": [1, 2], "token_ns": [10, 20], "submitted_ns": 5, "finished_ns": 99}
        clean = {
            "mode": "default",
            "cold": {"process_cold_ttft_ms": 1},
            "warm": [row] * 50,
            "bench": [dict(row, continuation=96)],
            "reasons": [],
            "token_digest": "fixed",
            "raw_energy": {
                "pid": {"joules": 10},
                "seconds": 30,
                "status": 0,
                "pmgr_live": False,
                "joules": {},
            },
            "prefill_energy": None,
        }
        plan = {
            "options": {"model": "fake", "tier": "standard", "compare_prefill": None, "diagnostics": False},
            "protocol": {"warm_requests": 100, "energy": True, "diagnostics": False},
        }
        with (
            TemporaryDirectory(dir=ROOT) as path,
            patch("tools.certify.performance.check_info", return_value={"context_limit": 256}),
            patch("tools.certify.performance.prompts", return_value=([[1]] * 3, [2] * 200)),
            patch(
                "tools.certify.performance.block",
                side_effect=[dict(clean, reasons=["swap growth"]), clean, clean],
            ),
        ):
            result = performance(plan, Path(path))
        self.assertEqual(result["status"], "COMPLETE")
        self.assertEqual(len(result["attempts"]), 3)
        self.assertEqual(result["workloads"]["default"]["warm"]["request_ms"]["n"], 100)
