import json
import os
import subprocess
from unittest.mock import patch

from test_certify_identity import Fixture

from tools.certify.identity import record
from tools.certify.native import numerical
from tools.certify.plan import ROOT, make_plan


class Gate(Fixture):
    def setUp(self):
        super().setUp()
        self.o.update(references=str(self.root), c2si=str(self.model))
        gate = self.root / "gate"
        gate.mkdir()
        h = dict(
            self.data["gate_binding"],
            format="c2si-gate-teacher-v1",
            vocabulary=17,
            gate_ids_sha256="1" * 64,
            checkpoint_sha256=["a" * 64],
            config_sha256=self.data["sha256"]["config.json"],
            index_sha256="",
            tokenizer_json_sha256=self.data["sha256"]["tokenizer.json"],
            tokenizer_fingerprint_sha256="",
        )
        b = json.dumps(h).encode()
        self.path = gate / "teacher-v1.bin"
        self.path.write_bytes(len(b).to_bytes(4, "little") + b)
        self.sha = record(self.path)["sha256"]
        self.path.with_suffix(".json").write_text(json.dumps({"teacher_sha256": self.sha}))

    def test_pins(self):
        p = make_plan(self.o)
        self.assertEqual(p["teacher"]["sha256"], self.sha)
        self.data["vocabulary"]["tokens"] += 1
        self.receipt()
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            make_plan(self.o)
        self.path.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "digest"):
            make_plan(self.o)
        self.assertNotIn("teacher", make_plan(dict(self.o, tier="quick")))

    def test_failure_is_evidence(self):
        plan = make_plan(self.o)

        def side(n):
            return {
                "rows": n,
                "en": {
                    "tokens": 511 * n,
                    "nll": 2,
                    "nll_reference": 1,
                    "top1_agreement_pct": 80,
                    "standard_error_nat": 0.1,
                    "kl_nat": 0.1,
                    "delta_perplexity_pct": 171,
                },
            }

        raw = {
            "gate_teacher": {"teacher_source": "pinned_export"},
            "gate_input_ids_sha256": "1" * 64,
            "gate_provenance": {
                "teacher_sha256": self.sha,
                "candidate_report_sha256": plan["report"]["sha256"],
            },
            "gate": {"prefill": side(64), "decode": side(16)},
        }
        mock = subprocess.CompletedProcess([], 2, json.dumps(raw).encode(), b"OVER")
        with patch("subprocess.run", return_value=mock), patch.dict(os.environ, MODEL_MEMORY="8192K"):
            result = numerical(plan, self.root)
        self.assertEqual(result["native_verdict"], "FAIL")
        self.assertEqual((self.root / "gate.stderr").read_bytes(), b"OVER")
        from tools.certify.evidence import atomic
        from tools.certify.verify import keygen, publish, verify

        out, keys = self.root / "out", self.root / "keys"
        atomic(out / "private/numerical/result.json", result)
        keygen(keys)
        state = {
            "started": "fixture",
            "complete": {"numerical": True},
            "attempts": [],
            "tasks": {k: "COMPLETE" if k == "numerical" else "FAILED" for k in plan["tasks"]},
        }
        self.assertEqual(publish(out, plan, state, keys / "release"), 2)
        verify(out / "public", keys / "allowed_signers")

    def test_native_fixture_when_built(self):
        import check_gate_detached as tiny

        binary = ROOT / "build/modelc"
        if not binary.is_file():
            self.skipTest("build/modelc unavailable")
        tmp = self.root / "tiny"
        tmp.mkdir()
        tiny.run_test(binary, tmp, ROOT / "build/cache")
        (tmp / "teacher.bin").rename(self.path)
        self.path.with_suffix(".json").write_text(json.dumps({"teacher_sha256": tiny.sha(self.path)}))
        self.o.update(
            model=str(tmp / "candidate"), candidate_report=str(tmp / "report.json"), c2si=str(binary)
        )
        plan = make_plan(self.o)
        with patch.dict(
            os.environ, MODEL_MEMORY="8388608K", MODELC_TMPDIR=str(tmp), TEST_GATE_CALLS=str(tmp / "calls")
        ):
            result = numerical(plan, tmp)
        self.assertEqual(result["native_verdict"], "PASS")
        self.assertEqual(result["gate"]["prefill"]["it"]["kl_nat"], 0)
