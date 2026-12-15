import os
import subprocess
from types import SimpleNamespace
from unittest.mock import patch

from test_certify_identity import Fixture

from tools.certify import datasets, plan
from tools.certify.identity import ROOT, parse, read
from tools.measurement import guard


class Cli(Fixture):
    def command(self, *args, status=0):
        p = subprocess.run(
            [ROOT / "tools/certify.sh", *args],
            capture_output=True,
            env=dict(os.environ, C2SI_CERT_KEY_DIR=str(self.root / "keys")),
            check=False,
        )
        self.assertEqual(p.returncode, status, p.stderr)
        return p

    def test_partial_run(self):
        out = self.root / "out"
        args = [
            "--model",
            self.model,
            "--candidate-report",
            self.report,
            "--profile",
            self.o["profile"],
            "--gpqa",
            "--humaneval-plus",
            "--only",
            "gpqa_diamond,humaneval_plus",
        ]
        self.command("keygen")
        planned = parse(self.command("plan", *args).stdout)
        p = self.command("run", *args, "--allow-dirty", "--out", out, status=3)
        self.assertIn(b"isolated EvalPlus", p.stderr)
        self.assertIn(b"authorization", p.stderr)
        self.assertEqual(read(out / "state.json")["plan_sha256"], planned["plan_sha256"])
        self.command("resume", "--run", out, status=3)
        self.command(
            "verify",
            "--certificate",
            out / "public",
            "--trusted-signers",
            self.root / "keys/allowed_signers",
            "--model",
            self.model,
            "--private",
            out / "private",
        )
        p = self.command("report", "--certificate", out / "public")
        self.assertEqual(p.stdout, (out / "public/report.md").read_bytes())
        self.model.write_text("broken")
        self.command("resume", "--run", out, status=4)

    def test_prepare(self):
        cache = self.root / "cache"
        o = dict(self.o, only="gsm8k", tier="quick", cache=str(cache))

        def fake(name, root, preparing):
            self.assertTrue(preparing)
            (root / "asset").write_bytes(b"local")
            return {name: SimpleNamespace(eval_docs=[{"id": i} for i in range(12)])}

        with (
            patch.object(datasets, "load", fake),
            patch.object(plan, "dependencies", return_value={}),
            patch.dict(os.environ),
            patch.dict(datasets.TOTALS, gsm8k=12),
        ):
            datasets.prepare(o)
            p = plan.make_plan(o)
            self.assertEqual(len(p["samples"]["gsm8k"]["items"]), 12)
            (cache / "asset").write_bytes(b"other")
            with self.assertRaisesRegex(ValueError, "inventory"):
                plan.make_plan(o)

    def test_accounting(self):
        with patch.object(guard, "output", return_value=""), self.assertRaises(guard.Safety):
            guard.usage(1, 2)
        with (
            patch.object(guard, "output", return_value="1 9 10\n2 8 20\n3 9 30\n4 3 40"),
            patch.object(guard, "footprint", return_value=150),
        ):
            self.assertEqual(guard.usage(9, 2), (60 * 1024, 450))
        self.assertLess(int(guard.allowance(guard.LIMIT, 100)[:-1]) * 1024, guard.LIMIT)
