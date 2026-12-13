import json
import tempfile
import unittest
from pathlib import Path

from tools.certify.identity import ROOT, canonical, files, memory
from tools.certify.plan import make_plan, options, parser


class Fixture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model = self.root / "model"
        self.report = self.root / "report.json"
        self.model.write_text("never execute")
        for name in ("config.json", "tokenizer.json"):
            self.model.with_suffix("." + name).write_text("{}")
        self.data = {
            "gate_binding": {
                "version": 1,
                "context_limit": 512,
                "source_readout": 17,
                "reference_top": 16,
                "prefill_rows": 64,
                "decode_rows": 16,
                "tokens_per_row": 512,
                "domain_mask": 1,
            },
            "vocabulary": {"tokens": 17, "readout_rows": 17},
            "languages": ["en"],
            "search_cohort": {"readout_mask_sha256": "1" * 64},
        }
        self.receipt()
        self.o = options(
            parser().parse_args(
                [
                    "plan",
                    "--model",
                    str(self.model),
                    "--candidate-report",
                    str(self.report),
                    "--profile",
                    "tools/certify/profiles/generic-text.json",
                ]
            )
        )

    def receipt(self):
        self.data["sha256"] = dict(
            checkpoint=["a" * 64], **{k: v["sha256"] for k, v in files(self.model).items()}
        )
        self.report.write_text(json.dumps(self.data))


class Identity(Fixture):
    def test_plan(self):
        p = make_plan(self.o)
        self.assertEqual(p["tasks"]["gsm8k"], 100)
        self.assertEqual(canonical(p), canonical(make_plan(self.o)))
        path = self.model.with_suffix(".experts")
        path.write_bytes(b"a")
        self.receipt()
        other = make_plan(self.o)
        path.write_bytes(b"b")
        with self.assertRaises(ValueError):
            make_plan(self.o)
        self.receipt()
        self.assertNotEqual(other["artifact"], make_plan(self.o)["artifact"])
        self.model.with_suffix(".tokenizer.json").unlink()
        with self.assertRaises(ValueError):
            make_plan(self.o)

    def test_memory(self):
        for bad in ("11G", "3KB", "0", "-1G", "999999999999999G"):
            with self.assertRaises(ValueError):
                memory(bad)
        self.assertEqual(memory("10240M"), 10 << 30)
