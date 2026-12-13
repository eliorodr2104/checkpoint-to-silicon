import unittest

from tools.certify.identity import identity
from tools.certify.plan import options, parser, setup
from tools.certify.reference import compare
from tools.certify.statistics import (
    SUBJECTS,
    binary,
    bootstrap,
    protocol,
    sample,
    summarize,
)


class Scores(unittest.TestCase):
    def test_select(self):
        docs = [{"id": str(i) + s, "subject": s} for s in SUBJECTS for i in range(12)]
        small = sample("gsm8k", docs, "dataset", 42, 12)
        self.assertEqual(small, sample("gsm8k", docs[::-1], "dataset", 42, 100)[:12])
        selected = sample("mmlu_pro", docs, "dataset", 42, 140)
        for s in SUBJECTS:
            self.assertEqual(sum(r["subject"] == s for r in selected), 10)
        with self.assertRaises(ValueError):
            sample("mmlu_pro", docs[12:], "dataset", 42, 140)

    def test_intervals(self):
        self.assertAlmostEqual(binary([0, 1] * 50)["ci95"][0], 0.40383, places=4)
        self.assertEqual(bootstrap({"one": [(0, 1), (1, 1)]}, {"one": 1}, 1729)["ci95"], [0, 1])
        self.assertEqual(bootstrap({"a": [(1, 1)], "b": [(0, 1)]}, {"a": 3, "b": 1}, 1729)["score"], 0.75)

    def test_compare(self):
        items = [{"id": str(i), "correct": i > 0, "prompt_sha256": str(i)} for i in range(4)]
        rows = [{"id": str(i), "prompt_sha256": str(i), "metrics": {"exact": 1}} for i in range(2)]
        expected = {"benchmark": "gsm8k", "protocol_sha256": "p", "prompts_sha256": "all", "metric": "exact"}
        ref = dict(
            **expected,
            schema="c2si-reference-v1",
            origin="MEASURED",
            items=4,
            item_set_sha256=identity(["0", "1", "2", "3"]),
        )
        coverage = {"population": 4, "item_set_sha256": identity(["0", "1"]), "seed": 42}

        def run(r, source):
            return compare(r, source, rows, expected, coverage, "digest")

        parsed = run(ref, items)
        self.assertEqual(parsed["delta"], 0.5)
        self.assertEqual(parsed["original_candidate"]["01"], 1)
        self.assertEqual(run(dict(ref, origin="REPORTED"), None)["kind"], "NOT_COMPARABLE")
        self.assertFalse(run(dict(ref, protocol_sha256="other"), items)["comparable"])
        items[0]["prompt_sha256"] = "edited"
        self.assertFalse(run(ref, items)["comparable"])

    def test_settings(self):
        o = options(parser().parse_args(["doctor", "--gpqa", "--humaneval-plus"]))
        p = setup(o)
        self.assertIn("gsm8k", p["tasks"])
        self.assertEqual(set(p["unavailable"]), {"gpqa_diamond", "humaneval_plus"})
        row = {"settings": {}, "demonstrations": [1, 2]}
        h = protocol(p, "gsm8k", [row])
        self.assertNotEqual(h, protocol(p, "gsm8k", [dict(row, demonstrations=[2, 1])]))
        p["profile"]["prompt"]["reasoning_effort"] = "high"
        self.assertNotEqual(h, protocol(p, "gsm8k", [row]))

    def test_instruction_and_stratified_metrics(self):
        plan = setup(options(parser().parse_args(["doctor"])))

        def result(task, rows, population, strata):
            plan["samples"] = {
                task: {
                    "seed": 42,
                    "items": rows,
                    "population": population,
                    "strata": strata,
                    "item_set_sha256": identity(sorted(r["id"] for r in rows)),
                }
            }
            return summarize(plan, task, rows)

        def row(i, metrics):
            return {
                "id": str(i),
                "settings": {},
                "prompt_sha256": str(i),
                "unparsed": [],
                "subject": str(i),
                "metrics": metrics,
            }

        prompts = [
            row(
                i,
                {
                    "prompt_level_strict_acc,none": i,
                    "prompt_level_loose_acc,none": 1,
                    "inst_level_strict_acc,none": [1, i],
                    "inst_level_loose_acc,none": [1, 1],
                },
            )
            for i in [0, 1]
        ]
        inst = result("ifeval", prompts, 541, {})
        self.assertEqual(inst["metrics"]["inst_level_strict_acc,none"]["score"], 0.75)
        subjects = [row(s, {"exact_match,none": int(s == "math")}) for s in sorted(SUBJECTS)]
        stratified = result("mmlu_pro", subjects, 27, {s: 14 if s == "math" else 1 for s in SUBJECTS})
        self.assertEqual(stratified["metrics"]["population_weighted"]["score"], 14 / 27)
        self.assertEqual(stratified["metrics"]["exact_match,none"]["score"], 1 / 14)
