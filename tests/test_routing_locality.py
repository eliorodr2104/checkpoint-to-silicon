import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from routing_locality import Trace, evaluate


def trace(split, data, repeated=True):
    group = dict(tokens=4, layers=[{"layer": 0}])
    report = dict(model="fixture", split=split, experts=2, experts_per_token=1,
                  row_tokens=2, languages=dict(en=group, it=group))
    if repeated:
        report.update(trace_layout="application-row-token-rank", application_layers=[0, 0])
    else:
        report.update(layers=1)
    return Trace(report, bytes(data))


class Routing(unittest.TestCase):
    def test_visit_and_token_predictions_do_not_cross_rows(self):
        data = [0, 1, 1, 0] * 4
        scores = evaluate(trace("train", data), trace("valid", data))
        self.assertEqual(len(scores), 6)
        for item in scores:
            self.assertEqual(item["predictions"], 4)
            self.assertEqual(item["conditional_recall"], 1)
            self.assertEqual(item["marginal_recall"], 0.5)

    def test_distinct_splits_and_legacy_layout(self):
        data = [1, 0] * 4
        train = trace("train", data, False)
        with self.assertRaises(ValueError):
            evaluate(train, train)
        with self.assertRaises(ValueError):
            trace("valid", data[:-1], False)
        self.assertEqual(evaluate(train, trace("valid", data, False))[0]["predictions"], 2)


if __name__ == "__main__":
    unittest.main()
