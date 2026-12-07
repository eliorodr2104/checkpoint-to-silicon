#!/usr/bin/env python3
"""Synthetic FP16/GQA selection tests. --dump-fixture emits a replay input."""
import json
import math
from pathlib import Path
import random
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from context_select import KV, evaluate, replay


def fixture():
    width, page = 16, 16
    header = {"schema": 1, "capacity": 5 * page, "query_heads": 4, "kv_heads": 2, "width": width, "page_tokens": page}
    states = []
    for p in range(5 * page):
        scale0 = 27. if p < page else -1.
        scale1 = 24. if page <= p < 2 * page else -2.
        if p > 74:
            scale0 = scale1 = 600.  # a completed part of the current native tile is in the causal future
        states.append({"op": "write", "position": p, "key": [scale0] + [0.] * 15 + [scale1] + [0.] * 15,
                       "value": [float(p)] * width + [-float(p)] * width})
    q = ([1.] + [0.] * 15) * 4
    return [header, *states, *({"op": "query", "position": p, "query": q} for p in (43, 61, 74))]


class Selecting(unittest.TestCase):
    def test_selected_reads_are_sparse_and_respect_causality_and_gqa(self):
        header, *events = fixture()
        cache = KV(header)
        for event in events[:-3]:
            cache.append(event["position"], event["key"], event["value"])
        accessed = []
        read = cache.read

        def watch(position, group):
            accessed.append((position, group))
            return read(position, group)

        cache.read = watch
        result = evaluate(cache, events[-1], 1, 1, 0)
        self.assertEqual(result["selected_pages_by_kv_head"], [[0, 4], [1, 4]])
        self.assertEqual(result["selected_kv_group_rows"], 54)
        sparse, dense = accessed[:54], accessed[54:]
        self.assertEqual(len(dense), result["exact_kv_group_rows"])
        self.assertEqual(len(dense), 150)
        for p, g in sparse:
            self.assertLessEqual(p, 74)
            self.assertIn(p // 16, result["selected_pages_by_kv_head"][g])
        self.assertTrue(all(h["retained_token_mass"] > .99 for h in result["head_metrics"]))

    def test_threshold_and_unlimited_preserve_the_scalar_attention_bits(self):
        for top, threshold in ((None, 0), (0, 128)):
            reports = list(replay(iter(map(json.dumps, fixture())), top, 1, threshold, 1 << 20))
            self.assertEqual(reports[-1]["queries"], 3)
            for result in reports[:-1]:
                self.assertEqual(result["selected_kv_group_rows"], result["exact_kv_group_rows"])
                for head in result["head_metrics"]:
                    pack = struct.Struct("<16d")
                    self.assertEqual(pack.pack(*head["selected_value"]), pack.pack(*head["exact_value"]))
                    self.assertEqual(head["log_normalizer_error"], 0.)
                    self.assertAlmostEqual(head["retained_token_mass"], 1.)

    def test_bias_and_sink_use_expected_softmax_mass(self):
        cache = KV({"schema": 1, "capacity": 4, "query_heads": 1, "kv_heads": 1, "width": 1, "page_tokens": 1})
        cache.append(0, [0.], [9.])
        cache.append(1, [0.], [15.])
        event = {"position": 1, "query": [1.], "sink": [math.log(3)], "bias": [[0., math.log(2)]]}
        result = evaluate(cache, event, 0, 1, 0)["head_metrics"][0]
        self.assertAlmostEqual(result["exact_value"][0], 5.5)
        self.assertAlmostEqual(result["selected_value"][0], 3.75)
        self.assertAlmostEqual(result["retained_token_mass"], 1 / 3)
        self.assertAlmostEqual(result["retained_attention_mass"], 2 / 3)

    def test_loose_summary_can_miss_the_oracle_page(self):
        cache = KV({"schema": 1, "capacity": 6, "query_heads": 1, "kv_heads": 1, "width": 2, "page_tokens": 2})
        keys = ([23., 0.], [0., 23.], [16., 16.], [16., 16.], [0., 0.], [0., 0.])
        for p, key in enumerate(keys):
            cache.append(p, key, key)
        result = evaluate(cache, {"position": 5, "query": [1., 1.]}, 1, 0, 0)
        self.assertEqual(result["selected_pages_by_kv_head"], [[0, 2]])
        head, = result["head_metrics"]
        self.assertLess(head["retained_token_mass"], .01)
        self.assertGreater(head["oracle_page_token_mass"], .99)

    def test_window_wrap_and_rewind_reject_stale_rows(self):
        cache = KV({"schema": 1, "capacity": 16, "query_heads": 1, "kv_heads": 1, "width": 1, "page_tokens": 4, "window": 13})
        for p in range(20):
            cache.append(p, [float(p)], [float(p)])
        event = {"position": 19, "query": [1.]}
        result = evaluate(cache, event, 0, 1, 0)
        self.assertEqual(result["selected_pages_by_kv_head"], [[1, 4]])
        self.assertEqual(result["selected_kv_group_rows"], 5)
        self.assertEqual(result["exact_kv_group_rows"], 13)
        with self.assertRaisesRegex(ValueError, "overwritten"):
            cache.rewind(3)
        cache.rewind(18)
        self.assertNotIn(4, cache.summaries)
        for p in (18, 19):
            cache.append(p, [-float(p)], [-float(p)])
        self.assertEqual(cache.read(19, 0), ((-19.,), (-19.,)))
        self.assertEqual(cache.upper(4, 0, (1.,)), 17.)
        cache.rewind(5)
        with self.assertRaisesRegex(ValueError, "overwritten"):
            evaluate(cache, {"position": 4, "query": [1.]}, None, 1, 0)
        cache.rewind(0)
        cache.append(0, [-2.], [5.])
        self.assertEqual(evaluate(cache, {"position": 0, "query": [1.]}, None, 1, 0)["head_metrics"][0]["exact_value"], [5.])

    def test_int8_summary_upper_bounds_fp16_scores(self):
        width, rows = 16, 16
        cache = KV({"schema": 1, "capacity": rows, "query_heads": 1, "kv_heads": 1, "width": width, "page_tokens": rows})
        rng = random.Random(12)
        for p in range(rows):
            key = [rng.uniform(-20, 20) for _ in range(width - 1)] + [math.ldexp((-1) ** p, -24)]
            cache.append(p, key, key)
        for _ in range(30):
            query = tuple(rng.uniform(-1, 1) for _ in range(width))
            bound = cache.upper(0, 0, query)
            scores = [cache.scale * math.fsum(q * k for q, k in zip(query, cache.read(p, 0)[0])) for p in range(rows)]
            self.assertGreaterEqual(bound, max(scores))


if __name__ == "__main__":
    if sys.argv[1:] == ["--dump-fixture"]:
        for event in fixture():
            print(json.dumps(event))
    else:
        unittest.main()
