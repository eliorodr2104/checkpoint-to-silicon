#!/usr/bin/env python3
"""Compare marginal and conditional expert predictions on a held-out route trace.

Usage: python3 tools/routing_locality.py train.json train.bin valid.json valid.bin
Create both pairs with c2si route MODEL --split train|valid --trace FILE.
"""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import json
import mmap
from pathlib import Path


class Trace:
    def __init__(self, report, data):
        self.model, self.split = report["model"], report["split"]
        self.E, self.K, self.T = (report[key] for key in ("experts", "experts_per_token", "row_tokens"))
        if not (0 < self.K <= self.E <= 256 and self.T > 0):
            raise ValueError("invalid expert or row dimensions")
        self.by_visit = report.get("trace_layout") == "application-row-token-rank"
        if "trace_layout" in report and not self.by_visit:
            raise ValueError("unknown trace layout")
        self.layers = report["application_layers"] if self.by_visit else list(range(report["layers"]))
        if not self.layers or any(layer < 0 for layer in self.layers):
            raise ValueError("invalid application map")
        self.groups = {}
        self.rows = 0
        for lang in ("en", "it"):
            group = report["languages"][lang]
            count, remainder = divmod(group["tokens"], self.T)
            if count <= 0 or remainder:
                raise ValueError("incomplete sequence in " + lang)
            self.groups[lang] = range(self.rows, self.rows + count)
            self.rows += count
            routed = {entry["layer"] for entry in group["layers"]}
            visits = [a for a, layer in enumerate(self.layers) if layer in routed]
            if not visits or (lang == "it" and visits != self.visits):
                raise ValueError("inconsistent routed layers")
            self.visits = visits
        if len(data) != self.rows * len(self.layers) * self.T * self.K:
            raise ValueError("trace size does not match route report")
        self.data = data

    def choice(self, row, visit, t):
        block = visit * self.rows + row if self.by_visit else row * len(self.layers) + visit
        at = (block * self.T + t) * self.K
        chosen = self.data[at:at + self.K]
        if max(chosen) >= self.E or len(set(chosen)) != self.K:
            raise ValueError("invalid routed top-k")
        return chosen


def evaluate(train, valid):
    if (train.split, valid.split) != ("train", "valid"):
        raise ValueError("expected separate train and valid splits")
    if (train.model, train.layers, train.visits, train.E, train.K, train.T) != (
            valid.model, valid.layers, valid.visits, valid.E, valid.K, valid.T):
        raise ValueError("trace protocols differ")
    output = []
    for lang in train.groups:
        previous_layer = {}
        totals = defaultdict(Counter)
        prev = None
        for visit in train.visits:
            layer = train.layers[visit]
            sources = [("previous_token", visit, 1)]
            if prev is not None:
                sources.append(("previous_application", prev, 0))
            if layer in previous_layer:
                sources.append(("previous_visit", previous_layer[layer], 0))
            prev = previous_layer[layer] = visit
            for name, source, lag in sources:
                marginal, conditional = Counter(), defaultdict(Counter)
                for row in train.groups[lang]:
                    for t in range(lag, train.T):
                        chosen = train.choice(row, visit, t)
                        marginal.update(chosen)
                        conditional[train.choice(row, source, t - lag)[0]].update(chosen)
                # Reuse the marginal order for unseen experts and to break conditional ties.
                ranking = sorted(range(train.E), key=lambda e: (-marginal[e], e))
                baseline = set(ranking[:train.K])
                forecasts = {key: set(sorted(ranking, key=lambda e: -counts[e])[:train.K])
                             for key, counts in conditional.items()}
                scores = totals[name]
                for row in valid.groups[lang]:
                    for t in range(lag, valid.T):
                        context = valid.choice(row, source, t - lag)[0]
                        chosen = valid.choice(row, visit, t)
                        scores["predictions"] += len(chosen)
                        scores["conditional_hits"] += len(forecasts.get(context, baseline).intersection(chosen))
                        scores["marginal_hits"] += len(baseline.intersection(chosen))
                        scores["unseen_contexts"] += context not in forecasts
        for name, scores in totals.items():
            n = scores["predictions"]
            output.append(dict(language=lang, source=name, **scores,
                               conditional_recall=scores["conditional_hits"] / n if n else None,
                               marginal_recall=scores["marginal_hits"] / n if n else None))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("train_json", "train_trace", "valid_json", "valid_trace"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    with ExitStack() as stack:
        def load(report, trace):
            handle = stack.enter_context(trace.open("rb"))
            data = stack.enter_context(mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ))
            return Trace(json.loads(report.read_text()), data)

        try:
            train = load(args.train_json, args.train_trace)
            valid = load(args.valid_json, args.valid_trace)
            if args.train_trace.samefile(args.valid_trace):
                raise ValueError("train and validation must be separate trace files")
            print(json.dumps({"model": train.model, "top_k": train.K, "scores": evaluate(train, valid)}, indent=2))
        except (OSError, KeyError, ValueError, TypeError) as err:
            parser.exit(1, f"routing_locality: {err}\n")


if __name__ == "__main__":
    main()
