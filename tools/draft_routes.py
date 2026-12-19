"""Estimate marginal new expert demand by layer for speculative blocks of 2..8 tokens."""
import argparse
from collections import Counter
from itertools import combinations
import struct
import hashlib
import json
import re
from pathlib import Path

from expert_trace import read_routes, TRACE_SIZE
from simulate_tiers import MixedSchedule, ternary_matrices


def new_counts(rows):
    # Use the same anchors at all seven distances, never crossing a request boundary.
    if len(rows) < 8:
        raise ValueError("need at least eight tokens per trace")
    counts = [0] * 8
    for i in range(7, len(rows)):
        seen = set()
        counts[0] += len(rows[i])
        for d in range(1, 8):
            seen.update(rows[i - d])
            counts[d] += sum(e not in seen for e in rows[i])
    return counts


def cold_profile(traces, uses):
    # Approximate resident sets by the union of recent routes. Never borrow a prefix from another request.
    mass = sum(uses)
    if not mass or not traces or min(map(len, traces)) < 104:
        raise ValueError("residency needs layer frequencies and at least 104 tokens per trace")
    profile = []
    for history in (0, 8, 32, 96):
        covered, windows, demand = 0, 0, [0] * 8
        for rows in traces:
            for i in range(96, len(rows) - 7):
                seen = set().union(*rows[i-history:i])
                covered += sum(uses[e] for e in seen)
                windows += 1
                before = len(seen)
                for d in range(8):
                    seen.update(rows[i+d])
                    demand[d] += len(seen) - before
        profile.append([covered / (mass * windows)] + [x / (windows * len(traces[0][0])) for x in demand])
    return profile


def vocabulary_order(lines, vocab):
    counts = [0] * vocab
    for line in lines:
        n, *ids = map(int, line.split())
        if n != len(ids) or not n or any(not 0 <= t < vocab for t in ids):
            raise ValueError("invalid calibration IDs")
        for t in ids:
            counts[t] += 1
    if not any(counts):
        raise ValueError("empty calibration")
    return sorted(range(vocab), key=lambda t: -counts[t])


def adjacent_order(uses, widths, traces):
    """Keep each eight-rank band. Pair frequently coactivated experts inside it."""
    rank = sorted(range(len(uses)), key=lambda e: (-uses[e], e))
    counts = Counter(pair for trace in traces for row in trace for pair in combinations(sorted(row), 2))
    for start in range(0, len(rank), 8):
        band = rank[start:start+8]
        pairs = sorted(combinations(band, 2), key=lambda ab: -counts[tuple(sorted(ab))])
        for a, b in pairs:
            if a not in band or b not in band or not counts[tuple(sorted((a, b)))]:
                continue
            if ternary_matrices(widths[b]):
                a, b = b, a
            if not widths[a] or not widths[b] or ternary_matrices(widths[b]):
                continue
            band.remove(a)
            band.remove(b)
            yield a
            yield b
        yield from band


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lower", type=Path, help="directory with receipt.json and schedule.h")
    parser.add_argument("pairs", type=Path, nargs="+", help="IDS TRACE [IDS TRACE ...] from MODEL_BENCH_ROUTES")
    parser.add_argument("--expert-order", type=Path, help="write a lower-time locality profile for this expert table")
    parser.add_argument("--residency", action="store_true", help="include conditional demand by resident frequency mass")
    parser.add_argument("--vocabulary", type=Path, help="calibration.ids for the experimental shared Q4 head layout")
    parser.add_argument("--head-q3-after", type=int, help="requantize the shared Q4 head after N reordered rows (changes target)")
    args = parser.parse_args()
    if args.head_q3_after is not None and not args.vocabulary:
        parser.error("--head-q3-after requires --vocabulary")
    if len(args.pairs) % 2:
        parser.error("provide both IDs and trace for each request")
    receipt = (args.lower / "receipt.json").read_bytes()
    path = args.lower / "schedule.h"
    if hashlib.sha256(path.read_bytes()).hexdigest() != json.loads(receipt)["files"]["schedule.h"]["sha256"]:
        parser.error("schedule differs from lower receipt")
    layout = MixedSchedule(path)
    if layout.visits != list(range(len(layout.visits))):
        parser.error("expected a single ordered visit per layer")
    captures = []
    totals = [[0] * 8 for _ in layout.visits]
    for ids, trace in zip(args.pairs[::2], args.pairs[1::2]):
        with trace.open("rb") as f:
            raw = f.read(TRACE_SIZE + 1)
        routes = read_routes(raw, ids.read_text(), layout, int.from_bytes(raw[12:16], "little"))
        if args.residency or args.expert_order:
            captures.append(routes)
        for total, rows in zip(totals, routes):
            for d, n in enumerate(new_counts(rows)):
                total[d] += n
    record = dict(format="draft-routes-v1", lower_sha256=hashlib.sha256(receipt).hexdigest(), new_counts=totals)
    if args.residency or args.expert_order:
        match = re.search(r"model_expert_uses\[MODEL_LAYERS\]\[MODEL_EXPERTS\] = \{([^;]+)\};", path.read_text())
        uses = [list(map(int, re.findall(r"\d+", row))) for row in re.findall(r"\{([^{}]*)\}", match[1])] if match else []
        if len(uses) != len(totals) or any(len(row) != layout.experts for row in uses):
            parser.error("expected a complete calibration table")
        if args.residency:
            record.update(format="draft-routes-v2", cold=[cold_profile(rows, u) for rows, u in zip(zip(*captures), uses)])
        if args.expert_order:
            profile = bytearray(struct.pack("<8sII", b"C2SIORD1", len(uses), layout.experts))
            for layer, (rows, u) in enumerate(zip(zip(*captures), uses)):
                bits = [layout.table[layer * layout.experts + e][1] for e in range(layout.experts)]
                for e in adjacent_order(u, bits, rows):
                    profile.extend(struct.pack("<III", e, u[e], bits[e]))
            with args.expert_order.open("xb") as out:
                out.write(profile)
    if args.vocabulary:
        vocab = json.loads(receipt)["readout"]["vocabulary"]
        with args.vocabulary.open() as f:
            record["head_order"] = vocabulary_order(f, vocab)
        if args.head_q3_after is not None:
            if not (0 < args.head_q3_after < vocab) or args.head_q3_after % 256:
                parser.error("head boundary must be inside vocabulary and aligned to 256 rows")
            record["head_q3_after"] = args.head_q3_after
    print(json.dumps(record))


if __name__ == "__main__":
    main()
