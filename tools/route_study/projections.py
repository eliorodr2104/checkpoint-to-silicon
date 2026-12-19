"""Constrained width swaps for fixed-route replay. Never rewrites a compiled plan."""

import hashlib
import json
import math
from collections import Counter
from functools import lru_cache
from itertools import combinations

from simulate_tiers import (
    compute_format,
    stored_expert_bytes,
    ternary_matrices,
    width_spec,
)

# src/quant/sequential.h, expert_pair_index
PAIRS = [(2, 3), (2, 4), (3, 2), (3, 4), (4, 2), (4, 3), (1, 2), (1, 3), (1, 4), (2, 1), (3, 1), (4, 1)]
DOMAINS = ("en", "it", "code", "math", "reasoning")


def errors(layout, plan, sensitivity):
    meta = json.loads(plan.read_text())
    sens = json.loads(sensitivity.read_text())
    info = meta["moe_sensitivity"]
    allocation = info["domain_allocation"]
    domains = [allocation["domains"][name] for name in DOMAINS]
    if (
        meta["experts"] != layout.widths
        or len(sens["layers"]) != len(layout.widths)
        or len({d["training_rows"] for d in domains}) != 1
        or allocation["prior_routes"] != 8
        or any(info[k] != sens[k] for k in ("prior", "weighting"))
    ):
        raise ValueError("need matching plan and balanced calibration")
    raw = sensitivity.with_name(sensitivity.name + ".domain-errors").read_bytes()
    n, groups = len(layout.table), len(domains)
    data = memoryview(raw)[130:]
    if len(data) != 8 * n * groups * 18 or hashlib.sha256(data).hexdigest().encode() != raw[65:129]:
        raise ValueError("invalid domain error cache")
    counts = data[: 8 * n * groups].cast("Q")
    parts = data[8 * n * groups :].cast("d")

    @lru_cache(maxsize=65536)
    def cost(i, bits):
        l, e = divmod(i, layout.experts)
        row = sens["layers"][l]
        spec = width_spec(bits)
        if isinstance(spec, dict):
            j = PAIRS.index((spec["gate"], spec["down"]))
            pooled = row["pairs"][12 * e + j]
            pos = 5 * n + 12 * i + j
        else:
            pooled = row["errors"][5 * e + bits]
            pos = 5 * i + bits
        local = parts[pos * groups : (pos + 1) * groups]
        uses = [counts[g * n + i] for g in range(groups)]
        if pooled is None or any(not math.isfinite(x) or x < 0 for x in local):
            return None
        if (
            sum(uses) != row["uses"][e]
            or not math.isclose(sum(local), pooled, rel_tol=1e-8, abs_tol=1e-22)
            or not math.isclose(row["kappa"], info["kappa"][l], rel_tol=1e-5)
        ):
            raise ValueError("domain evidence does not match pooled sensitivity")
        # Same shrinkage as attach_domains in src/analysis/moe.c for equal-sized domains.
        return tuple(
            row["kappa"] * (u * x * groups + 8 * pooled * (u * groups + 8) / (sum(uses) + 8)) / (u + 8)
            for u, x in zip(uses, local)
        )

    baseline = [d["selected_proxy"] for d in domains]
    original = [cost(i, bits) for i, (_, bits, _) in enumerate(layout.table)]
    if None in original or not all(math.isfinite(b) and b > 0 for b in baseline):
        raise ValueError("incomplete baseline measurements")
    core = [b - sum(column) for b, column in zip(baseline, zip(*original))]
    if min(core) < 0 or max(core) - min(core) > 1e-7:
        raise ValueError("inconsistent domain baseline")
    return cost, baseline, sens["layers"]


def active_bytes(layout):
    return [
        stored_expert_bytes(width_spec(compute_format(bits)), *layout.shape) if bits else 0
        for _, bits, _ in layout.table
    ]


def counts(rows, prompt, experts):
    return Counter(l * experts + e for l, layer in enumerate(rows) for row in layer[prompt:] for e in row)


def candidates(layout, train, prompt, cold, prefix, plan, sensitivity):
    cost, baseline, layers = errors(layout, plan, sensitivity)
    hot, seen = Counter(), Counter()
    for rows in train:
        uses = counts(rows, prompt, layout.experts)
        hot.update(uses)
        seen.update(uses.keys())
    size = active_bytes(layout)
    choices = []
    E = layout.experts
    for l, row in enumerate(layers):
        # Protect rare experts, the mapped region and existing ternary eligibility.
        eligible = [
            l * E + e
            for e, u in enumerate(row["uses"])
            if u >= 32 and layout.table[l * E + e][0] >= prefix and layout.table[l * E + e][1]
        ]
        for i, j in combinations(eligible, 2):
            if layout.table[i][2] < layout.table[j][2]:
                i, j = j, i
            _, a, x = layout.table[i]
            _, b, y = layout.table[j]
            if (
                x == y
                or seen[i] < 2
                or hot[i] <= hot[j]
                or size[i] < size[j]
                or bool(ternary_matrices(a)) != bool(ternary_matrices(b))
            ):
                continue
            saved = [(m[i] - m[j]) * (x - y) for m in cold]
            if min(saved) < 0 or not sum(saved):
                continue
            # A larger ternary share means more unpacking per cold visit.
            if ternary_matrices(b) > ternary_matrices(a):
                continue
            scores = (cost(i, b), cost(j, a), cost(i, a), cost(j, b))
            if None in scores:
                continue
            delta = [(u + v - p - q) / base for (u, v, p, q), base in zip(zip(*scores), baseline)]
            choices.append((-sum(saved), i, j, delta))
    for label, limit in [("strict", 0), ("mixed", 0.005), ("ratio", 0.005)]:
        if label == "ratio":
            choices.sort(key=lambda c: c[0] / max(1e-12, max(c[3])))
        else:
            choices.sort()
        change = [0.0] * len(DOMAINS)
        swaps, used = [], set()
        for _, i, j, delta in choices:
            if i in used or j in used:
                continue
            after = [a + b for a, b in zip(change, delta)]
            if max(after) > limit:
                continue
            change = after
            used.update((i, j))
            swaps.append([i // E, i % E, j % E])
        yield label, limit, swaps, dict(zip(DOMAINS, change))
