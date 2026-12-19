"""Replay fresh, single-block native bench captures against the matching compiled schedule."""

import argparse
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path

from expert_trace import metrics, read_routes
from projections import active_bytes, candidates, counts
from simulate_tiers import MixedSchedule, ternary_matrices

FIELDS = ("misses", "rounds", "read_bytes", "bypass")
MODES = ("lfu", "layer", "bypass", "both")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def replay(binary, control, rows, prompt, mode, mapping, weights, decay=95):
    args = [
        control["expert_budget_bytes"],
        control["expert_slots_active"],
        prompt,
        len(rows[0]) - prompt,
        mode,
        decay,
    ]
    require(
        control["prompt_tokens"] == prompt
        and control["decode_steps"] == len(rows[0]) - prompt
        and not control["accepted_drafts"]
        and not control["qsa"],
        "wrong bench geometry",
    )
    raw = b"".join(b"".join(layer) for layer in rows)
    data = subprocess.check_output([binary, *map(str, args)], input=weights + bytes(mapping) + raw).splitlines()
    slots, prefix = map(int, data[0].split())
    require(
        (slots, prefix) == (control["expert_slots"], control["expert_prefix_bytes"]),
        "wrong slot layout",
    )
    pre, dec = [dict(zip(FIELDS, map(int, line.split()), strict=True)) for line in data[1:3]]
    misses = list(map(int, data[3].split()))
    require(sum(misses) == dec["misses"], "miss accounting")
    return pre, dec, misses, list(map(int, data[4].split()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("schedule", type=Path)
    parser.add_argument("traces", type=Path)
    parser.add_argument("--prompt", type=int, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--sens", type=Path, required=True)
    opt = parser.parse_args()
    layout = MixedSchedule(opt.schedule)
    require(
        layout.visits == list(range(len(layout.widths))) and layout.experts <= 256,
        "unsupported layout",
    )
    traces = {}
    for path in sorted(opt.traces.glob("*.bin")):
        ids = path.with_suffix(".ids").read_text()
        traces[path.stem] = read_routes(path.read_bytes(), ids, layout, opt.prompt)
    train = [name for name in traces if name.startswith("train")]
    test = [name for name in traces if name.startswith("test")]
    hold = [name for name in traces if name.startswith("hold")]
    splits = {"train": train, "test": test, "hold": hold}
    require(
        all(splits.values()) and sum(map(len, splits.values())) == len(traces),
        "need train, test and hold captures",
    )
    require(
        len({hashlib.sha256(b"".join(b"".join(layer) for layer in rows)).digest() for rows in traces.values()})
        == len(traces),
        "duplicate routes",
    )
    require(len({len(rows[0]) for rows in traces.values()}) == 1, "unequal lengths")
    controls = {p.stem: metrics(p.read_text()) for p in sorted(opt.traces.glob("*G.json"))}
    require(controls and "train0" in train, "need native LFU controls on train0")
    E = layout.experts
    original = list(range(E)) * len(layout.widths)
    results, cold, singles = {}, {}, {}
    neutral = bytes([100]) * len(layout.widths)
    checks = {p.stem: metrics(p.read_text()) for p in opt.traces.glob("*.check")}
    require(set(checks) == set(controls) and "test10" in test, "need LFU controls on test10")
    lru = {}
    for name, rows in traces.items():
        ref = metrics((opt.traces / (name + ".metrics")).read_text())
        pre, dec, _, _ = replay(opt.binary, ref, rows, opt.prompt, 0, original, neutral, 0)
        lru[name] = [ref["decode_experts"]["read_bytes"], dec["read_bytes"]]
        require(
            pre["read_bytes"] == ref["prefill_experts"]["read_bytes"],
            "prefill mismatch",
        )
    hot = {name: counts(rows, opt.prompt, E) for name, rows in traces.items()}
    active = active_bytes(layout)

    def evaluate(budget, names, mode, mapping, weights=neutral, collect=False):
        native = controls[budget]
        prefill, decode, per_trace = Counter(), Counter(), {}
        fmt = [i - i % E + v for i, v in enumerate(mapping)]
        for name in names:
            pre, dec, misses, single = replay(opt.binary, native, traces[name], opt.prompt, mode, mapping, weights)
            require(
                sum(n * layout.table[j][2] for n, j in zip(misses, fmt, strict=True)) == dec["read_bytes"],
                "wrong extents",
            )
            dec["active_bytes"] = sum(n * active[fmt[i]] for i, n in hot[name].items())
            dec["ternary_reads"] = sum(n for n, j in zip(misses, fmt) if n and ternary_matrices(layout.table[j][1]))
            if collect:
                if name in train:
                    cold[budget].update({i: n for i, n in enumerate(misses) if n})
                    singles[budget].update(dict(enumerate(single)))
                if name in ("train0", "test10"):
                    ref = native if name == "train0" else checks[budget]
                    require(
                        all(ref[k] == native[k] for k in ("expert_budget_bytes", "expert_slots_active")),
                        "budget drift",
                    )
                    results[budget][name] = {
                        phase: {k: [ref[phase + "_experts"][k], sim[k]] for k in FIELDS[:3]}
                        for phase, sim in [("prefill", pre), ("decode", dec)]
                    }
            prefill.update(pre)
            decode.update(dec)
            per_trace[name] = dec["read_bytes"]
        return {
            "prefill": prefill,
            "decode": decode,
            "decode_bytes_by_trace": per_trace,
        }

    for budget, native in controls.items():
        stats = {
            key: native[key]
            for key in (
                "expert_budget_bytes",
                "expert_prefix_bytes",
                "expert_slots",
                "expert_slots_active",
            )
        }
        results[budget] = stats
        cold[budget], singles[budget] = Counter(), Counter()
        for split, names in splits.items():
            stats[split] = {
                label: evaluate(budget, names, mode, original, collect=mode == 0) for mode, label in enumerate(MODES)
            }
        # Price an extra round only if blocking this read would remove the last miss of its visit.
        prices = []
        for l in range(len(layout.widths)):
            entries = range(l * E, (l + 1) * E)
            volume = sum(cold[budget][i] * layout.table[i][2] for i in entries)
            prices.append((volume / 3.4e6 + 0.35 * singles[budget][l]) / max(1, sum(cold[budget][i] for i in entries)))
        mean = sum(prices) / len(prices)
        weights = bytes(min(255, max(1, round(100 * v / mean))) if v else 100 for v in prices)
        stats["layer_percent"] = list(weights)
        for split, names in splits.items():
            stats[split]["round"] = evaluate(budget, names, 0, original, weights)
    prefix = max(d["expert_prefix_bytes"] for d in controls.values())
    projections = {}
    for label, limit, swaps, changes in candidates(
        layout,
        [traces[n] for n in train],
        opt.prompt,
        cold.values(),
        prefix,
        opt.plan,
        opt.sens,
    ):
        projections[label] = {
            "limit": limit,
            "swaps": swaps,
            "relative_proxy_change": changes,
        }
        require(max(changes.values()) <= limit, "domain cap exceeded")
        mapping = original.copy()
        for l, a, b in swaps:
            require(
                mapping[l * E + a] == a and mapping[l * E + b] == b and a != b,
                "overlapping swaps",
            )
            mapping[l * E + a], mapping[l * E + b] = b, a
        for budget, stats in results.items():
            for split, names in splits.items():
                stats[split][label] = evaluate(budget, names, 0, mapping)
                if not swaps:
                    require(
                        stats[split][label] == stats[split]["lfu"],
                        "identity permutation changed results",
                    )
    paths = [
        opt.plan,
        opt.sens,
        opt.sens.with_name(opt.sens.name + ".domain-errors"),
        opt.schedule,
        *sorted(opt.traces.glob("*.ids")),
        *sorted(opt.traces.glob("*.bin")),
    ]
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    report = {
        "prompt": opt.prompt,
        "decode": len(traces["train0"][0]) - opt.prompt,
        "lru_check": lru,
        "sha256": hashes,
        "projections": projections,
        "budgets": results,
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
