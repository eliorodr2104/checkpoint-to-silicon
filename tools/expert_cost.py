#!/usr/bin/env python3
"""Fit and validate a decode cost model, then choose a retained MoE width plan.

Usage: python3 tools/expert_cost.py STUDY.json

Paths are relative to the study. See tests/test_expert_cost.py for a complete
manifest. Inputs are compile reports with matching search cohort fingerprints,
schedule.h beside forward.h, train/valid
c2si route --trace pairs, and stdout from native bench on the corresponding
trace rows. Use the same host, NEON, thread count and prompt length throughout,
fresh requests, MODEL_PREFETCH=0, MODEL_DECAY=0 and MODEL_SKIP=0. Bench must use
the exact token IDs from that trace row. The fit allows FP teacher routes to
approximate routes in the quantized binary. Held-out counter errors quantify
this approximation. It does not model prefetch, pressure or P0.
"""
import argparse
import json
import math
from pathlib import Path
import statistics

from pareto import load_report, number
from routing_locality import Trace
from simulate_tiers import MixedSchedule, replay_mixed


IO = ("read_mb", "read_rounds", "ternary_misses")


def mean(values):
    return statistics.fmean(values)


def regression(rows, response):
    """Least squares over a few columns, scaled before checking for collinearity."""
    n = len(rows[0])
    scales = [math.sqrt(sum(row[i] ** 2 for row in rows)) for i in range(n)]
    if len(rows) < n or min(scales, default=1) == 0:
        raise ValueError("calibration does not identify all requested costs")
    scaled = [[x / scale for x, scale in zip(row, scales)] for row in rows]
    columns = list(zip(*scaled))
    system = [[sum(x * y for x, y in zip(a, b)) for b in columns] +
              [sum(x * y for x, y in zip(a, response))] for a in columns]
    for i in range(n):
        pivot = max(range(i, n), key=lambda j: abs(system[j][i]))
        if abs(system[pivot][i]) < 1e-8:
            raise ValueError("calibration costs are collinear; vary formats, budgets or routing rows")
        system[i], system[pivot] = system[pivot], system[i]
        system[i] = [x / system[i][i] for x in system[i]]
        for j in range(n):
            if j != i:
                system[j] = [x - system[j][i] * y for x, y in zip(system[j], system[i])]
    return [row[-1] / scale for row, scale in zip(system, scales)]


def dot(left, right):
    return sum(a * b for a, b in zip(left, right))


def fit_io(rows):
    active = [i for i in range(len(IO)) if any(row["io"][i] for row in rows)]
    y = [row["read"] for row in rows]
    if not active and any(y):
        raise ValueError("a measured read has no corresponding trace events")
    if active:
        regression([[row["io"][i] for i in active] for row in rows], y)
    best = None
    for mask in range(1 << len(active)):
        columns = [i for bit, i in enumerate(active) if mask >> bit & 1]
        x = [[row["io"][i] for i in columns] for row in rows]
        rates = regression(x, y) if columns else []
        if any(rate < 0 for rate in rates):
            continue
        error = sum((dot(row, rates) - actual) ** 2 for row, actual in zip(x, y))
        if best is None or error < best[0]:
            best = error, {IO[i]: 0. for i in active}
            best[1].update((IO[i], rate) for i, rate in zip(columns, rates))
    return best[1]


def fit(rows):
    seen = sorted({bits for row in rows for bits, n in row["compute"].items() if n})
    anchor = seen[-1]
    widths = seen[:-1]
    compute = [[1.] + [row["compute"].get(bits, 0.) for bits in widths] for row in rows]
    read = [row["read"] for row in rows]
    wall = [row["wall"] for row in rows]
    if any(read):
        rates = regression([x + [r] for x, r in zip(compute, read)], wall)
        exposed = min(1., max(0., rates[-1]))
        if exposed != rates[-1]:
            rates = regression(compute, [y - exposed * r for y, r in zip(wall, read)]) + [exposed]
    else:
        rates = regression(compute, wall) + [0.]
    return {"read_ms_per_unit": fit_io(rows), "resident_ms_per_token_at_anchor": rates[0],
            "anchor_width": anchor, "ms_per_routed_expert_delta": {anchor: 0., **dict(zip(widths, rates[1:-1]))},
            "read_wall_fraction": rates[-1],
            "max_io_per_token": {name: max(row["io"][i] for row in rows) for i, name in enumerate(IO)}}


def predict(model, row):
    read_rates = model["read_ms_per_unit"]
    compute_rates = model["ms_per_routed_expert_delta"]
    if any(value and key not in read_rates for key, value in zip(IO, row["io"])):
        raise ValueError("missing calibration for an I/O or T1 event")
    if any(value and bits not in compute_rates for bits, value in row["compute"].items()):
        raise ValueError("missing calibration for a compute format")
    read = dot(row["io"], [read_rates.get(key, 0.) for key in IO])
    resident = model["resident_ms_per_token_at_anchor"] + sum(compute_rates[b] * n for b, n in row["compute"].items())
    wall = resident + read * model["read_wall_fraction"]
    if not math.isfinite(wall) or resident <= 0 or wall <= 0:
        raise ValueError("invalid cost outside the calibration range")
    return wall, read


def features(trace, layout, sample, prompt, slots, prefix):
    rounds, counts = replay_mixed(trace, layout, sample["language"], sample["row"], prompt, slots, prefix)
    n = trace.T - prompt
    compute = {}
    for bits, uses in counts["uses"].items():
        physical = 2 if bits == 1 else bits
        compute[physical] = compute.get(physical, 0.) + uses / n
    formats = {bits: {key + "_per_token": values[bits] / n for key, values in counts.items()}
               for bits in sorted(counts["uses"])}
    for values in formats.values():
        values["hit_rate"] = (values["prefix_hits_per_token"] + values["slot_hits_per_token"]) / values["uses_per_token"]
    return {"io": [sum(counts["read_bytes"].values()) / (1e6 * n), rounds / n, counts["misses"][1] / n],
            "compute": compute, "formats": formats}


def measure(data, trace, layout, sample, prompt):
    runs = [json.loads(line[8:]) for line in data.splitlines() if line.startswith("METRICS ")]
    if len(runs) != 1:
        raise ValueError("each benchmark must contain one native METRICS line")
    m, = runs
    n = trace.T - prompt
    if (m["prompt_tokens"], m["decode_steps"], m["reused_tokens"], m["accepted_drafts"]) != (prompt, n, 0, 0):
        raise ValueError("benchmark must use a fresh, teacher-forced trace row")
    stats = m["decode_experts"]
    slots, prefix = layout.placement(m["expert_budget_bytes"])
    if m["expert_prefix_bytes"] != prefix or (slots and (m["expert_slots_active"], m["expert_slots"]) != (slots, slots)):
        raise ValueError("benchmark slot placement differs from the supported LRU configuration")
    if stats["prefetches"] or stats["skipped"]:
        raise ValueError("benchmark used prefetch or MODEL_SKIP")
    if sum(stats[field] for field in ("hits", "slot_hits", "misses")) != n * len(layout.visits) * layout.top_k:
        raise ValueError("benchmark expert uses disagree with the scheduled decode applications")
    out = features(trace, layout, sample, prompt, slots, prefix)
    out.update(wall=number(m["decode_ms"], "decode_ms", 1e-9) / n, read=number(stats["read_ms"], "read_ms", 0) / n,
               read_mb=number(stats["read_bytes"], "read_bytes", 0, integer=True) / (1e6 * n),
               rounds=number(stats["rounds"], "rounds", 0, integer=True) / n, point=sample["benchmark"])
    return out


def residuals(model, rows):
    output = []
    for row in rows:
        wall, read = predict(model, row)
        output.append({"benchmark": row["point"], "wall_ms_per_token": row["wall"], "predicted_wall_ms_per_token": wall,
                       "error_ms_per_token": wall - row["wall"], "relative_error": (wall - row["wall"]) / row["wall"],
                       "read_ms_per_token": row["read"], "predicted_read_ms_per_token": read,
                       "read_mb_error_per_token": row["io"][0] - row["read_mb"],
                       "rounds_error_per_token": row["io"][1] - row["rounds"]})
    return output


def study(path):
    config = json.loads(path.read_text())
    root = path.parent
    workload = config["workload"]
    if (workload["backend"], workload["prefetch"], workload["decay"], workload["skip"]) != ("neon", 0, 0, 0):
        raise ValueError("expected NEON with prefetch, LFU decay and skip disabled")
    prompt = number(workload["prompt_tokens"], "prompt_tokens", 1, integer=True)
    number(workload["threads"], "threads", 1, integer=True)
    traces, trace_data = {}, {}
    for split in ("train", "valid"):
        description = config["traces"][split]
        trace_data[split] = (root / description["choices"]).read_bytes()
        traces[split] = Trace(json.loads((root / description["route"]).read_text()), trace_data[split])
        if traces[split].split != split:
            raise ValueError(f"{split} trace has the wrong split")
    train, valid = traces["train"], traces["valid"]
    if trace_data["train"] == trace_data["valid"] or (train.model, train.layers, train.K, train.E, train.T) != (
            valid.model, valid.layers, valid.K, valid.E, valid.T):
        raise ValueError("fit and validation need distinct, comparable trace bytes")

    plans, cohort, shape, core_widths = {}, None, None, None
    for p in config["plans"]:
        key, record, report = load_report(root / p["report"])
        if key is None:
            raise ValueError(f"{p['report']} has no search cohort fingerprint for plan selection")
        schedule = root / p["schedule"]
        layout = MixedSchedule(schedule)
        if (schedule.with_name("weights.bin").stat().st_size != layout.weight_bytes - layout.file_bytes or
                schedule.with_name("weights.bin.experts").stat().st_size != layout.file_bytes):
            raise ValueError("retained payload sizes disagree with the schedule")
        if cohort is not None and (key != cohort or layout.shape != shape or report["bits"] != core_widths):
            raise ValueError("plans have different checkpoints, quality cohorts, expert shapes or core widths")
        cohort, shape = key, layout.shape
        core_widths = report["bits"]
        if p["id"] in plans or record["weight_bytes"] != layout.weight_bytes or report["experts"] != layout.widths:
            raise ValueError("duplicate plan or schedule does not match the compile report")
        plans[p["id"]] = layout, record, p["schedule"]

    fit_samples, validation = config["fit"], config["validate"]
    used = [{(root / sample["benchmark"]).resolve() for sample in samples} for samples in (fit_samples, validation)]
    if not all(used) or used[0] & used[1]:
        raise ValueError("fit and validation need separate benchmark files")

    def rows(split, points):
        return [measure((root / p["benchmark"]).read_text(), traces[split], plans[p["plan"]][0], p, prompt) for p in points]

    fit_rows, validation_rows = rows("train", fit_samples), rows("valid", validation)
    model = fit(fit_rows)
    fit_error, valid_error = residuals(model, fit_rows), residuals(model, validation_rows)
    bound = max(abs(row["error_ms_per_token"]) for row in valid_error)
    worst_relative = max(abs(row["relative_error"]) for row in valid_error)
    selection = config["selection"]
    budget = number(selection["expert_budget_bytes"], "expert budget", 1, integer=True)
    cap = number(selection["max_weight_bytes"], "weight byte cap", 1, integer=True)
    tolerance = number(selection["max_validation_relative_error"], "validation error cap", 0)
    limits = selection["max_search_ppl_pct"]
    candidates = []
    for identity, (layout, report, schedule) in plans.items():
        item = {"id": identity, "schedule": schedule, **report}
        candidates.append(item)
        try:
            quality = report["search_delta_ppl_pct"]
            if set(limits) != set(quality):
                raise ValueError("supply a search quality limit for each served domain")
            if layout.weight_bytes > cap or any(quality[name] > number(limit, f"{name} limit") for name, limit in limits.items()):
                raise ValueError("weight or search quality cap exceeded")
            slots, prefix = layout.placement(budget)
            samples = [features(valid, layout, {"language": language, "row": row}, prompt, slots, prefix)
                       for language, indices in valid.groups.items() for row in range(len(indices))]
            predicted = [predict(model, row) for row in samples]
            if any(value > model["max_io_per_token"][key] for row in samples for key, value in zip(IO, row["io"])):
                raise ValueError("I/O demand exceeds the calibration range")
            item.update(predicted_ms_per_token=mean(p[0] for p in predicted), predicted_read_ms_per_token=mean(p[1] for p in predicted),
                        prefix_bytes=prefix, slots=slots)
            item["formats"] = {
                bits: {key: sum(row["formats"].get(bits, {}).get(key, 0.) for row in samples) / len(samples)
                       for key in ("uses_per_token", "prefix_hits_per_token", "slot_hits_per_token", "misses_per_token",
                                   "read_bytes_per_token")}
                for bits in sorted({b for row in samples for b in row["formats"]})
            }
        except ValueError as exc:
            item["excluded"] = str(exc)
    baseline = selection["baseline"]
    if baseline not in plans:
        raise ValueError("baseline must identify a supplied plan")
    eligible = sorted((p for p in candidates if "excluded" not in p), key=lambda p: (p["predicted_ms_per_token"], p["id"]))
    base = next((p for p in eligible if p["id"] == baseline), None)
    chosen, reason = None, "no feasible plan"
    if eligible:
        best = eligible[0]
        if worst_relative > tolerance:
            chosen, reason = base, "held-out error exceeds the configured tolerance"
        elif base and base["predicted_ms_per_token"] - best["predicted_ms_per_token"] <= 2 * bound:
            chosen, reason = base, "no gain above twice the largest held-out absolute error"
        else:
            chosen, reason = best, "lowest predicted cost within weight and quality caps"
    return {"workload": workload, "shape": {"width": shape[0], "hidden": shape[1]}, "expert_budget_bytes": budget,
            "fit": model, "errors": {"fit": fit_error, "validation": valid_error, "validation_max_relative": worst_relative},
            "candidates": candidates, "selected": chosen["id"] if chosen else None,
            "selected_width_report": chosen["report"] if chosen else None, "selection_reason": reason}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("study", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(study(args.study), indent=2, allow_nan=False))
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as error:
        parser.exit(1, f"expert_cost: {error}\n")


if __name__ == "__main__":
    main()
