#!/usr/bin/env python3
"""Fit and validate a decode cost model, then choose a retained MoE width plan.

Usage: python3 tools/expert_cost.py STUDY.json
Add --frontier to combine the cost with weight and search-panel trade-offs.

Paths are relative to the study. A plan may name its packed core in "weights";
by default it is weights.bin beside the schedule. The expert file uses the same
name with .experts appended. See tests/test_expert_cost.py for a complete
manifest. Inputs are compile reports with matching search cohort fingerprints,
schedule.h beside forward.h, train/valid c2si route --trace pairs, and stdout from native bench on the corresponding
trace rows. Use the same host, NEON, thread count and prompt length throughout,
fresh requests, one-token decode, default slot placement within MODEL_MEMORY,
and MODEL_PREFETCH=0, MODEL_DECAY=0 and MODEL_SKIP=0. Bench must use
the exact token IDs from that trace row. The fit allows FP teacher routes to
approximate routes in the quantized binary. Held-out counter errors quantify
this approximation. Rows that choose a pruned expert require an active routing
trace. For a plan's native choices, list the captures made by expert_trace.py
under its native_traces.train and native_traces.valid keys. Use the same JSON
captures as benchmark paths. The trace runs separately from the timed bench.
Both flows use the global route --trace-ids rows as the common input cohort.
Mixed gate/up and down widths need their own calibrated compute class.
With --frontier, selection.max_peak_rss_bytes optionally bounds observed RSS
on all held-out trace rows at the requested expert budget.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics

from bench_ablation import file_identity
from expert_trace import decode_capture, identity as capture_identity, metrics, read_capture
from pareto import digest, frontier, json_object, load_report, number
from routing_locality import Trace
from simulate_tiers import MixedSchedule, PrunedRouteError, compute_format, replay_mixed, ternary_matrices, width_spec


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
    anchor_format = width_spec(anchor)
    return {"read_ms_per_unit": fit_io(rows), "resident_ms_per_token_at_anchor": rates[0],
            "anchor_width": anchor_format if isinstance(anchor_format, int) else None,
            "anchor_format": anchor_format, "compute_formats": {bits: width_spec(bits) for bits in seen},
            "ms_per_routed_expert_delta": {anchor: 0., **dict(zip(widths, rates[1:-1]))},
            "read_wall_fraction": rates[-1],
            "max_io_per_token": {name: max(row["io"][i] for row in rows) for i, name in enumerate(IO)}}


def predict(model, row):
    read_rates = model["read_ms_per_unit"]
    compute_rates = model["ms_per_routed_expert_delta"]
    if any(value and key not in read_rates for key, value in zip(IO, row["io"])):
        raise ValueError("missing calibration for an I/O or T1 event")
    for bits, value in row["compute"].items():
        if value and bits not in compute_rates:
            raise ValueError(f"missing calibration for compute format {width_spec(bits)}")
    read = dot(row["io"], [read_rates.get(key, 0.) for key in IO])
    resident = model["resident_ms_per_token_at_anchor"] + sum(compute_rates[b] * n for b, n in row["compute"].items() if n)
    wall = resident + read * model["read_wall_fraction"]
    if not math.isfinite(wall) or resident <= 0 or wall <= 0:
        raise ValueError("invalid cost outside the calibration range")
    return wall, read


def features(trace, layout, sample, prompt, slots, prefix):
    rounds, counts = replay_mixed(trace, layout, sample["language"], sample["row"], prompt, slots, prefix)
    n = trace.T - prompt
    compute = {}
    for bits, uses in counts["uses"].items():
        physical = compute_format(bits)
        compute[physical] = compute.get(physical, 0.) + uses / n
    formats = {bits: {key + "_per_token": values[bits] / n for key, values in counts.items()}
               for bits in sorted(counts["uses"])}
    for values in formats.values():
        values["hit_rate"] = (values["prefix_hits_per_token"] + values["slot_hits_per_token"]) / values["uses_per_token"]
    return {"io": [sum(counts["read_bytes"].values()) / (1e6 * n), rounds / n, sum(misses * ternary_matrices(bits) for bits, misses in counts["misses"].items()) / n],
            "compute": compute, "formats": formats}


def measure(data, trace, layout, sample, prompt, qualify=False):
    m = metrics(data) if isinstance(data, str) else data
    if m.get("experimental_route_trace"):
        raise ValueError("an instrumented route capture cannot be used as timing evidence")
    n = trace.T - prompt
    if (m["prompt_tokens"], m["decode_steps"], m["reused_tokens"], m["accepted_drafts"]) != (prompt, n, 0, 0):
        raise ValueError("benchmark must use a fresh, teacher-forced trace row")
    stats = m["decode_experts"]
    expert_budget = number(m["expert_budget_bytes"], "native expert budget", 1, integer=True)
    slots, prefix = layout.placement(expert_budget)
    possible_slots = (slots,) if slots else (0, layout.top_k)  # fully resident runs may reserve dormant slots
    if (m["expert_prefix_bytes"] != prefix or m["expert_slots_active"] != slots
            or m["expert_slots"] not in possible_slots):
        raise ValueError("benchmark slot placement differs from the supported LRU configuration")
    if stats["prefetches"] or stats["skipped"]:
        raise ValueError("benchmark used prefetch or MODEL_SKIP")
    if sum(stats[field] for field in ("hits", "slot_hits", "misses")) != n * len(layout.visits) * layout.top_k:
        raise ValueError("benchmark expert uses disagree with the scheduled decode applications")
    out = features(trace, layout, sample, prompt, slots, prefix)
    if isinstance(trace, NativeRoutes):
        names = {"hits": "prefix_hits", "slot_hits": "slot_hits", "misses": "misses", "read_bytes": "read_bytes"}
        if (stats["rounds"] != round(out["io"][1] * n) or any(
                stats[key] != round(n * sum(rate[feature + "_per_token"] for rate in out["formats"].values()))
                for key, feature in names.items())):
            raise ValueError("native route replay disagrees with observed decode expert counters")
    out.update(wall=number(m["decode_ms"], "decode_ms", 1e-9) / n, read=number(stats["read_ms"], "read_ms", 0) / n,
               read_mb=number(stats["read_bytes"], "read_bytes", 0, integer=True) / (1e6 * n),
               rounds=number(stats["rounds"], "rounds", 0, integer=True) / n, point=sample["benchmark"])
    if qualify:
        memory = number(m["memory_budget_bytes"], "native memory budget", 1, integer=True)
        if expert_budget > memory or number(m["weights_bytes"], "native core bytes", 1, integer=True) != layout.weight_bytes - layout.file_bytes:
            raise ValueError("benchmark memory budget or core byte count disagrees with the study")
        rss = m.get("peak_rss_bytes")
        out.update(memory=memory, expert_budget=expert_budget, plan=sample["plan"],
                   trace_row=(sample["language"], sample["row"]),
                   rss=number(rss, "native peak RSS", 1, integer=True) if rss is not None else None)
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


def load_trace(root, description, split):
    choices = (root / description["choices"]).read_bytes()
    report = json.loads((root / description["route"]).read_text(), object_pairs_hook=json_object)
    trace = Trace(report, choices)
    if trace.split != split:
        raise ValueError(f"{split} trace has the wrong split")
    if "rows" not in description:
        return trace, choices, None
    data = (root / description["rows"]).read_bytes()
    binding = report["trace_inputs"]
    if (binding["encoding"] != "native-rows-v1" or binding["choices_sha256"] != hashlib.sha256(choices).hexdigest()
            or binding["rows_sha256"] != hashlib.sha256(data).hexdigest()):
        raise ValueError(f"{split} trace inputs do not match the route report")
    rows = data.splitlines(keepends=True)
    if len(rows) != trace.rows:
        raise ValueError(f"{split} trace inputs have the wrong row count")
    for row in rows:
        ids = row.split()
        if (len(ids) != trace.T + 1 or ids[0] != str(trace.T).encode() or row != b" ".join(ids) + b"\n"
                or any(not token.isdigit() or (len(token) > 1 and token[0] == ord("0"))
                       or int(token) >= 1 << 32 for token in ids[1:])):
            raise ValueError(f"{split} trace inputs need native COUNT ID ... rows")
    return trace, choices, rows


def request(path, split, language, row):
    config = json.loads(path.read_text(), object_pairs_hook=json_object)
    trace, _, rows = load_trace(path.parent, config["traces"][split], split)
    if rows is None:
        raise ValueError(f"{split} needs rows from route --trace-ids")
    indices = trace.groups[language]
    if not 0 <= row < len(indices):
        raise ValueError(f"{split} {language} trace row out of range")
    return rows[indices[row]].decode("ascii").rstrip("\n")


class NativeRoutes:
    """Same row and visit geometry as the common cohort, backed by the compiled choices."""
    def __init__(self, trace):
        self.T, self.E, self.K = trace.T, trace.E, trace.K
        self.layers, self.visits, self.groups = trace.layers, trace.visits, trace.groups
        self.rows, self.benchmarks = {}, {}

    def choice(self, row, visit, t):
        if row not in self.rows:
            raise ValueError("missing native capture for a common cohort row")
        return self.rows[row][visit][t]


def load_native(root, plan, layout, traces, input_rows, prompt, workload):
    if not all(input_rows.values()):
        raise ValueError("native route captures require checked input rows for both splits")
    _, hashes, _ = capture_identity(root, plan)
    all_routes = {}
    for split, trace in traces.items():
        routes = NativeRoutes(trace)
        if (trace.layers, trace.E, trace.K) != (layout.visits, layout.experts, layout.top_k):
            raise ValueError("common cohort geometry disagrees with the retained MoE plan")
        for name in plan["native_traces"][split]:
            path = (root / name).resolve()
            capture = read_capture(path)
            scope = capture["scope"]
            language, row = scope["language"], scope["row"]
            if not isinstance(row, int) or isinstance(row, bool) or not 0 <= row < len(trace.groups[language]):
                raise ValueError("native capture row is outside the common cohort")
            index = trace.groups[language][row]
            choices, benchmark = decode_capture(capture, input_rows[split][index], layout, prompt,
                dict(plan=plan["id"], split=split, language=language, row=row), hashes, workload)
            if index in routes.rows and choices != routes.rows[index]:
                raise ValueError("native captures disagree on the same input row")
            routes.rows[index] = choices
            routes.benchmarks[path] = (language, row, benchmark)
        all_routes[split] = routes
    return all_routes


def study(path, *, include_frontier=False):
    config = json.loads(path.read_text(), object_pairs_hook=json_object)
    root = path.parent
    workload = config["workload"]
    if (workload["backend"], workload["prefetch"], workload["decay"], workload["skip"]) != ("neon", 0, 0, 0):
        raise ValueError("expected NEON with prefetch, LFU decay and skip disabled")
    prompt = number(workload["prompt_tokens"], "prompt_tokens", 1, integer=True)
    number(workload["threads"], "threads", 1, integer=True)
    traces, trace_data, trace_rows = {}, {}, {}
    for split in ("train", "valid"):
        traces[split], trace_data[split], trace_rows[split] = load_trace(root, config["traces"][split], split)
    train, valid = traces["train"], traces["valid"]
    if (train.model, train.layers, train.K, train.E, train.T) != (
            valid.model, valid.layers, valid.K, valid.E, valid.T):
        raise ValueError("fit and validation need comparable routing traces")
    if any(trace_rows.values()):
        if not all(trace_rows.values()):
            raise ValueError("supply native input rows for both trace splits")
        if set(trace_rows["train"]) & set(trace_rows["valid"]):
            raise ValueError("fit and validation repeat a native input row")
    elif trace_data["train"] == trace_data["valid"]:
        raise ValueError("fit and validation need distinct trace bytes or checked native rows")

    plans, cohort, shape, core_widths, report_paths = {}, None, None, None, set()
    native_routes = {}
    for p in config["plans"]:
        report_path = root / p["report"]
        key, record, report = load_report(report_path, panel_consensus=include_frontier)
        if key is None:
            raise ValueError(f"{p['report']} has no search cohort fingerprint for plan selection")
        schedule = root / p["schedule"]
        layout = MixedSchedule(schedule)
        core_file = root / p["weights"] if "weights" in p else schedule.with_name("weights.bin")
        expert_file = core_file.with_name(core_file.name + ".experts")
        if (core_file.stat().st_size != layout.weight_bytes - layout.file_bytes or
                expert_file.stat().st_size != layout.file_bytes):
            raise ValueError("retained payload sizes disagree with the schedule")
        if cohort is not None and (key != cohort or layout.shape != shape or report["bits"] != core_widths):
            raise ValueError("plans have different checkpoints, quality cohorts, expert shapes or core widths")
        cohort, shape = key, layout.shape
        core_widths = report["bits"]
        if (p["id"] in plans or record["weight_bytes"] != layout.weight_bytes or report["experts"] != layout.widths
                or report.get("expert_projection_version", 0) != layout.projection):
            raise ValueError("duplicate plan or schedule does not match the compile report")
        if include_frontier:
            canonical = report_path.resolve()
            if canonical in report_paths:
                raise ValueError("each qualified plan needs a distinct compile report")
            report_paths.add(canonical)
            record["reported_binary_sha256"] = digest(report["sha256"].get("binary"), "compiled binary")
            if file_identity(core_file)["sha256"] != record["payload_sha256"]:
                raise ValueError("retained core does not match the report's payload digest")
            expert_hash = report["sha256"].get("experts")
            if expert_hash is not None:
                record["expert_payload_sha256"] = digest(expert_hash, "expert payload")
                if file_identity(expert_file)["sha256"] != record["expert_payload_sha256"]:
                    raise ValueError("retained expert payload does not match the report's digest")
            record["expert_payload_identity"] = "sha256-checked" if expert_hash is not None else "length-only"
        plans[p["id"]] = layout, record, p["schedule"]
        if "native_traces" in p:
            native_routes[p["id"]] = load_native(root, p, layout, traces, trace_rows, prompt, workload)

    fit_samples, validation = config["fit"], config["validate"]
    used = [{(root / sample["benchmark"]).resolve() for sample in samples} for samples in (fit_samples, validation)]
    if not all(used) or used[0] & used[1]:
        raise ValueError("fit and validation need separate benchmark files")
    if include_frontier and tuple(map(len, used)) != (len(fit_samples), len(validation)):
        raise ValueError("a qualified fit or validation may use each benchmark file only once")

    rejected = []

    def rows(split, points):
        samples = []
        for p in points:
            try:
                native = native_routes.get(p["plan"])
                path = (root / p["benchmark"]).resolve()
                if native:
                    trace = native[split]
                    binding = trace.benchmarks.get(path)
                    if not binding or binding[:2] != (p["language"], p["row"]):
                        raise ValueError("native timing point must name a capture of the same plan, split and row")
                    data = binding[2]
                else:
                    data, trace = path.read_text(), traces[split]
                samples.append(measure(data, trace, plans[p["plan"]][0], p, prompt, include_frontier))
            except PrunedRouteError as error:
                if native:
                    raise ValueError("native capture selects a pruned expert") from error
                rejected.append({"split": split, "plan": p["plan"], "benchmark": p["benchmark"], "reason": str(error)})
        if not samples:
            raise ValueError(f"no compatible benchmark rows remain for {split}: {rejected[-1]['reason']}")
        return samples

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
    rss_cap = selection.get("max_peak_rss_bytes")
    if rss_cap is not None:
        if not include_frontier:
            raise ValueError("max_peak_rss_bytes requires --frontier")
        rss_cap = number(rss_cap, "observed peak RSS cap", 1, integer=True)
    if include_frontier:
        memories = {row["memory"] for row in fit_rows + validation_rows}
        if len(memories) != 1 or budget > next(iter(memories)):
            raise ValueError("qualification needs one observed native memory cap covering the requested expert budget")
        scope_rows = {(lang, row) for lang, indices in valid.groups.items() for row in range(len(indices))}
        compute_range = {bits: (min(row["compute"].get(bits, 0.) for row in fit_rows),
                                max(row["compute"].get(bits, 0.) for row in fit_rows))
                         for bits in model["ms_per_routed_expert_delta"]}
    candidates = []
    for identity, (layout, report, schedule) in plans.items():
        item = {"id": identity, "schedule": schedule, **report}
        candidates.append(item)
        try:
            route = native_routes[identity]["valid"] if identity in native_routes else valid
            item["routing_source"] = "native-capture" if identity in native_routes else "reference-approximation"
            if include_frontier and (prompt > 1 or native_routes) and identity not in native_routes:
                raise ValueError("a native capture is needed to verify the effective prefill block and route for this plan")
            if include_frontier:
                observations = [row for row in validation_rows if row["plan"] == identity and row["expert_budget"] == budget]
                measured = [row for row in observations if row["rss"] is not None]
                measured_rows = {row["trace_row"] for row in measured}
                item["observed_peak_rss"] = {"bytes": max((row["rss"] for row in measured), default=None),
                                             "heldout_rows_measured": len(measured_rows), "heldout_rows": len(scope_rows)}
                if rss_cap is not None:
                    if measured_rows != scope_rows:
                        raise ValueError("native peak RSS is missing for held-out rows at the requested expert budget")
                    peak = item["observed_peak_rss"]["bytes"]
                    if peak > rss_cap:
                        raise ValueError("observed native peak RSS exceeds the cap")
                    item["measurements"] = {"peak-rss-bytes": peak}
            quality = report["search_delta_ppl_pct"]
            if set(limits) != set(quality):
                raise ValueError("supply a search quality limit for each served domain")
            if layout.weight_bytes > cap or any(quality[name] > number(limit, f"{name} limit") for name, limit in limits.items()):
                raise ValueError("weight or search quality cap exceeded")
            slots, prefix = layout.placement(budget)
            samples = [features(route, layout, {"language": language, "row": row}, prompt, slots, prefix)
                       for language, indices in valid.groups.items() for row in range(len(indices))]
            predicted = [predict(model, row) for row in samples]
            if any(value > model["max_io_per_token"][key] for row in samples for key, value in zip(IO, row["io"])):
                raise ValueError("I/O demand exceeds the calibration range")
            if include_frontier and any(not lo <= row["compute"].get(bits, 0.) <= hi
                                        for row in samples for bits, (lo, hi) in compute_range.items()):
                raise ValueError("routed format mix exceeds the calibration range")
            item.update(predicted_ms_per_token=mean(p[0] for p in predicted), predicted_read_ms_per_token=mean(p[1] for p in predicted),
                        prefix_bytes=prefix, slots=slots)
            item["formats"] = {
                bits: {"widths": width_spec(bits), **{
                    key: sum(row["formats"].get(bits, {}).get(key, 0.) for row in samples) / len(samples)
                    for key in ("uses_per_token", "prefix_hits_per_token", "slot_hits_per_token", "misses_per_token",
                                "read_bytes_per_token")}}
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
    if eligible and base is None:
        reason = "baseline is outside the calibrated and feasible set"
    elif eligible:
        best = eligible[0]
        if worst_relative > tolerance:
            chosen, reason = base, "held-out error exceeds the configured tolerance"
        elif base["predicted_ms_per_token"] - best["predicted_ms_per_token"] <= 2 * bound:
            chosen, reason = base, "no gain above twice the largest held-out absolute error"
        else:
            chosen, reason = best, "lowest predicted cost within weight and quality caps"
    result = {"workload": workload, "shape": {"width": shape[0], "hidden": shape[1]}, "expert_budget_bytes": budget,
              "fit": model, "errors": {"fit": fit_error, "validation": valid_error, "validation_max_relative": worst_relative},
              "candidates": candidates, "rejected_benchmark_rows": rejected}
    if include_frontier:
        blocker, width_reports = None, []
        if (prompt > 1 or native_routes) and any(row["plan"] not in native_routes for row in fit_rows + validation_rows):
            blocker = "fit and held-out timing need matching native captures to verify the effective prefill block and route"
        elif base is None:
            blocker = "baseline is outside the calibrated and feasible set"
        elif worst_relative > tolerance:
            blocker = "held-out error exceeds the configured tolerance"
        elif not any(row["expert_budget"] == budget and row["plan"] == baseline for row in validation_rows):
            blocker = "no held-out baseline measurement at the requested expert budget"
        elif set(valid.groups) - {row["trace_row"][0] for row in validation_rows}:
            blocker = "held-out measurements do not cover the trace domains"
        else:
            metrics = ("peak-rss-bytes",) if rss_cap is not None else ()
            width_reports = frontier(eligible, metrics, latency_error=bound)
            if chosen["report"] not in width_reports and chosen is not base:
                chosen = next(p for p in eligible if p["report"] in width_reports)
        if blocker:
            chosen, reason = base, blocker
        result["search_frontier"] = {
            "status": "unqualified" if blocker else "qualified", "reason": blocker, "width_reports": width_reports,
            "baseline": baseline, "max_heldout_absolute_error_ms_per_token": bound,
            "observed_memory_budget_bytes": next(iter(memories)), "cost": "predicted decode time",
            "max_observed_peak_rss_bytes": rss_cap, "trace_domains": sorted(valid.groups),
            "trace_input_rows": "native-payload-and-request-checked" if native_routes and not blocker else
                                "sha256-checked" if all(trace_rows.values()) else "declared-by-study",
            "conditions": ["retained core digests, expert file lengths and native byte counters checked",
                           "expert payload digests verified when present in the compile reports",
                           "benchmark token IDs, host, backend and runtime controls attested by study"],
            "independent_full_gate_required": True,
        }
    return {**result, "selected": chosen["id"] if chosen else None,
            "selected_width_report": chosen["report"] if chosen else None, "selection_reason": reason}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("study", type=Path)
    command = parser.add_mutually_exclusive_group()
    command.add_argument("--frontier", action="store_true", help="screen on search panels with a held-out decode cost guard band")
    command.add_argument("--request", nargs=3, metavar=("SPLIT", "LANGUAGE", "ROW"),
                         help="print one exact native input from the study's route --trace-ids file")
    args = parser.parse_args()
    try:
        if args.request:
            split, language, row = args.request
            print(request(args.study, split, language, int(row)))
        else:
            print(json.dumps(study(args.study, include_frontier=args.frontier), indent=2, allow_nan=False))
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as error:
        parser.exit(1, f"expert_cost: {error}\n")


if __name__ == "__main__":
    main()
