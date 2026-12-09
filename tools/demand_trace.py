#!/usr/bin/env python3
"""Replay prior-token and prior-layer predictions against a native demand trace.

A hit on a later miss is an address prediction. No I/O is simulated or issued.
KV counts describe logical positions and tiles in the anonymous cache.
"""
import argparse
import hashlib
import json
from pathlib import Path
import math
from statistics import median
import struct

MAX_INPUT = 16 << 20


def require(ok, message):
    if not ok:
        raise ValueError(message)


def stats(ticks, ms):
    ordered = sorted(ticks)
    if not ordered:
        return None
    return dict(n=len(ordered), p50=median(ordered) * ms, p95=ordered[math.ceil(.95 * len(ordered)) - 1] * ms)


def ratio(num, den):
    return num / den if den else None


def load(path, ids):
    with path.open("rb") as file:
        raw = file.read(MAX_INPUT + 1)
    require(len(raw) <= MAX_INPUT, "trace exceeds parser cap")
    frames = [json.loads(row) for row in raw.splitlines()]
    require(len(frames) >= 3, "missing trace frames")
    h, *body, end = frames
    require(h["kind"] == "header" and h["schema"] == "c2si-demand-v1", "unknown trace format")
    require(end["kind"] == "end" and end["complete"] is True, "trace was not sealed")
    first, steps, width = h["prompt_tokens"], h["decode_tokens"], h["kv_tile_rows"]
    require(first > 0 and 1 <= steps <= 16 and width == 16 and h["ticks_numer"] > 0 and h["ticks_denom"] > 0,
            "invalid trace dimensions or clock")
    if ids:
        count, *words = map(int, ids.read_text().split())
        require(count == len(words) == first + steps, "request length differs from trace")
        require(hashlib.sha256(struct.pack(f"<{count}I", *words)).hexdigest() == h["input_sha256"], "request IDs differ from trace")
    expert = [r for r in body if r["kind"] == "expert"]
    kv = [r for r in body if r["kind"] == "kv"]
    require(len(expert) == end["expert_visits"] and len(kv) == end["kv_visits"] and len(expert) + len(kv) == len(body),
            "trace frame totals disagree")
    for rows in (expert, kv):
        visits = set()
        for row in rows:
            key = row["position"], row["plan"]
            require(first <= key[0] < first + steps and key not in visits, "duplicate or out-of-range visit")
            visits.add(key)
    require(all(any(r["position"] == p for r in expert) for p in range(first, first + steps)), "missing expert decode step")
    return h, expert, kv, hashlib.sha256(raw).hexdigest()


def expert_groups(rows, ms):
    counts, leads, wait, queued, service, unpack, late = {}, [], [], [], [], [], []
    cold_bytes, late_bytes = 0, 0
    for v in rows:
        enter, route, exit = (v[k] for k in ("enter", "route", "exit"))
        require(0 < enter <= route <= exit and (not v["mixer_enter"] or v["mixer_enter"] <= enter), "invalid router timeline")
        seen = set()
        for e in v["experts"]:
            source, ident = e["source"], e["id"]
            require(ident not in seen and e["bytes"] > 0 and source in ("prefix", "slot_ready", "slot_busy", "miss"),
                    "invalid expert entry")
            seen.add(ident)
            issue, eligible, consume = (e[k] for k in ("issue", "eligible", "consume"))
            require(route <= issue <= eligible <= consume <= exit, "invalid expert consumption timeline")
            counts[source] = counts.get(source, 0) + 1
            if source == "miss":
                submit, start, end, ready = (e[k] for k in ("submit", "read_start", "read_end", "ready"))
                require(issue <= submit <= start <= end <= ready <= consume, "invalid read timeline")
                cold_bytes += e["bytes"]
                queued.append(start - submit)
                service.append(end - start)
                unpack.append(ready - end)
                if ready > eligible:
                    late.append(ready - eligible)
                    late_bytes += e["bytes"]
            else:
                require(not any(e[k] for k in ("submit", "read_start", "read_end", "ready")), "resident entry has a new read")
            a, b = e["wait_start"], e["wait_end"]
            if a or b:
                require(eligible <= a <= b <= consume, "invalid expert wait timeline")
                wait.append(b - a)
            leads.append(eligible - route)
    return dict(classifications=counts, demand_read_bytes=cold_bytes,
                late_demand_read_bytes=late_bytes, readiness_shortfall_at_first_eligibility_ms=stats(late, ms),
                route_to_first_eligibility_ms=stats(leads, ms), queue_ms=stats(queued, ms),
                pread_ms=stats(service, ms), post_read_to_slot_ready_ms=stats(unpack, ms),
                blocked_wait_ms=stats(wait, ms), blocked_wait_total_ms=sum(wait) * ms)


def expert_predict(rows, ms, same_token, experts=None):
    prior = {}
    predicted = observed = matches = available_for_read = covered = 0
    miss_bytes, matching_late_bytes, coverable_late_bytes = 0, 0, 0
    lead, before_mixer, before_route, missed_lead = [], [], [], []
    uniform_matches = 0.0
    for v in sorted(rows, key=lambda row: (row["position"], row["enter"])):
        key = v["position"] if same_token else v["plan"]
        old = prior.get(key)
        prior[key] = v
        if not old or (not same_token and (v["position"] != old["position"] + 1 or v["layer"] != old["layer"])):
            continue
        ready = old["route"]
        require(ready < v["enter"], "prediction is not causal")
        guesses = {e["id"] for e in old["experts"]}
        predicted += len(guesses)
        observed += len(v["experts"])
        if experts:
            uniform_matches += len(guesses) * len(v["experts"]) / experts
        before_route.append(v["route"] - ready)
        if v["mixer_enter"]:
            before_mixer.append(v["mixer_enter"] - ready)
        for e in v["experts"]:
            miss = e["source"] == "miss"
            if miss:
                miss_bytes += e["bytes"]
            if e["id"] in guesses:
                matches += 1
                room = e["eligible"] - ready
                lead.append(room)
                if miss:
                    available_for_read += e["bytes"]
                    missed_lead.append(room)
                    late = e["ready"] > e["eligible"]
                    if late:
                        matching_late_bytes += e["bytes"]
                    if e["ready"] - e["submit"] <= room:
                        covered += e["bytes"]
                        if late:
                            coverable_late_bytes += e["bytes"]
    return dict(predicted=predicted, observed=observed, matches=matches,
                precision=ratio(matches, predicted), recall=ratio(matches, observed),
                uniform_expected_matches=uniform_matches if experts else None,
                uniform_expected_precision=ratio(uniform_matches, predicted) if experts else None,
                observed_demand_read_bytes=miss_bytes, matching_demand_read_bytes=available_for_read,
                matching_bytes_with_observed_read_time_within_lead=covered,
                matching_late_demand_read_bytes=matching_late_bytes,
                matching_late_bytes_with_observed_read_time_within_lead=coverable_late_bytes,
                lead_before_mixer_ms=stats(before_mixer, ms), lead_before_route_ms=stats(before_route, ms),
                lead_to_first_expert_eligibility_ms=stats(lead, ms), matched_miss_lead_ms=stats(missed_lead, ms))


def selected(v, tile_rows):
    end = v["position"] + 1
    group, budget = v["group"], v["budget"]
    require(0 < v["enter"] <= v["mask_ready"] <= v["consume"] and 0 < group <= budget, "invalid KV timing or geometry")
    tail = set(range(end // group * group, end))
    if v["dense"]:
        require(not v["tiles"] and end // group <= budget // group, "invalid dense mask")
        return set(range(end)), set(range(end))
    work, used = set(), set()
    for tile, mask in v["tiles"]:
        require(0 <= tile <= v["position"] // tile_rows and 0 < mask < 1 << tile_rows and tile not in used, "invalid KV tile")
        used.add(tile)
        work.update(tile_rows * tile + bit for bit in range(tile_rows) if mask >> bit & 1)
    require(max(work, default=end) < end and tail <= work and
            len(work) == min(end // group, budget // group) * group + len(tail) and
            all(set(range(i // group * group, (i // group + 1) * group)) <= work for i in work - tail),
            "mask is not a set of causal whole groups plus the tail")
    return work, tail


def kv_predict(rows, ms, tile_rows, row_bytes):
    prior = {}
    predicted = observed = matches = 0
    known_count, seen_count, new_position_count = 0, 0, 0
    predicted_tiles = observed_tiles = matched_tiles = 0
    uniform_matches = 0.0
    mask_lead, lead = [], []
    for v in sorted(rows, key=lambda row: (row["position"], row["enter"])):
        actual, known = selected(v, tile_rows)
        old = prior.get(v["state"])
        prior[v["state"]] = (v, actual)
        known_count += len(known)
        seen_count += len(actual)
        new_position_count += v["position"] in actual
        mask_lead.append(v["consume"] - v["mask_ready"])
        if not old or v["dense"] or old[0]["position"] + 1 != v["position"]:
            continue
        ready = old[0]["mask_ready"]
        require(ready < v["enter"], "KV prediction is not causal")
        guesses, wanted = old[1] - known, actual - known - {v["position"]}
        hits = guesses & wanted
        predicted += len(guesses)
        observed += len(wanted)
        matches += len(hits)
        # Conditional null: resample the current complete groups uniformly. Each historical candidate in a
        # complete group is selected with min(groups, budget/group)/groups, regardless of earlier masks.
        groups = (v["position"] + 1) // v["group"]
        uniform_matches += len(guesses) * min(groups, v["budget"] // v["group"]) / groups
        # A logical tile is contacted even when it contains only one selected row.
        known_tiles = {p // tile_rows for p in known}
        guesses_tiles = {p // tile_rows for p in guesses} - known_tiles
        wanted_tiles = {p // tile_rows for p in wanted} - known_tiles
        predicted_tiles += len(guesses_tiles)
        observed_tiles += len(wanted_tiles)
        matched_tiles += len(guesses_tiles & wanted_tiles)
        if hits:
            lead.append(v["consume"] - ready)
    return dict(known_positions_before_index=known_count, selected_positions=seen_count,
                selected_newly_written_positions=new_position_count,
                optional_positions=dict(predicted=predicted, observed=observed, matches=matches,
                                        precision=ratio(matches, predicted), recall=ratio(matches, observed),
                                        uniform_expected_matches=uniform_matches,
                                        uniform_expected_precision=ratio(uniform_matches, predicted)),
                optional_tiles=dict(predicted=predicted_tiles, observed=observed_tiles, matches=matched_tiles,
                                    precision=ratio(matched_tiles, predicted_tiles), recall=ratio(matched_tiles, observed_tiles)),
                optional_matched_logical_bytes=matches * row_bytes,
                prior_mask_to_current_dispatch_ms=stats(lead, ms), mask_ready_to_dispatch_ms=stats(mask_lead, ms),
                runtime_kv_file_reads=0)


def early_router(rows, ms, experts=None):
    """Evaluate the actual successor router on an earlier activation, including the cost of computing it."""
    ordered = sorted(rows, key=lambda x: (x["position"], x["enter"]))
    predicted = hits = cold = used = late = within_lead = 0
    before_bytes = useful_bytes = unmatched_bytes = 0
    times, leads = [], []
    for i, current in enumerate(ordered):
        probe = current.get("early_router")
        if probe is None:
            continue
        require(i + 1 < len(ordered), "missing early router target")
        target = ordered[i + 1]
        start, end = probe["start"], probe["end"]
        require(current["position"] == target["position"] and target["plan"] == probe["plan"] and
                current["route"] <= start <= end <= current["exit"] <= target["enter"],
                "early router does not precede its target")
        actual = {entry["id"]: entry for entry in target["experts"]}
        candidates = probe["candidates"]
        require(len(candidates) == len(actual) == len({e for e, _ in candidates}), "invalid early router top-k")
        times.append(end - start)
        for e, n in candidates:
            require(type(e) is int and e >= 0 and (experts is None or e < experts) and
                    type(n) is int and n >= 0, "invalid early router candidate")
            predicted += 1
            hit = actual.get(e)
            hits += hit is not None
            if not n:
                continue
            cold += 1
            before_bytes += n
            if hit is None:
                unmatched_bytes += n
            elif hit["source"] == "miss":
                require(n == hit["bytes"], "expert span changed between probe and demand")
                used += 1
                useful_bytes += n
                lead = hit["eligible"] - end
                leads.append(lead)
                if hit["ready"] > hit["eligible"]:
                    late += 1
                    within_lead += hit["ready"] - hit["submit"] <= lead
    if not times:
        return None
    return dict(visits=len(times), predicted=predicted, hits=hits, precision=ratio(hits, predicted),
                cold_candidates=cold, matched_demand_misses=used, cold_candidate_bytes=before_bytes,
                matched_miss_bytes=useful_bytes, unused_candidate_bytes=unmatched_bytes,
                matched_late_misses=late, late_misses_with_service_within_lead=within_lead,
                router_ms=stats(times, ms), lead_after_router_ms=stats(leads, ms))


def replay(path, row_bytes, ids=None, experts=None):
    h, expert, kv, sha = load(path, ids)
    if experts is not None:
        require(experts > 0 and all(0 <= e["id"] < experts for v in expert for e in v["experts"]),
                "expert pool differs from trace")
    ms = h["ticks_numer"] / h["ticks_denom"] / 1e6
    return dict(schema="c2si-demand-replay-v1", trace_sha256=sha, header=h, kv_row_bytes=row_bytes,
                expert_observed=expert_groups(expert, ms),
                previous_token_expert=expert_predict(expert, ms, same_token=False, experts=experts),
                previous_layer_expert=expert_predict(expert, ms, same_token=True, experts=experts),
                early_router=early_router(expert, ms, experts),
                previous_token_kv=kv_predict(kv, ms, h["kv_tile_rows"], row_bytes),
                scope=["Predictions replay observed results. They issued no reads.",
                       "Expert matching bytes refer to demand misses in the observed run, regardless of earlier slot residency.",
                       "Misses are late if the slot becomes ready after the first gate eligibility, even if other experts hide the wait.",
                       "Read availability compares baseline service with lead alone. It does not account for interference or eviction.",
                       "KV prediction counts earlier positions. Tiles already needed by the known tail are excluded from optional tile counts.",
                       "KV tiles are logical mask tiles. They have no filesystem backing in this runtime."])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--ids", type=Path)
    parser.add_argument("--experts", type=int, help="eligible experts per layer for a uniform top-k null")
    parser.add_argument("--kv-row-bytes", type=int, required=True, help="bytes per position for both KV planes at one layer")
    args = parser.parse_args()
    if args.kv_row_bytes < 1:
        parser.error("--kv-row-bytes must be positive")
    try:
        print(json.dumps(replay(args.trace, args.kv_row_bytes, args.ids, args.experts), allow_nan=False, indent=2))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))
