"""Reduce native METRICS at the same boundaries as runtime/native.c."""

import itertools
import math
from collections import Counter


def backend(m, requested=None):
    mode = requested or m.get("metal_requested_backend")
    if m.get("metal_fallback_reason"):
        return "fallback: " + m["metal_fallback_reason"]
    executed = m.get("metal_executed_backend")
    if mode in ("gpu", "split", "hybrid") or executed in ("gpu", "split", "hybrid"):
        if not m.get("metal_available"):
            return "unsupported"
        if mode != executed or m.get("metal_requested_backend") != mode:
            return "backend mismatch"
        if min(m.get("metal_dispatches", 0), m.get("metal_commands", 0)) <= 0:
            return "zero dispatch"
        operations = (
            "residual",
            "message",
            "bf16",
            "conv",
            "expert",
            "qk",
            "message_full",
            "attention",
            "shared",
            "hyper",
        )
        mask = m.get("metal_requested_mask", 0)
        if any(
            mask & (1 << i) and not m.get("metal_op_coverage", {}).get(k) for i, k in enumerate(operations)
        ):
            return "partial coverage"
        if (
            m.get("metal_requested_mask") != m.get("metal_executed_mask")
            or any(m.get("metal_op_fallbacks", {}).values())
            or not any(m.get("metal_op_coverage", {}).values())
        ):
            return "partial coverage"
    return None


def ratio(a, b):
    return a / b if b > 0 else None


def experts(counts, n):
    if not counts:
        return "NOT_APPLICABLE"
    hits = counts["hits"] + counts["slot_hits"]
    return dict(
        **counts,
        hit_fraction=ratio(hits, hits + counts["misses"]),
        explicit_runtime_io_bytes_per_token=ratio(counts.get("read_bytes", 0), n),
        wait_ms_per_token=ratio(counts.get("wait_ms", 0), n),
    )


def distribution(values):
    seq = sorted(values)
    n = len(seq)
    if not n:
        return {"n": 0}
    return dict(
        n=n,
        mean=sum(seq) / n,
        minimum=seq[0],
        maximum=seq[-1],
        **{
            f"p{q}": seq[math.ceil(q * n / 100) - 1]
            for q, minimum in ((50, 10), (95, 100), (99, 1000))
            if n >= minimum
        },
    )


def summarize(requests, forced=False):
    pre, dec = [], []
    ttft, intervals, durations = [], [], []
    totals = [Counter(), Counter()]
    runtime_io = Counter()
    peak = {}
    memory = (
        "peak_rss_bytes",
        "rss_bytes",
        "footprint_bytes",
        "compressed_bytes",
        "memory_bytes",
        "memory_budget_bytes",
        "weights_bytes",
        "kv_capacity_bytes",
        "expert_budget_bytes",
        "expert_slot_bytes",
        "expert_slots",
        "memory_pressure",
        "expert_prefix_bytes",
    )
    for r in requests:
        m = r["metrics"]
        fresh = m["prompt_tokens"] - m["reused_tokens"]
        decoded = r["continuation"] if forced else len(r["tokens"]) - 1
        pre.append((fresh, m["prefill_ms"]))
        dec.append((decoded, m["decode_ms"]))
        for counts, key in zip(totals, ("prefill_experts", "decode_experts")):
            counts.update(m.get(key, {}))
        for key in (
            "ple_read_bytes",
            "ple_read_ms",
            "ple_decode_wait_ms",
            "decode_steps",
            "accepted_drafts",
            "mtp_proposed",
        ):
            if key in m:
                runtime_io[key] += m[key]
        for key in ("read_bytes", "write_bytes", "read_ms", "write_ms"):
            if key in m.get("kv_spill", {}):
                runtime_io["kv_spill_" + key] += m["kv_spill"][key]
        for key in memory:
            if key in m:
                peak[key] = max(m[key], peak.get(key, 0))
        stamps = r["token_ns"]
        if stamps:
            ttft.append((stamps[0] - r["submitted_ns"]) / 1e6)
            intervals.extend((b - a) / 1e6 for a, b in itertools.pairwise(stamps))
        durations.append((r["finished_ns"] - r["submitted_ns"]) / 1e6)

    def rate(points):
        n = sum(i for i, _ in points)
        return ratio(1000 * n, sum(t for i, t in points if i)) if n else None

    return {
        "prefill_tokens_s": rate(pre),
        "decode_tokens_s": rate(dec),
        "decoded_tokens": sum(n for n, _ in dec),
        "decode_rates": distribution([1000 * n / t for n, t in dec if n and t > 0]),
        "ttft_ms": distribution(ttft),
        "inter_token_ms": distribution(intervals),
        "request_ms": distribution(durations),
        "peak": peak,
        "runtime_counters": dict(runtime_io),
        "prefill_experts": experts(totals[0], sum(n for n, _ in pre)),
        "decode_experts": experts(totals[1], sum(n for n, _ in dec)),
    }


def energy(raw, prefill, emitted, decoded):
    if not raw or not raw.get("seconds") or raw.get("status") != 0:
        return {}

    def joules(row, channel):
        if not row or row.get("status") != 0:
            return None
        if channel == "process":
            return (row.get("pid") or {}).get("joules")
        if channel != "gpu" and not row.get("pmgr_live"):
            return None
        return row["joules"].get(channel)

    result = {}
    for channel in ("process", "cpu", "gpu", "ane", "dram"):
        j = joules(raw, channel)
        if j and j > 0:
            baseline = joules(prefill, channel)
            result[channel] = {
                "joules": j,
                "watts": j / raw["seconds"],
                "mj_per_output": ratio(1000 * j, emitted),
                "decode_mj_per_token": ratio(1000 * (j - baseline), decoded)
                if baseline and 0 < baseline < j
                else None,
            }
    return result
