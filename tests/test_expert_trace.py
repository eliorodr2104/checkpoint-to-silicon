#!/usr/bin/env python3
"""Check that each retained plan supplies its own routes on the shared train/valid requests."""
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from expert_cost import study
from expert_trace import END_PREFILL, FRAME, VERSION, read_routes, request_digest
from simulate_tiers import EXPERT_PAGE, MixedSchedule
from test_expert_cost import layout, put, quality, route


def encoded(ids, *, prefill=2, decode_plan=5):
    raw = b"C2ROUTE1" + struct.pack("<II", 4, 2) + request_digest(ids)
    raw += FRAME.pack(5, 0, prefill, 2) + bytes((1, 2)) * prefill
    raw += FRAME.pack(*END_PREFILL)
    raw += (FRAME.pack(decode_plan, 0, 1, 2) + bytes((1, 2))) * 2
    return raw


def measurement(layout, tokens, cost):
    budget = 4 * EXPERT_PAGE
    slots, prefix = layout.placement(budget)
    return dict(prompt_tokens=2, decode_steps=2, reused_tokens=0, accepted_drafts=0, decode_ms=2 * cost,
                memory_budget_bytes=1048576, weights_bytes=128, peak_rss_bytes=512000,
                expert_budget_bytes=budget, expert_prefix_bytes=prefix, expert_slots=slots, expert_slots_active=slots,
                decode_experts=dict(read_bytes=0, rounds=0, prefetches=0, skipped=0, read_ms=0, hits=tokens, slot_hits=0, misses=0))


def throws(call, phrase):
    try:
        call()
    except ValueError as exc:
        assert phrase in str(exc), exc
    else:
        raise AssertionError(f"expected rejection containing {phrase}")


def check_study(root):
    workload = dict(backend="neon", threads=2, prompt_tokens=2, prefetch=0, decay=0, skip=0)
    plans = []
    hashes = {"weights": "a" * 64, "binary": "b" * 64, "experts": "c" * 64, "schedule": "d" * 64, "forward": "e" * 64}
    for name, widths in (("base", [4, 4, 4]), ("pruned", [0, 2, 2])):
        layout(root, name, widths)
        quality(root, name, widths)
        plans.append(dict(id=name, schedule=f"{name}/schedule.h", report=f"{name}.json",
                          native_traces=dict(train=[], valid=[])))
    traces, fit, validate = {}, [], []
    for split, first in (("train", 11), ("valid", 21)):
        rows = [f"4 {first + i} 12 13 14\n".encode() for i in range(2)]
        choices = bytes((0, 2)) * 8  # shared FP trace chooses P0 for the pruned plan
        trace_report = route(split)
        trace_report["trace_inputs"] = dict(encoding="native-rows-v1", choices_sha256=hashlib.sha256(choices).hexdigest(),
                                            rows_sha256=hashlib.sha256(b"".join(rows)).hexdigest())
        put(root / f"{split}.json", trace_report)
        (root / f"{split}.choices").write_bytes(choices)
        (root / f"{split}.rows").write_bytes(b"".join(rows))
        traces[split] = dict(route=f"{split}.json", choices=f"{split}.choices", rows=f"{split}.rows")
        for plan, cost in zip(plans, (8, 4)):
            physical = MixedSchedule(root / plan["schedule"])
            for index, lang in enumerate(("en", "it")):
                scope = dict(plan=plan["id"], split=split, language=lang, row=0)
                data = encoded(rows[index])
                file = f"{plan['id']}-{split}-{lang}.json"
                observed = measurement(physical, 4, cost)
                envelope = dict(version=VERSION, scope=scope, artifact_sha256=hashes, request_sha256=request_digest(rows[index]).hex(),
                                threads=2, trace=data.hex(), trace_sha256=hashlib.sha256(data).hexdigest(), benchmark=observed)
                put(root / file, envelope)
                plan["native_traces"][split].append(file)
                target = fit if split == "train" else validate
                target.append(dict(plan=plan["id"], language=lang, row=0, benchmark=file))
    manifest = root / "study.json"
    config = dict(workload=workload, plans=plans, traces=traces, fit=fit, validate=validate,
                  selection=dict(expert_budget_bytes=4 * EXPERT_PAGE, max_weight_bytes=4 * EXPERT_PAGE,
                                 baseline="base", max_validation_relative_error=.1, max_search_ppl_pct={"en": 5, "it": 5}))
    put(manifest, config)
    with patch("expert_cost.capture_identity", return_value=(None, hashes, None)):
        verdict = study(manifest, include_frontier=True)
        assert verdict["selected"] == "pruned"
        assert verdict["search_frontier"]["trace_input_rows"] == "native-payload-and-request-checked"
        path = root / validate[-1]["benchmark"]
        record = json.loads(path.read_text())
        put(path, dict(record, request_sha256="0" * 64))
        throws(lambda: study(manifest, include_frontier=True), "does not match the plan, split, or request")
        put(path, dict(record, artifact_sha256=dict(hashes, experts="0" * 64)))
        throws(lambda: study(manifest, include_frontier=True), "does not match the plan, split, or request")
        altered = dict(record["benchmark"], experimental_route_trace=True)
        put(path, dict(record, benchmark=altered))
        throws(lambda: study(manifest, include_frontier=True), "cannot be used as timing evidence")
        put(path, record)
        pair = validate[-1]["benchmark"], validate[-2]["benchmark"]
        validate[-1]["benchmark"], validate[-2]["benchmark"] = pair[::-1]
        put(manifest, config)
        throws(lambda: study(manifest, include_frontier=True), "capture of the same plan, split and row")
        validate[-1]["benchmark"], validate[-2]["benchmark"] = pair

    # Legacy reports stay readable at a multi-token prompt; they cannot qualify unknown prefill grouping.
    for plan in plans:
        plan.pop("native_traces")
    for point in fit + validate:
        file = root / point["benchmark"]
        value = json.loads(file.read_text())["benchmark"]
        point["benchmark"] = file.with_suffix(".log").name
        file.with_suffix(".log").write_text("METRICS " + json.dumps(value) + "\n")
    put(manifest, config)
    assert study(manifest, include_frontier=True)["search_frontier"]["status"] == "unqualified"

    ids = b"4 11 12 13 14\n"
    physical = MixedSchedule(root / plans[1]["schedule"])
    assert read_routes(encoded(ids), ids, physical, 2) == [[bytes((1, 2))] * 4]
    throws(lambda: read_routes(encoded(ids), b"4 9 12 13 14\n", physical, 2), "wrong row identity")
    throws(lambda: read_routes(encoded(ids, prefill=1), ids, physical, 2), "one effective prefill block")
    throws(lambda: read_routes(encoded(ids, decode_plan=7), ids, physical, 2), "retained visit order")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
        check_study(Path(temporary))
    print("native expert routes: plan/split/input binding, P0 replay, effective blocks and timing isolation pass")
