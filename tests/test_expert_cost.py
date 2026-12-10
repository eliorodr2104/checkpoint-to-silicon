#!/usr/bin/env python3
"""Use synthetic counters for the fit and the public benchmark/trace shapes for plan selection."""
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from expert_cost import features, fit, measure, predict, request, study
from routing_locality import Trace
from simulate_tiers import EXPERT_PAGE, MixedSchedule, PrunedRouteError, compute_format, replay_mixed, ternary_matrices, width_spec


MIXED_34 = 256 | (4 << 5) | 3
TERNARY_GATE = 256 | (3 << 5) | 1  # ternary gate and up, 3-bit down
TERNARY_DOWN = 256 | (1 << 5) | 3  # 3-bit gate and up, ternary down


def check_fit():
    rows = []
    for widths, io in (({4: 2}, (0, 0, 0)), ({2: 2}, (0, 0, 0)), ({4: 2}, (.2, .5, 0)),
                       ({4: 2}, (.1, 1., 0)), ({2: 2}, (.3, 1., 1))):
        read = 2 * io[0] + .3 * io[1] + .7 * io[2]
        rows.append({"compute": widths, "io": io, "read": read, "wall": 8 - widths.get(2, 0) + .4 * read})
    model = fit(rows)
    heldout = {"compute": {2: 1, 4: 1}, "io": (.25, .6, .35)}
    wall, read = predict(model, heldout)
    expected_io = .5 + .18 + .245
    assert math.isclose(read, expected_io) and math.isclose(wall, 7 + .4 * expected_io)
    assert math.isclose(model["read_wall_fraction"], .4)
    try:
        fit(rows[:2] + [dict(rows[2], io=(1, 1, 0)), dict(rows[3], io=(2, 2, 0))])
    except ValueError as exc:
        assert "collinear" in str(exc)
    else:
        raise AssertionError("collinear read costs should be rejected")

    measured = [{"compute": {b: 2}, "io": (0, 0, 0), "wall": wall, "read": 0}
                for b, wall in ((2, 4), (4, 8), (MIXED_34, 7))]
    mixed_wall, mixed_read = predict(fit(measured), {"compute": {4: 1, MIXED_34: 1}, "io": (0, 0, 0)})
    assert math.isclose(mixed_wall, 7.5) and mixed_read == 0


def put(path, content):
    path.write_text(json.dumps(content))


def layout(root, name, widths, repeats=1, top_k=2, footer=None):
    directory = root / name
    directory.mkdir()
    pairs, extent_end = [], 0
    for b in widths:
        pairs.append(f"{{{extent_end if b else 0}, {b}}}")
        if b:
            extent_end += EXPERT_PAGE
    file_bytes = extent_end + (EXPERT_PAGE if footer == "trailing" else 0)
    dims = {"LAYERS": 1, "EXPERTS": 3, "EXPERTS_PER_TOKEN": top_k, "WIDTH": 64, "HIDDEN": 64,
            "EXPERT_SLOT_BYTES": EXPERT_PAGE * (2 if any(ternary_matrices(b) for b in widths) else 1),
            "EXPERT_FILE_BYTES": file_bytes, "EXPERT_COLLECTIONS": 1}
    if any(b < 2 or ternary_matrices(b) for b in widths):
        dims["EXPERT_LOW_WIDTHS"] = 1
    if any(b & 256 for b in widths):
        dims["EXPERT_PROJECTION_V1"] = 1
    if any(b & 256 and ternary_matrices(b) for b in widths):
        dims["EXPERT_PROJECTION_V2"] = 1
    if footer is not None:
        dims["EXPERT_LAYOUT_OFFSET"] = extent_end if footer == "trailing" else footer
    schedule = directory / "schedule.h"
    schedule.write_text("".join(f"#define MODEL_{k} {v}\n" for k, v in dims.items()) +
                        "#define OPERAND_BYTES 128\n"
                        "static const struct weight model_experts[MODEL_LAYERS][MODEL_EXPERTS] = {{" +
                        ", ".join(pairs) + "}};\n")
    (directory / "forward.h").write_text("static const struct run_entry model_run[MODEL_RUN] = {\n" +
                                         "    {0, 0, 0, 0, 0, 0, 0, NULL, 0},\n" * repeats + "};\n")
    for name, length in (("weights.bin", 128), ("weights.bin.experts", file_bytes)):
        with (directory / name).open("wb") as file:
            file.truncate(length)
    return schedule


def route(split, repeats=1):
    return {"model": "fixture", "split": split, "experts": 3, "experts_per_token": 2, "row_tokens": 4,
            "trace_layout": "application-row-token-rank", "application_layers": [0] * repeats,
            "languages": {name: {"tokens": 4, "layers": [{"layer": 0}]} for name in ("en", "it")}}


def check_replay(root):
    schedule = MixedSchedule(layout(root, "mixed", [1, 4, 3], repeats=2))
    # T1 is first on disk. A prefix covering the file still loads it into a slot on its first decode use;
    # the second visit and the later token reuse the stored layer's slot.
    data = bytes([1, 2, 0, 1, 0, 2, 1, 2] * 4)
    trace = Trace(route("train", repeats=2), data)
    rounds, result = replay_mixed(trace, schedule, "en", 0, 1, 2, 3 * 16_384)
    assert rounds == result["misses"][1] == 1
    assert result["slot_hits"][1] == 3 and result["read_bytes"][1] == 16_384
    assert sum(result["uses"].values()) == 12


def check_ternary_projected(root):
    # A ternary matrix in either position: T1 in the file (the share of the expert's elements decides its unpack
    # cost), 2-bit codes for the kernels, never a prefix hit, and the sidecar must say version 2.
    assert ternary_matrices(TERNARY_GATE) == 2 / 3 and ternary_matrices(TERNARY_DOWN) == 1 / 3
    assert ternary_matrices(1) == 1 and ternary_matrices(MIXED_34) == 0 and ternary_matrices(4) == 0
    assert compute_format(TERNARY_GATE) == 256 | (3 << 5) | 2 and compute_format(TERNARY_DOWN) == 256 | (2 << 5) | 3
    assert compute_format(1) == 2 and compute_format(256 | (2 << 5) | 1) == 2 and compute_format(MIXED_34) == MIXED_34
    assert width_spec(TERNARY_GATE) == {"gate": 1, "up": 1, "down": 3} and width_spec(TERNARY_DOWN) == {"gate": 3, "up": 3, "down": 1}
    path = layout(root, "ternary-projected", [TERNARY_GATE, TERNARY_DOWN, 4], top_k=1)
    schedule = MixedSchedule(path)
    assert schedule.projection == 2 and schedule.low and schedule.slot == 2 * EXPERT_PAGE
    route_report = dict(route("train"), experts_per_token=1)
    trace = Trace(route_report, bytes([0, 1, 2, 1, 0, 2, 2, 0]))
    sample = {"language": "en", "row": 0}
    rounds, counts = replay_mixed(trace, schedule, "en", 0, 1, 1, 3 * EXPERT_PAGE)
    assert not counts["prefix_hits"][TERNARY_GATE] and not counts["prefix_hits"][TERNARY_DOWN]
    assert counts["misses"][TERNARY_GATE] + counts["misses"][TERNARY_DOWN] and counts["prefix_hits"][4] == counts["uses"][4] > 0
    result = features(trace, schedule, sample, 1, 1, 3 * EXPERT_PAGE)
    assert set(result["compute"]) == {compute_format(b) for b in counts["uses"]}
    unpacked = (2 * counts["misses"][TERNARY_GATE] + counts["misses"][TERNARY_DOWN]) / 3
    assert abs(result["io"][2] - unpacked / (trace.T - 1)) < 1e-12 and unpacked > 0
    # A table that says version 2 without a ternary projection, or the reverse, is not a valid sidecar.
    text = path.read_text()
    for broken in (text.replace("#define MODEL_EXPERT_PROJECTION_V2 1\n", ""),
                   layout(root, "plain-projected", [MIXED_34, 4, 4], top_k=1).read_text() + "#define MODEL_EXPERT_PROJECTION_V2 1\n"):
        bad = root / "bad"
        bad.mkdir(exist_ok=True)
        (bad / "schedule.h").write_text(broken)
        for name in ("forward.h", "weights.bin", "weights.bin.experts"):
            (bad / name).write_bytes((root / "ternary-projected" / name).read_bytes())
        try:
            MixedSchedule(bad / "schedule.h")
        except ValueError:
            pass
        else:
            raise AssertionError("a mismatched projection version passed")


def check_pruned_projected(root):
    path = layout(root, "pruned-projected", [0, 3, MIXED_34], top_k=1, footer="trailing")
    schedule = MixedSchedule(path)
    assert schedule.table == [(0, 0, 0), (0, 3, EXPERT_PAGE), (EXPERT_PAGE, MIXED_34, EXPERT_PAGE)]
    assert schedule.file_bytes == 3 * EXPERT_PAGE and schedule.data_bytes == 2 * EXPERT_PAGE
    assert schedule.placement(5 * EXPERT_PAGE) == (2, 3 * EXPERT_PAGE)
    route_report = dict(route("train"), experts_per_token=1)
    data = bytes([1, 2, 2, 1, 1, 0, 2, 1])
    trace = Trace(route_report, data)
    sample = {"language": "en", "row": 0}
    result = features(trace, schedule, sample, 1, 1, 0)
    assert result["compute"] == {3: 1 / 3, MIXED_34: 2 / 3}
    assert result["formats"][MIXED_34]["read_bytes_per_token"] == EXPERT_PAGE / 3
    try:
        replay_mixed(trace, schedule, "it", 0, 1, 1, 0)
    except PrunedRouteError as exc:
        assert "it row 0 routes to P0 expert 0.0" in str(exc)
    else:
        raise AssertionError("a trace selecting P0 passed")
    padded = MixedSchedule(layout(root, "padding-record", [0, 3, MIXED_34], top_k=1, footer=7000))
    assert padded.data_bytes == padded.file_bytes == 2 * EXPERT_PAGE
    assert padded.table == schedule.table
    try:
        MixedSchedule(layout(root, "record-overexpert", [0, 3, MIXED_34], top_k=1, footer=128))
    except ValueError as exc:
        assert "outside extent padding" in str(exc)
    else:
        raise AssertionError("an identity record over live expert codes passed")

    record = {"prompt_tokens": 1, "decode_steps": 3, "reused_tokens": 0, "accepted_drafts": 0, "decode_ms": 3,
              "expert_budget_bytes": 5 * EXPERT_PAGE, "expert_prefix_bytes": 3 * EXPERT_PAGE,
              "memory_budget_bytes": 1 << 20, "weights_bytes": 128, "expert_slots": 2, "expert_slots_active": 2,
              "decode_experts": {"read_bytes": 0, "rounds": 0, "prefetches": 0, "skipped": 0,
                                 "read_ms": 0, "hits": 3, "slot_hits": 0, "misses": 0}}
    measured = measure("METRICS " + json.dumps(record), trace, schedule, {"benchmark": "fixture", "plan": "example", **sample}, 1, True)
    assert measured["io"] == [0, 0, 0] and measured["compute"] == result["compute"]


def quality(root, name, widths):
    teacher = {lang: {"nll_reference": 3, "nll": 3 + math.log1p(.02), "tokens": 6 * 511} for lang in ("en", "it")}
    scores = {lang: {"nll_reference": 3, "nll": 3 + math.log1p(.02), "delta_perplexity_pct": 2, "tokens": 18 * 511}
              for lang in teacher}
    config = {"languages": ["en", "it"], "architecture": "fixture", "quality": scores,
              "panels": {name: teacher for name in ("audit", "heldout", "second_test")},
              "sha256": {"checkpoint": ["1" * 64], "config.json": "2" * 64,
                         "payload": hashlib.sha256(bytes(128)).hexdigest(), "binary": "3" * 64},
              "search_cohort": {"version": 1, "ids_sha256": "a" * 64, "readout_mask_sha256": "b" * 64},
              "target": {"name": "fixture", "cpu": "test", "source": "probe", "p_cores": 1, "e_cores": 0,
                         "gpu_cores": 0, "memory": 1024},
              "vocabulary": {"tokens": 32, "readout_rows": 32},
              "weights_bytes": (root / name / "weights.bin.experts").stat().st_size + 128,
              "experts": [[width_spec(b) for b in widths]],
              "bits": {"head": 4}, "passed_quality_gate": name != "q2"}
    if any(b & 256 for b in widths):
        config["expert_projection_version"] = 2 if any(b & 256 and ternary_matrices(b) for b in widths) else 1
    put(root / f"{name}.json", config)


def bench(path, ms, rss=None):
    record = {"prompt_tokens": 1, "decode_steps": 3, "reused_tokens": 0, "accepted_drafts": 0, "decode_ms": ms * 3,
              "expert_budget_bytes": 3 * 16384, "expert_prefix_bytes": 3 * 16384,
              "memory_budget_bytes": 1048576, "weights_bytes": 128,
              "expert_slots": 0, "expert_slots_active": 0, "decode_experts": {"read_bytes": 0, "rounds": 0,
              "prefetches": 0, "skipped": 0, "read_ms": 0, "hits": 6, "slot_hits": 0, "misses": 0}}
    if rss is not None:
        record["peak_rss_bytes"] = rss
    path.write_text("METRICS " + json.dumps(record) + "\n")


def check_choice(root):
    plans = []
    for b in (2, 3, 4):
        name, widths = f"q{b}", [b] * 3
        layout(root, name, widths)
        quality(root, name, widths)
        plans.append({"id": name, "schedule": f"{name}/schedule.h", "report": f"{name}.json"})
    for name, widths in (("pruned", [0, 4, 4]), ("projected", [MIXED_34, 4, 4])):
        layout(root, name, widths)
        quality(root, name, widths)
        plans.append({"id": name, "schedule": f"{name}/schedule.h", "report": f"{name}.json"})
    description = {}
    for index, split in enumerate(("train", "valid")):
        put(root / f"{split}.json", route(split))
        (root / f"{split}.bin").write_bytes(bytes([index, 2, 0, 1, 0, 2, 1, 2] * 2))
        description[split] = {"route": f"{split}.json", "choices": f"{split}.bin"}
    samples = {}
    for key in ("fit", "validate"):
        samples[key] = []
        for b in (2, 4):
            name = f"{key}-{b}.log"
            bench(root / name, b)
            samples[key].append({"plan": f"q{b}", "language": "en", "row": 0, "benchmark": name})
            if key == "validate":
                name = f"{key}-{b}-it.log"
                bench(root / name, b)
                samples[key].append({"plan": f"q{b}", "language": "it", "row": 0, "benchmark": name})
    manifest = root / "study.json"
    put(manifest, {"workload": {"backend": "neon", "threads": 2, "prompt_tokens": 1,
                                "prefetch": 0, "decay": 0, "skip": 0}, "plans": plans,
                   "traces": description, **samples, "selection": {"baseline": "q4", "expert_budget_bytes": 3 * 16384,
                   "max_weight_bytes": 3 * 16384 + 128, "max_validation_relative_error": .1,
                   "max_search_ppl_pct": {"en": 5, "it": 5}}})
    report = study(manifest)
    assert report["selected"] == "q2" and report["errors"]["validation_max_relative"] < 1e-10
    assert "missing calibration" in report["candidates"][1]["excluded"]
    assert "routes to P0 expert" in report["candidates"][3]["excluded"]
    assert "missing calibration for compute format" in report["candidates"][4]["excluded"]
    qualified = study(manifest, include_frontier=True)
    shortlist = qualified["search_frontier"]
    assert shortlist["status"] == "qualified" and shortlist["independent_full_gate_required"]
    assert shortlist["width_reports"] == [str(root / "q2.json")]
    assert shortlist["observed_memory_budget_bytes"] == 1048576
    assert shortlist["trace_input_rows"] == "declared-by-study"

    original_config = json.loads(manifest.read_text())
    with_pruned_log = json.loads(manifest.read_text())
    record = json.loads((root / "validate-4.log").read_text()[8:])
    record.update(expert_prefix_bytes=EXPERT_PAGE, expert_slots=2, expert_slots_active=2)
    (root / "pruned-row.log").write_text("METRICS " + json.dumps(record) + "\n")
    with_pruned_log["validate"].append({"plan": "pruned", "language": "en", "row": 0, "benchmark": "pruned-row.log"})
    put(manifest, with_pruned_log)
    with_rejection = study(manifest, include_frontier=True)
    assert with_rejection["selected"] == qualified["selected"]
    rejected, = with_rejection["rejected_benchmark_rows"]
    assert rejected["benchmark"] == "pruned-row.log" and "P0 expert" in rejected["reason"]
    put(manifest, original_config)

    with_rows = json.loads(manifest.read_text())
    for i, split in enumerate(("train", "valid")):
        rows = f"4 {i} 2 3 4\n4 {i} 7 8 9\n".encode()
        (root / f"{split}.rows").write_bytes(rows)
        route_path = root / f"{split}.json"
        route_report = json.loads(route_path.read_text())
        route_report["trace_inputs"] = {
            "encoding": "native-rows-v1", "rows_sha256": hashlib.sha256(rows).hexdigest(),
            "choices_sha256": hashlib.sha256((root / f"{split}.bin").read_bytes()).hexdigest(),
        }
        put(route_path, route_report)
        with_rows["traces"][split]["rows"] = f"{split}.rows"
    put(manifest, with_rows)
    assert request(manifest, "valid", "it", 0) == "4 1 7 8 9"
    assert study(manifest, include_frontier=True)["search_frontier"]["trace_input_rows"] == "sha256-checked"
    (root / "valid.rows").write_bytes((root / "train.rows").read_bytes())
    try:
        request(manifest, "valid", "en", 0)
    except ValueError as exc:
        assert "do not match the route report" in str(exc)
    else:
        raise AssertionError("different request rows of the same size passed the route binding")
    put(manifest, original_config)

    constrained = json.loads(manifest.read_text())
    constrained["selection"]["max_peak_rss_bytes"] = 800_000
    put(manifest, constrained)
    incomplete = study(manifest, include_frontier=True)
    assert incomplete["selected"] is None and not incomplete["search_frontier"]["width_reports"]
    assert "peak RSS is missing" in incomplete["candidates"][0]["excluded"]
    for b in (2, 4):
        bench(root / f"validate-{b}.log", b, 900_000 if b == 2 else 600_000)
        bench(root / f"validate-{b}-it.log", b, 700_000)
    bounded = study(manifest, include_frontier=True)
    assert bounded["selected"] == "q4"
    assert bounded["search_frontier"]["width_reports"] == [str(root / "q4.json")]
    assert bounded["candidates"][0]["observed_peak_rss"] == {"bytes": 900000, "heldout_rows_measured": 2, "heldout_rows": 2}
    assert "exceeds the cap" in bounded["candidates"][0]["excluded"]
    put(manifest, original_config)

    changed = json.loads(manifest.read_text())
    changed["selection"]["baseline"] = "q3"
    put(manifest, changed)
    incomplete = study(manifest, include_frontier=True)
    assert incomplete["selected"] is None and not incomplete["search_frontier"]["width_reports"]
    assert "baseline" in incomplete["search_frontier"]["reason"]
    changed["selection"]["baseline"] = "q4"
    changed["validate"] = [sample for sample in changed["validate"] if sample["plan"] == "q2"]
    put(manifest, changed)
    incomplete = study(manifest, include_frontier=True)
    assert incomplete["selected"] == "q4" and not incomplete["search_frontier"]["width_reports"]
    assert "held-out baseline" in incomplete["search_frontier"]["reason"]
    put(manifest, original_config)

    payload = root / "q2" / "weights.bin"
    payload.write_bytes(b"1" + bytes(127))
    try:
        study(manifest, include_frontier=True)
    except ValueError as exc:
        assert "payload digest" in str(exc)
    else:
        raise AssertionError("a different payload of the same size qualified")
    payload.write_bytes(bytes(128))

    report_path = root / "q2.json"
    report = json.loads(report_path.read_text())
    experts = root / "q2" / "weights.bin.experts"
    retained = payload.with_name("weights.0.bin")
    payload.rename(retained)
    experts = experts.rename(retained.with_name(retained.name + ".experts"))
    retained_config = json.loads(manifest.read_text())
    retained_config["plans"][0]["weights"] = str(retained.relative_to(root))
    put(manifest, retained_config)
    report["sha256"]["experts"] = hashlib.sha256(experts.read_bytes()).hexdigest()
    put(report_path, report)
    identity = study(manifest, include_frontier=True)["candidates"][0]["expert_payload_identity"]
    assert identity == "sha256-checked"
    with experts.open("r+b") as changed_payload:
        changed_payload.write(b"1")
    try:
        study(manifest, include_frontier=True)
    except ValueError as exc:
        assert "expert payload" in str(exc)
    else:
        raise AssertionError("different expert payload of the same size qualified")
    with experts.open("r+b") as changed_payload:
        changed_payload.write(b"\0")

    bench(root / "validate-2.log", 10.)
    report = study(manifest)
    assert report["selected"] == "q4" and "held-out error" in report["selection_reason"]
    assert not study(manifest, include_frontier=True)["search_frontier"]["width_reports"]
    path = root / "q2.json"
    legacy = json.loads(path.read_text())
    del legacy["search_cohort"]
    put(path, legacy)
    try:
        study(manifest)
    except ValueError as exc:
        assert "has no search cohort fingerprint for plan selection" in str(exc)
    else:
        raise AssertionError("an uncertified report joined expert plan selection")


if __name__ == "__main__":
    check_fit()
    with tempfile.TemporaryDirectory(dir=Path.cwd(), prefix=".expert-cost-") as temp:
        root = Path(temp)
        check_replay(root)
        check_pruned_projected(root)
        check_ternary_projected(root)
        check_choice(root)
    print("expert cost: mixed replay, separate held-out fit and constrained format selection")
