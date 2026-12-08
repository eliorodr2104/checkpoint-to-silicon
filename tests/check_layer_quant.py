#!/usr/bin/env python3
"""Verify fragment-backed calibration against eager packed codes and complete-row carries."""

import argparse
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

from check_layer_ple import digest, extract, layout_for, run


IDS = b"8 19 7 11 1 4 19 11 23\n8 1 4 11 7 19 23 37 9\n8 23 7 83 11 19 7 1 23\n"


def pinned(path):
    return f"{digest(path)}:{path}"


def measure(record):
    return {key: record[key] for key in ("codes_file_bytes", "codes_allocated_bytes", "process_peak_rss_bytes")}


def test(cli, peer, source, scratch):
    plan = scratch / "widths.json"
    widths = json.loads(run([peer, "plan", source]))
    assert {2, 3, 4} <= set(widths["bits"].values())
    widths["experts"][0][0] = 2
    widths["experts"][1][1] = 3
    plan.write_text(json.dumps(widths))
    oracle = scratch / "eager"
    oracle.mkdir()
    eager = json.loads(run([peer, "calibration", source, plan, oracle], row=IDS))
    baseline_codes = (oracle / "codes.bin").read_bytes()
    spans = {entry["matrix"]: entry for entry in eager["codes"]}
    assert (oracle / "baseline-embed.f32").read_bytes() != (oracle / "embed.f32").read_bytes()

    layout = scratch / "layout"
    manifest, shards = layout_for(source, layout)
    bundle, ple_receipt = scratch / "tables.ple", scratch / "tables.json"
    export = [cli, "export-ple", layout, manifest]
    deps = run([*export, "--deps"])
    events = run([*export, source, bundle], row=deps).splitlines(keepends=True)
    assert json.loads(events[-1])["event"] == "bundle"
    ple_receipt.write_bytes(events[-1])
    ple = ["--ple-bundle", digest(ple_receipt), ple_receipt, bundle]
    bindings = {}
    for stage in ("embed", 0, 1, 2, 3):
        dep = [cli, "apply-layer", layout, manifest, str(stage), "--deps"]
        if stage == 1: dep.append("--ple-bundle")
        pieces = scratch / f"part-{stage}"
        pieces.mkdir()
        bindings[stage] = extract(cli, source, shards, run(dep), pieces)
    assert not list(layout.glob("*.safetensors"))

    def stage_cmd(layer, previous, output):
        return [cli, "quantize-layer", layout, manifest, str(layer), "--bits", pinned(plan), previous, output,
                "--memory", "1", *(ple if layer == 1 else []), *bindings[layer]]

    previous = "-"
    measurements = []
    emitted = set()
    for stage in ("embed", 0, 1, 2, 3):
        package = scratch / f"q-{stage}"
        result = run(stage_cmd(stage, previous, package), row=IDS)
        assert result == (package / "receipt.json").read_bytes()
        receipt = json.loads(result)
        assert receipt["kind"] == "packed-calibration" and receipt["rows"] == 3 and receipt["tokens"] == 8
        assert receipt["weighting"] == 2 and receipt["prior"] == 64
        assert receipt["manifest_sha256"] == manifest and receipt["widths_sha256"] == digest(plan)
        code = package / "codes.bin"
        data = code.read_bytes()
        assert len(data) == receipt["codes_file_bytes"] and code.stat().st_blocks * 512 == receipt["codes_allocated_bytes"]
        assert digest(code) == receipt["codes_sha256"]
        for entry in receipt["codes"]:
            name, where, n = entry["matrix"], entry["offset"], entry["bytes"]
            original = spans[name]
            assert n == original["bytes"] and name not in emitted
            old = original["offset"]
            assert data[where:where + n] == baseline_codes[old:old + n], name
            emitted.add(name)
        carry = package / "carry.f32"
        assert carry.read_bytes() == (oracle / f"{stage}.f32").read_bytes()
        assert digest(carry) == receipt["carry_sha256"] and carry.stat().st_blocks * 512 == receipt["carry_allocated_bytes"]
        assert receipt["expert_uses"] == ([] if stage == "embed" else eager["expert_uses"][stage])
        if stage == 1:
            assert receipt["ple_receipt_sha256"] == digest(ple_receipt)
        measurements.append({"stage": stage, **measure(receipt), "carry_allocated_bytes": receipt["carry_allocated_bytes"],
                             "fragment_allocated_bytes": receipt["fragment_allocated_bytes"]})
        previous = pinned(package / "receipt.json")
    assert emitted == spans.keys() - {"head"} and measurements
    assert max(stage["codes_file_bytes"] for stage in measurements) < eager["codes_file_bytes"]

    wrong = scratch / "wrong-carry"
    wrong.mkdir()
    receipt = wrong / "receipt.json"
    good = json.loads((scratch / "q-embed" / "receipt.json").read_bytes())
    receipt.write_text(json.dumps(good))
    (wrong / "carry.f32").write_bytes((oracle / "baseline-embed.f32").read_bytes())
    rejected = scratch / "rejected"
    run(stage_cmd(0, pinned(receipt), rejected), row=IDS, error="SHA-256 mismatch for incoming carry")
    receipt.write_text(json.dumps({**good, "kind": "fp-reference", "carry_sha256": digest(wrong / "carry.f32")}))
    run(stage_cmd(0, pinned(receipt), rejected), row=IDS, error="requires the preceding packed calibration carry receipt")
    run(stage_cmd(1, pinned(scratch / "q-embed" / "receipt.json"), rejected), row=IDS,
        error="requires the preceding packed calibration carry receipt")
    with patch.dict(os.environ, {"MODELC_THREADS": "2"}):
        run(stage_cmd(0, pinned(scratch / "q-embed" / "receipt.json"), rejected), row=IDS,
            error="previous stage used different reference settings")
    changed = IDS.replace(b" 83 ", b" 84 ")
    run(stage_cmd(0, pinned(scratch / "q-embed" / "receipt.json"), rejected), row=changed,
        error="differs in source, widths, reference or ordered calibration IDs")
    widths["expert_projection_version"] = 1
    widths["experts"][0][0] = {"gate": 2, "down": 3}
    plan.write_text(json.dumps(widths))
    run(stage_cmd("embed", "-", rejected), row=IDS, error="projection version 1 needs a supported")
    assert not rejected.exists() and not list(scratch.glob("*.part.*"))
    print(json.dumps({"eager": measure(eager), "stages": measurements}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("c2si", type=Path)
    parser.add_argument("peer", type=Path)
    parser.add_argument("vendor_tiny", type=Path)
    parser.add_argument("--scratch", type=Path, default=Path("build"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=args.scratch, prefix="layer-quant.") as directory:
        os.environ.update(MODELC_THREADS="1", VECLIB_MAXIMUM_THREADS="1", MODELC_MOE_WEIGHTING="2",
                          MODELC_MOE_PRIOR="64", MODELC_TMPDIR=directory)
        test(args.c2si.resolve(), args.peer.resolve(), args.vendor_tiny.resolve(), Path(directory).resolve())
