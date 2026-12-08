#!/usr/bin/env python3
"""Verify fragment-backed calibration against eager packed codes and complete-row carries."""

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
from unittest.mock import patch

from check_layer_ple import digest, extract, layout_for, run


IDS = b"8 19 7 11 1 4 19 11 23\n8 1 4 11 7 19 23 37 9\n8 23 7 83 11 19 7 1 23\n"


def pinned(path):
    return f"{digest(path)}:{path}"


def measure(record):
    return {key: record[key] for key in ("codes_file_bytes", "codes_allocated_bytes", "process_peak_rss_bytes")}


def test(cli, peer, source, scratch, link):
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
    manifest_path = layout / "shards.json"
    known = json.loads(manifest_path.read_bytes())
    for name, field in (("generation_config.json", "generation_config_sha256"), ("tokenizer.json", "tokenizer_json_sha256")):
        shutil.copyfile(source / name, layout / name)
        known[field] = digest(layout / name)
    known["tokenizer_fingerprint_sha256"] = ""
    manifest_path.write_text(json.dumps(known))
    manifest = digest(manifest_path)
    bundle, ple_receipt = scratch / "tables.ple", scratch / "tables.json"
    export = [cli, "export-ple", layout, manifest]
    deps = run([*export, "--deps"])
    events = run([*export, source, bundle], row=deps).splitlines(keepends=True)
    assert json.loads(events[-1])["event"] == "bundle"
    ple_receipt.write_bytes(events[-1])
    ple = ["--ple-bundle", digest(ple_receipt), ple_receipt, bundle]
    bindings = {}
    for stage in ("embed", 0, 1, 2, 3, "head"):
        dep = [cli, "apply-layer", layout, manifest, "readout" if stage == "head" else str(stage), "--deps"]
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

    incoming, previous_carry, previous_receipt = "-", None, None
    head_output = scratch / "q-head"
    packed_final = pinned(scratch / "q-3" / "receipt.json")
    run(stage_cmd("head", packed_final, head_output), row=IDS, error="head requires the final BF16 calibration receipt")
    for step, stage in enumerate(("embed", 0, 1, 2, 3), 1):
        state = scratch / f"bf16-{stage}"
        state.mkdir()
        carry, receipt_file = state / "carry.f32", state / "receipt.json"
        after = ["--after", pinned(previous_receipt)] if previous_receipt else []
        receipt_file.write_bytes(run([cli, "apply-layer", layout, manifest, str(stage), "--memory", "1",
                                      "--calibrate", incoming, carry, *after, *(ple if stage == 1 else []), *bindings[stage]], row=IDS))
        receipt = json.loads(receipt_file.read_bytes())
        assert receipt["kind"] == "bf16-calibration" and not receipt["scored_prefix"] and receipt["chain_steps"] == step
        assert (receipt["rows"], receipt["tokens"], receipt["input_tokens"]) == (3, 8, 8)
        assert receipt["carry_sha256"] == digest(carry)
        if previous_carry:
            previous_carry.unlink()
        incoming, previous_carry, previous_receipt = pinned(carry), carry, receipt_file

    row_bytes = receipt["carry_bytes"] // receipt["rows"]
    oracle_final = bytearray()
    for row in IDS.splitlines(keepends=True):
        raw = scratch / "source-hidden.f32"
        run([cli, "hidden", source, raw], row=row)
        oracle_final += raw.read_bytes()[3 * row_bytes:4 * row_bytes]
        raw.unlink()
    final = previous_carry.read_bytes()
    assert final == oracle_final and final != (scratch / "q-3" / "carry.f32").read_bytes()
    source_pin = pinned(previous_receipt)
    run(stage_cmd("head", pinned(scratch / "bf16-2" / "receipt.json"), head_output), row=IDS,
        error="does not continue the embedding and layer sequence")
    last_target = IDS.removesuffix(b"23\n") + b"24\n"
    run(stage_cmd("head", source_pin, head_output), row=last_target, error="ordered IDs or carry")
    with patch.dict(os.environ, {"MODELC_THREADS": "2"}):
        run(stage_cmd("head", source_pin, head_output), row=IDS, error="previous reference settings differ")

    head_receipt = run(stage_cmd("head", source_pin, head_output), row=IDS)
    new = json.loads(head_receipt)
    assert new["stage"] == "head" and new["previous_receipt_sha256"] == digest(previous_receipt)
    assert new["bf16_carry_input_sha256"] == digest(previous_carry) and new["bf16_carry_input_bytes"] == len(final)
    assert new["carry_bytes"] == new["carry_allocated_bytes"] == 0 and not (head_output / "carry.f32").exists()
    expected = spans["head"]
    assert new["codes"] == [{"matrix": "head", "offset": 0, "bytes": expected["bytes"]}]
    head_codes = (head_output / "codes.bin").read_bytes()
    start, size = expected["offset"], expected["bytes"]
    assert head_codes[:size] == baseline_codes[start:start + size] and not any(head_codes[size:])
    assert new["codes_sha256"] == digest(head_output / "codes.bin")
    assert (head_output / "receipt.json").read_bytes() == head_receipt
    previous_carry.write_bytes(final[:-1] + bytes([final[-1] ^ 1]))
    run(stage_cmd("head", source_pin, head_output), row=IDS, error="SHA-256 mismatch for incoming carry")
    assert (head_output / "codes.bin").read_bytes() == head_codes and (head_output / "receipt.json").read_bytes() == head_receipt
    emitted.add("head")
    measurements.append({"stage": "head", **measure(new), "bf16_carry_input_bytes": len(final)})
    assert emitted == spans.keys() and max(stage["codes_file_bytes"] for stage in measurements) < eager["codes_file_bytes"]

    lower = [cli, "lower-stages", layout, manifest]
    deps = run([*lower, "--deps", "--ple-bundle"])
    assert b"lm_head.weight\0" not in deps and b".ngram_embedding.shard_" not in deps
    small = scratch / "only-native-source"
    small.mkdir()
    operands = extract(cli, source, shards, deps, small)
    entries = [scratch / f"q-{stage}" / "receipt.json" for stage in ("embed", 0, 1, 2, 3, "head")]
    pins = [pinned(entry) for entry in entries]
    ordered = ("\n".join(pins) + "\n").encode()
    staged = scratch / "native"
    command = [*lower, "--bits", pinned(plan), staged, *ple, *operands]
    receipt_raw = run(command, row=ordered)
    packed = json.loads(receipt_raw)
    assert receipt_raw == (staged / "receipt.json").read_bytes()
    assert packed["stages"] == [digest(entry) for entry in entries] and packed["widths_sha256"] == digest(plan)
    assert packed["readout"] == {"kind": "full", "rows": 320, "vocabulary": 320}
    assert packed["retained_stage_code_bytes"] == sum(entry.with_name("codes.bin").stat().st_size for entry in entries)
    assert set(packed["files"]) == {"schedule.h", "forward.h", "weights.bin", "weights.bin.experts", "weights.bin.ple"}
    for name, metadata in packed["files"].items():
        file = staged / name
        assert metadata == {"bytes": file.stat().st_size, "sha256": digest(file)}
        assert file.read_bytes() == (oracle / name).read_bytes(), name
    assert [pinned(entry) for entry in entries] == pins

    failed = scratch / "unpublished"
    reject = [*lower, "--bits", pinned(plan), failed, *ple, *operands]
    swapped = ("\n".join((pins[0], pins[2], pins[1], *pins[3:])) + "\n").encode()
    run(reject, row=swapped, error="expected staged embed, decoder layers, and head")
    head_codes_path = head_output / "codes.bin"
    head_codes_path.write_bytes(head_codes[:-1] + bytes([head_codes[-1] ^ 1]))
    run(reject, row=ordered, error="SHA-256 mismatch or changed input")
    head_codes_path.write_bytes(head_codes)
    wrong_span = json.loads(head_receipt)
    wrong_span["codes"][0]["matrix"] = "embedding"
    entries[-1].write_text(json.dumps(wrong_span))
    mislabeled = ("\n".join((*pins[:-1], pinned(entries[-1]))) + "\n").encode()
    run(reject, row=mislabeled, error="invalid packed span for head")
    entries[-1].write_bytes(head_receipt)
    first_layer = entries[1].read_bytes()
    wrong_uses = json.loads(first_layer)
    observed = next(i for i, count in enumerate(wrong_uses["expert_uses"]) if count)
    wrong_uses["expert_uses"][observed] -= 1
    entries[1].write_text(json.dumps(wrong_uses))
    wrong_routing = ("\n".join((pins[0], pinned(entries[1]), *pins[2:])) + "\n").encode()
    run(reject, row=wrong_routing, error="incomplete calibration routing counts")
    entries[1].write_bytes(first_layer)
    bad_bundle = scratch / "wrong.ple"
    content = bundle.read_bytes()
    bad_bundle.write_bytes(bytes([content[0] ^ 1]) + content[1:])
    run([*lower, "--bits", pinned(plan), failed, *ple[:-1], bad_bundle, *operands], row=ordered,
        error="SHA-256 mismatch or changed input")
    generation = layout / "generation_config.json"
    generation.write_bytes(generation.read_bytes() + b"\n")
    run(reject, row=ordered, error="does not match the pinned JSON")
    shutil.copyfile(source / "generation_config.json", generation)
    assert not failed.exists() and not list(scratch.glob("*.part.*"))
    assert (staged / "receipt.json").read_bytes() == receipt_raw
    run(command, row=ordered, error="output must be a new directory")
    assert "model_token_of" not in (staged / "schedule.h").read_text()

    if link:
        for directory in (oracle, staged):
            run([cli, "link", directory / "schedule.h", directory / "weights.bin", directory / "bin", "--target", "m4"])
        modes = {"MODEL_THREADS": "1", "MODEL_PREFILL": "neon", "MODEL_DECODE": "cpu", "MODEL_KV": "0"}
        with patch.dict(os.environ, modes):
            assert run([oracle / "bin", "score"], row=IDS) == run([staged / "bin", "score"], row=IDS)
            with patch.dict(os.environ, {"MODEL_SCORE_STEP": "1"}):
                assert run([oracle / "bin", "score"], row=IDS) == run([staged / "bin", "score"], row=IDS)

    widths["expert_projection_version"] = 1
    widths["experts"][0][0] = {"gate": 2, "down": 3}
    plan.write_text(json.dumps(widths))
    run(stage_cmd("embed", "-", rejected), row=IDS, error="projection version 1 needs a supported")
    assert not rejected.exists() and not list(scratch.glob("*.part.*"))
    print(json.dumps({"eager": measure(eager), "stages": measurements, "lowered": packed["files"], "runtime_parity": link}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("c2si", type=Path)
    parser.add_argument("peer", type=Path)
    parser.add_argument("vendor_tiny", type=Path)
    parser.add_argument("--scratch", type=Path, default=Path("build"))
    parser.add_argument("--link", action="store_true", help="also link both tiny payloads and compare native scores")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=args.scratch, prefix="layer-quant.") as directory:
        os.environ.update(MODELC_THREADS="1", VECLIB_MAXIMUM_THREADS="1", MODELC_MOE_WEIGHTING="2",
                          MODELC_MOE_PRIOR="64", MODELC_TMPDIR=directory)
        test(args.c2si.resolve(), args.peer.resolve(), args.vendor_tiny.resolve(), Path(directory).resolve(), args.link)
