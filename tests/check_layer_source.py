#!/usr/bin/env python3
"""Compare fragment-backed embedding and layers with the ordinary reference on an existing tiny checkpoint."""

import argparse
from hashlib import file_digest, sha256
import json
from math import isclose, isfinite
import os
from pathlib import Path
import struct
import subprocess
import tempfile


def digest(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def test(cli, checkpoint, scratch, gate_teacher=False):
    index_name = "model.safetensors.index.json"
    index = checkpoint / index_name
    config = checkpoint / "config.json"
    model = json.loads(config.read_bytes())["text_config"]
    layer = model["ple_layer_ids"][0] - 1
    assert 0 < layer < model["num_hidden_layers"] and model["vocab_size"] > 23
    ids = b"8 19 7 11 1 4 19 11 23\n"
    carry_bytes = 8 * model["hidden_size"] * model["hc_count"] * 4
    owners = json.loads(index.read_bytes())["weight_map"]

    environment = os.environ.copy()
    environment.pop("MODELC_ROPE_SCALING", None)
    environment.pop("MODELC_REFERENCE_CACHE_FROM", None)

    def run(*args, row=b"", error=None, override=None):
        result = subprocess.run([cli, *args], input=row, capture_output=True, timeout=120 if gate_teacher else 20,
                                env=environment | (override or {}))
        if error is None:
            assert result.returncode == 0, result.stderr
        else:
            assert result.returncode == 1 and error.encode() in result.stderr, result
        return result.stdout

    oracle = scratch / "oracle.f32"
    run("hidden", checkpoint, oracle, row=ids)
    carries = oracle.read_bytes()
    before = scratch / "input.f32"
    before.write_bytes(carries[(layer - 1) * carry_bytes:layer * carry_bytes])
    expected = carries[layer * carry_bytes:(layer + 1) * carry_bytes]
    assert len(expected) == carry_bytes

    layout = scratch / "layout"
    (layout / "headers").mkdir(parents=True)
    (layout / index_name).write_bytes(index.read_bytes())
    (layout / "config.json").write_bytes(config.read_bytes())
    tokenizer = checkpoint / "tokenizer.json"
    assert not (checkpoint / "tokenizer-source.json").exists(), "this fixture uses the legacy tokenizer"
    (layout / tokenizer.name).write_bytes(tokenizer.read_bytes())
    manifest = dict(schema=1, config_sha256=digest(config), index_sha256=digest(index),
                    tokenizer_json_sha256=digest(tokenizer), tokenizer_fingerprint_sha256="", shards={})
    for shard in sorted(set(owners.values())):
        original = (checkpoint / shard).read_bytes()
        header_bytes = struct.unpack("<Q", original[:8])[0]
        header = original[8:8 + header_bytes]
        (layout / "headers" / f"{shard}.json").write_bytes(header)
        manifest["shards"][shard] = dict(file_bytes=len(original), source_sha256=sha256(original).hexdigest(),
                                         header_sha256=sha256(header).hexdigest())
    pinned = layout / "shards.json"
    pinned.write_text(json.dumps(manifest))
    pin = digest(pinned)
    extracted = {}

    def dependencies(stage):
        if stage in extracted:
            return extracted[stage]
        command = ("apply-layer", layout, pin, str(stage))
        pairs = run(*command, "--deps").decode().split("\0")
        assert not pairs.pop()
        needed = {}
        for shard, tensor in zip(pairs[::2], pairs[1::2], strict=True):
            assert owners[tensor] == shard
            needed.setdefault(shard, []).append(tensor)
        fragments = []
        for i, (shard, tensors) in enumerate(needed.items()):
            subset = scratch / f"part-{stage}-{i}.safetensors"
            origin = manifest["shards"][shard]["source_sha256"]
            receipt = json.loads(run("extract-shard", index, shard, origin, subset, *tensors))
            assert receipt["source_sha256"] == origin
            fragments.extend((shard, receipt["fragment_sha256"], subset))
        extracted[stage] = (command, needed, fragments)
        return extracted[stage]

    command, needed, fragments = dependencies(layer)
    assert len(needed) == 2, needed
    assert not list(layout.glob("*.safetensors"))

    result = scratch / "result.f32"
    sizes = json.loads(run(*command, before, result, *fragments, row=ids))
    assert result.read_bytes() == expected
    assert sizes["layer"] == layer and sizes["tokens"] == 8
    assert sizes["tensor_descriptor_bytes"] and sizes["weight_tensor_bytes"] and sizes["ple_table_tensor_bytes"]
    assert sizes["fragment_file_bytes"] == sum(path.stat().st_size for path in fragments[2::3])
    result.unlink()
    run(*command, before, result, *fragments[:3], row=ids, error="missing fragment tensor")
    assert not result.exists()
    run(*command, before, result, fragments[3], *fragments[1:], row=ids, error="fragment source does not match")
    assert not result.exists()

    changed = scratch / "changed.safetensors"
    original_subset = fragments[2].read_bytes()
    changed.write_bytes(original_subset[:-1] + bytes([original_subset[-1] ^ 1]))
    run(*command, before, result, *fragments[:2], changed, *fragments[3:], row=ids, error="does not match the pinned fragment")
    assert not result.exists()

    embed, needed, embedding = dependencies("embed")
    (weight,) = [name for tensors in needed.values() for name in tensors]
    fragment = embedding[2].read_bytes()
    header_bytes = struct.unpack_from("<Q", fragment)[0]
    descriptor = json.loads(fragment[8:8 + header_bytes])[weight]
    assert descriptor["dtype"] == "BF16" and descriptor["shape"] == [model["vocab_size"], model["hidden_size"]]
    data = fragment[8 + header_bytes + descriptor["data_offsets"][0]:]
    width, streams = model["hidden_size"], model["hc_count"]
    row_count, *tokens = map(int, ids.split())
    initial = bytearray()
    for token in tokens[:-1]:
        row = struct.unpack_from(f"<{width}H", data, token * width * 2)
        initial += struct.pack(f"<{width}I", *(value << 16 for value in row)) * streams
    before_embed = scratch / "embed.f32"
    seed_bytes = run(*embed, "--score", "-", before_embed, *embedding, row=ids)
    seed = json.loads(seed_bytes)
    assert before_embed.read_bytes() == initial
    assert seed["stage"] == "embed" and seed["scored_prefix"] and seed["input_tokens"] == row_count
    assert seed["tokens"] == row_count - 1 and seed["manifest_sha256"] == pin and seed["carry_sha256"] == digest(before_embed)
    assert (seed["width"], seed["streams"], seed["carry_bytes"]) == (width, streams, len(initial))
    assert seed["ids_sha256"] == sha256(struct.pack(f"<{row_count}I", *tokens)).hexdigest()

    target_changed = scratch / "embed-target-changed.f32"
    other_target = (tokens[-1] + 1) % model["vocab_size"]
    new_target = (" ".join(map(str, (row_count, *tokens[:-1], other_target))) + "\n").encode()
    changed_seed = json.loads(run(*embed, "--score", "-", target_changed, *embedding, row=new_target))
    assert changed_seed["ids_sha256"] != seed["ids_sha256"] and changed_seed["carry_sha256"] == seed["carry_sha256"]
    run(*embed, "--score", "-", result, *embedding, row=b"1 0\n", error="requires at least one input position and one target")
    assert not result.exists()

    layer_zero, _, fragments_zero = dependencies(0)
    zero = json.loads(run(*layer_zero, "--score", f"{seed['carry_sha256']}:{before_embed}", result, *fragments_zero, row=ids))
    scored_trace = scratch / "oracle-scored-prefix.f32"
    prefix = f"{row_count - 1} " + " ".join(map(str, tokens[:-1])) + "\n"
    run("hidden", checkpoint, scored_trace, row=prefix.encode())
    assert result.read_bytes() == scored_trace.read_bytes()[:len(initial)]
    assert zero["ids_sha256"] == seed["ids_sha256"] and zero["carry_input_sha256"] == seed["carry_sha256"]
    result.unlink()
    run(*layer_zero, "--score", before_embed, result, *fragments_zero, row=ids, error="requires a SHA256:/absolute/path")
    run(*layer_zero, "--score", f"{'0' * 64}:{before_embed}", result, *fragments_zero, row=ids, error="SHA-256 mismatch for carry")
    assert not result.exists()

    previous = scratch / "previous.json"
    previous.write_bytes(seed_bytes)
    assert seed["chain_steps"] == 1 and zero["chain_steps"] == 0
    seed_pin = f"{digest(previous)}:{previous}"
    first_input = f"{digest(before_embed)}:{before_embed}"
    run(*layer_zero, "--score", first_input, result, "--after", seed_pin, *fragments_zero, row=new_target,
        error="ordered IDs or carry")
    changed_threads = "1" if environment.get("VECLIB_NUM_THREADS") != "1" else "2"
    run(*layer_zero, "--score", first_input, result, "--after", seed_pin, *fragments_zero, row=ids,
        override={"VECLIB_NUM_THREADS": changed_threads}, error="previous reference settings differ")
    run(*command, "--score", first_input, result, "--after", seed_pin, *fragments, row=ids,
        error="does not continue the embedding and layer sequence")
    for field, value, reason in (("reference_id", "0" * 64, "source, reference"),
                                 ("manifest_sha256", "0" * 64, "source, reference"),
                                 ("carry_sha256", "0" * 64, "ordered IDs or carry"),
                                 ("rows", 2, "scoring geometry")):
        previous.write_text(json.dumps({**seed, field: value}))
        run(*layer_zero, "--score", first_input, result, "--after", f"{digest(previous)}:{previous}",
            *fragments_zero, row=ids, error=reason)
    run(*layer_zero, "--score", first_input, result, "--after", seed_pin, *fragments_zero, row=ids,
        error="does not match the pinned JSON")
    assert not result.exists()
    previous.write_bytes(seed_bytes)
    current = before_embed
    trace = scored_trace.read_bytes()
    for i in range(model["num_hidden_layers"]):
        if i == 0:
            layer_command, parts = layer_zero, fragments_zero
        elif i == layer:
            layer_command, parts = command, fragments
        else:
            layer_command, _, parts = dependencies(i)
        output = scratch / f"chained-{i}.f32"
        previous_sha = digest(previous)
        receipt = run(*layer_command, "--score", f"{digest(current)}:{current}", output,
                      "--after", f"{previous_sha}:{previous}", *parts, row=ids)
        chained = json.loads(receipt)
        assert chained["previous_receipt_sha256"] == previous_sha and chained["chain_steps"] == i + 2
        assert chained["reference_id"] == seed["reference_id"]
        assert chained["reference_settings_sha256"] == seed["reference_settings_sha256"]
        assert output.read_bytes() == trace[i * len(initial):(i + 1) * len(initial)]
        previous.write_bytes(receipt)
        current = output

    alt_row = (f"{row_count} " + " ".join(map(str, reversed(tokens))) + "\n").encode()
    ordered = (ids, alt_row, ids)
    single_inputs, single_outputs = [], []
    for i, sequence in enumerate(ordered):
        individual_seed, individual_out = scratch / f"seed-{i}.f32", scratch / f"out-{i}.f32"
        receipt = json.loads(run(*embed, "--score", "-", individual_seed, *embedding, row=sequence))
        pin_carry = f"{receipt['carry_sha256']}:{individual_seed}"
        run(*layer_zero, "--score", pin_carry, individual_out, *fragments_zero, row=sequence)
        single_inputs.append(individual_seed.read_bytes())
        single_outputs.append(individual_out.read_bytes())
    assert single_outputs[0] == single_outputs[2] != single_outputs[1]
    batch_seed, batch_out = scratch / "seed-batch.f32", scratch / "out-batch.f32"
    batch_rows = b"".join(ordered)
    seed_batch_output = run(*embed, "--score", "-", batch_seed, *embedding, row=batch_rows)
    seed_batch = json.loads(seed_batch_output)
    assert batch_seed.read_bytes() == b"".join(single_inputs) and seed_batch["carry_bytes_read"] == 0
    expected_pin = f"{seed_batch['carry_sha256']}:{batch_seed}"
    batch_previous = scratch / "batch-previous.json"
    batch_previous.write_bytes(seed_batch_output)
    embed_receipt_pin = f"{digest(batch_previous)}:{batch_previous}"
    batch_output = run(*layer_zero, "--score", expected_pin, batch_out, "--after", embed_receipt_pin, *fragments_zero, row=batch_rows)
    batch = json.loads(batch_output)
    assert batch_out.read_bytes() == b"".join(single_outputs)
    ordered_ids = [token for item in ordered for token in map(int, item.split()[1:])]
    digest_ids = sha256(struct.pack(f"<{len(ordered_ids)}I", *ordered_ids)).hexdigest()
    assert seed_batch["ids_sha256"] == batch["ids_sha256"] == digest_ids
    capped_layer = scratch / "capped-layer.f32"
    capped_result = json.loads(run(*layer_zero, "--memory", "0.5", "--score", expected_pin, capped_layer,
                                   *fragments_zero, row=batch_rows))
    assert capped_result["memory_budget_bytes"] == 1 << 29 and capped_layer.read_bytes() == batch_out.read_bytes()
    assert batch["positions"] == 3 * (row_count - 1) and batch["rows"] == 3 and batch["tokens"] == row_count - 1
    assert batch["carry_bytes_read"] == batch["carry_bytes_written"] == 3 * len(initial)
    assert batch["layer_opens"] == 1 and batch["fragment_opens"] == batch["fragment_sha_passes"] == len(fragments_zero) // 3
    assert batch["fragment_file_bytes"] == zero["fragment_file_bytes"]

    def observe_calibration(tag, rows, domains):
        state = scratch / f"calibration-{tag}.f32"
        receipt = scratch / f"calibration-{tag}.json"
        receipt.write_bytes(run(*embed, "--calibrate", "-", state, *embedding, row=rows))
        after = ("--after", f"{digest(receipt)}:{receipt}")
        source = f"{digest(state)}:{state}"
        ordinary, observed = scratch / f"ordinary-{tag}.f32", scratch / f"observed-{tag}.f32"
        prior = json.loads(run(*layer_zero, "--calibrate", source, ordinary, *after, *fragments_zero, row=rows))
        labels = scratch / f"labels-{tag}.bin"
        labels.write_bytes(domains)
        input_ids = [int(token) for row in rows.splitlines() for token in row.split()[1:]]
        cohort = sha256(struct.pack("<5Q", 1, 1, len(domains), row_count, 1) +
                        struct.pack(f"<{len(input_ids)}I", *input_ids) + domains).hexdigest()
        command = (*layer_zero, "--calibrate", source, observed, *after,
                   "--calibration-domains", f"{cohort}:{labels}", *fragments_zero)
        reply = json.loads(run(*command, row=rows))
        profile = reply.pop("router_observation")
        assert prior == reply and ordinary.read_bytes() == observed.read_bytes()
        assert all(isfinite(value) for value, in struct.iter_unpack("<f", observed.read_bytes()))
        assert profile["schema"] == 1 and profile["calibration_ids_sha256"] == cohort
        assert profile["experts"] == model["num_experts"] and profile["top_k"] == model["num_experts_per_tok"]
        assert profile["renormalized"]
        names = ("en", "it", "code", "math", "reasoning")
        assert tuple(profile["domains"]) == names
        for i, name in enumerate(names):
            measure = profile["domains"][name]
            assert measure["rows"] == domains.count(i) and measure["tokens"] == domains.count(i) * row_count
            assert len(measure["uses"]) == len(measure["weight_sum"]) == len(measure["term_squared_l2_sum"]) == profile["experts"]
            assert sum(measure["uses"]) == profile["top_k"] * measure["tokens"]
            assert isclose(sum(measure["weight_sum"]), measure["tokens"], rel_tol=2e-6)
            assert all(isfinite(x) and x >= 0 for x in measure["term_squared_l2_sum"])
            assert all(not u or w > 0 for u, w in zip(measure["uses"], measure["weight_sum"], strict=True))
            assert (sum(measure["term_squared_l2_sum"]) > 0) == bool(measure["tokens"])
        return command, labels, observed, profile["domains"]

    profiled, labels, observed, domains = observe_calibration("batch", batch_rows, b"\x02\x04\x02")
    _, _, _, single = observe_calibration("single", ids, b"\x02")
    for metric in ("uses", "weight_sum", "term_squared_l2_sum"):
        assert all(isclose(a, 2 * b, rel_tol=1e-14)
                   for a, b in zip(domains["code"][metric], single["code"][metric], strict=True))
    expected_observation = observed.read_bytes()
    run(*profiled, row=alt_row + ids + ids, error="labels or ordered IDs differ")
    labels.write_bytes(b"\x04\x02\x02")
    run(*profiled, row=batch_rows, error="labels or ordered IDs differ")
    labels.write_bytes(b"\x04\x02")
    run(*profiled, row=batch_rows, error="one label byte per row")
    labels.write_bytes(b"\x02\x05\x02")
    run(*profiled, row=batch_rows, error="invalid calibration domain label")
    assert observed.read_bytes() == expected_observation and not list(scratch.glob("*.part.*"))

    unchanged = batch_out.read_bytes()
    last_byte = batch_seed.read_bytes()[-1]
    with batch_seed.open("r+b") as output:
        output.seek(-1, 2)
        output.write(bytes([last_byte ^ 1]))
    run(*layer_zero, "--score", expected_pin, batch_out, *fragments_zero, row=batch_rows, error="SHA-256 mismatch for carry")
    run(*layer_zero, "--score", expected_pin, batch_out, *fragments_zero, row=ids + prefix.encode(),
        error="scored rows must have the same token count")
    assert batch_out.read_bytes() == unchanged and not list(scratch.glob("*.part.*"))

    final_carry = batch_out
    batch_previous.write_bytes(batch_output)
    for l in range(1, model["num_hidden_layers"]):
        if l == layer:
            apply, weights = command, fragments
        else:
            apply, _, weights = dependencies(l)
        after = scratch / f"after-{l}.f32"
        receipt_bytes = run(*apply, "--score", f"{digest(final_carry)}:{final_carry}", after,
                            "--after", f"{digest(batch_previous)}:{batch_previous}", *weights, row=batch_rows)
        receipt = json.loads(receipt_bytes)
        assert receipt["ids_sha256"] == digest_ids and receipt["carry_sha256"] == digest(after)
        batch_previous.write_bytes(receipt_bytes)
        final_carry = after

    epilogue, _, head = dependencies("readout")
    scores = scratch / "scores.txt"
    final_pin = f"{digest(final_carry)}:{final_carry}"
    final_receipt = f"{digest(batch_previous)}:{batch_previous}"
    readout = json.loads(run(*epilogue, "--score", final_pin, scores, "--after", final_receipt, *head, row=batch_rows))
    lines = scores.read_bytes().splitlines(keepends=True)
    assert len(lines) == len(ordered) + 1 and readout["stage"] == "readout"
    for line, sequence in zip(lines[:-1], ordered, strict=True):
        row, nll, count, hits = line.decode().split()
        assert row == "ROW" and int(count) == row_count - 1
        expected = f"SCORE {float(nll) / int(count):.12f} {count} {hits}\n".encode()
        assert run("score", checkpoint, row=sequence) == expected
    assert lines[-1] == run("score", checkpoint, row=batch_rows)
    assert readout["scores_sha256"] == digest(scores) and readout["score_bytes_written"] == scores.stat().st_size
    assert readout["carry_bytes_written"] == 0 and readout["carry_bytes_read"] == final_carry.stat().st_size
    assert readout["carry_input_sha256"] == digest(final_carry) and readout["ids_sha256"] == digest_ids
    assert readout["chain_steps"] == model["num_hidden_layers"] + 1
    assert readout["previous_receipt_sha256"] == digest(batch_previous)

    capped = scratch / "scores-capped.txt"
    budgeted = json.loads(run(*epilogue, "--memory", "0.5GiB", "--score", final_pin, capped,
                              "--after", final_receipt, *head, row=batch_rows))
    assert capped.read_bytes() == scores.read_bytes()
    assert readout["memory_budget_bytes"] == 0 and budgeted["memory_budget_bytes"] == 1 << 29
    for invalid in ("0", "nan", "inf", "4xyz", "1e100"):
        run(*epilogue, "--memory", invalid, "--score", final_pin, capped, *head, row=batch_rows,
            error="expected a positive number of GiB")


    wrong_stage = scratch / "wrong-stage.json"
    wrong_stage.write_bytes(seed_batch_output)
    run(*epilogue, "--score", final_pin, scores, "--after", f"{digest(wrong_stage)}:{wrong_stage}", *head,
        row=batch_rows, error="does not continue the embedding and layer sequence")
    final_bytes = final_carry.read_bytes()
    final_carry.write_bytes(final_bytes[:-1] + bytes([final_bytes[-1] ^ 1]))
    run(*epilogue, "--score", final_pin, scores, *head, row=batch_rows, error="SHA-256 mismatch for carry")
    final_carry.write_bytes(final_bytes[:-1])
    run(*epilogue, "--score", final_pin, scores, *head, row=batch_rows, error="must have")
    assert scores.read_bytes().splitlines(keepends=True) == lines and not list(scratch.glob("*.part.*"))

    gate_dir = scratch / "gate"
    gate_dir.mkdir()
    gate_rows = tuple(b"512" + b"".join(f" {i % 23}".encode() for i in range(offset, offset + 512)) + b"\n"
                      for offset in range(5))
    for domain, offset in (("en", 0), ("it", 0), ("code", 2), ("math", 3), ("reasoning", 4)):
        (gate_dir / f"{domain}.ids").write_bytes(gate_rows[offset] * 64)
    # LE64 version, gate kind, rows, row length and domain mask followed by
    # LE32 IDs per served domain in canonical order, as in workload_cohort_hash.
    gate_shape = (1, 2, 64, 512, 29)
    gate_ids = b"".join(struct.pack("<512I", *map(int, gate_rows[offset].split()[1:])) * 64 for offset in (0, 2, 3, 4))
    cohort_pin = sha256(struct.pack("<5Q", *gate_shape) + gate_ids).hexdigest()
    teacher = scratch / "teacher.bin"
    receipt_pin = f"{cohort_pin}:{gate_dir}"
    args = (*epilogue, "--score", final_pin, teacher, "--after", final_receipt, "--gate-rows", receipt_pin)
    # EN and IT have identical raw rows, leaving the full flat ID sequence unchanged.
    assert (gate_dir / "en.ids").read_bytes() == (gate_dir / "it.ids").read_bytes()
    run(*args, "--languages", "it", *head, error="does not match the pre-registered gate_ids_sha256")
    code = gate_dir / "code.ids"
    math = gate_dir / "math.ids"
    code.write_bytes(gate_rows[3] * 64)
    math.write_bytes(gate_rows[2] * 64)
    run(*args, "--languages", "en", *head, error="does not match the pre-registered gate_ids_sha256")
    code.write_bytes(gate_rows[2] * 64)
    math.write_bytes(gate_rows[3] * 64)
    assert not teacher.exists()

    rope = {"MODELC_ROPE_SCALING": '{"rope_type":"linear","factor":2}'}
    rope_carry = scratch / "rope-embed.f32"
    rope_receipt = scratch / "rope-previous.json"
    rope_receipt.write_bytes(run(*embed, "--score", "-", rope_carry, *embedding, row=ids, override=rope))
    for l in range(model["num_hidden_layers"]):
        apply, _, weights = dependencies(l)
        next_carry = scratch / f"rope-layer-{l}.f32"
        receipt = run(*apply, "--score", f"{digest(rope_carry)}:{rope_carry}", next_carry,
                      "--after", f"{digest(rope_receipt)}:{rope_receipt}", *weights, row=ids, override=rope)
        rope_carry.unlink()
        rope_carry = next_carry
        rope_receipt.write_bytes(receipt)
    original = "the original reference requires MODELC_ROPE_SCALING to be unset"
    run(*epilogue, "--score", f"{digest(rope_carry)}:{rope_carry}", teacher, "--after",
        f"{digest(rope_receipt)}:{rope_receipt}", "--gate-rows", receipt_pin, "--languages", "en", *head,
        override=rope, error=original)
    run("gate-teacher", checkpoint, teacher, "--gate-rows", gate_dir, "--languages", "en", override=rope, error=original)
    assert not teacher.exists()

    output = dict(layer=sizes, embed=seed, first_scored_layer=zero, batch=batch, readout=readout)
    if gate_teacher:
        assert model["max_position_embeddings"] >= 512, "teacher equivalence requires the 512-position fixture"
        # Both exports score four domains (English, code, math, reasoning).
        frozen_rows = b"".join(gate_rows[offset] * 64 for offset in (0, 2, 3, 4))
        current = scratch / "gate-embed.f32"
        stage = scratch / "gate-stage.json"
        stage.write_bytes(run(*embed, "--memory", "0.5", "--score", "-", current, *embedding, row=frozen_rows))
        for l in range(model["num_hidden_layers"]):
            apply, _, weights = dependencies(l)
            after = scratch / f"gate-layer-{l}.f32"
            receipt = run(*apply, "--memory", "0.5", "--score", f"{digest(current)}:{current}", after,
                          "--after", f"{digest(stage)}:{stage}", *weights, row=frozen_rows)
            current.unlink()
            current = after
            stage.write_bytes(receipt)
        args = (*epilogue, "--memory", "0.5", "--score", f"{digest(current)}:{current}", teacher,
                "--after", f"{digest(stage)}:{stage}", "--gate-rows", receipt_pin, "--languages", "en", *head)
        altered_tokenizer = layout / tokenizer.name
        altered_tokenizer.write_bytes(tokenizer.read_bytes() + b"\n")
        run(*args, error="tokenizer JSON or codec differs")
        altered_tokenizer.write_bytes(tokenizer.read_bytes())
        staged = json.loads(run(*args))
        eager_path = scratch / "teacher-eager.bin"
        eager = json.loads(run("gate-teacher", checkpoint, eager_path, "--memory", "0.5", "--gate-rows", gate_dir, "--languages", "en"))
        assert staged["teacher_sha256"] == eager["teacher_sha256"] == digest(teacher) == digest(eager_path)
        assert staged["gate_ids_sha256"] == cohort_pin and staged["teacher_rows_scored_per_language"] == 64
        output["teacher"] = staged
    print(json.dumps(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("c2si", type=Path)
    parser.add_argument("tiny", type=Path)
    parser.add_argument("--scratch", type=Path, default=Path("build"))
    parser.add_argument("--gate-teacher", action="store_true", help="compare both complete exports on the 512-position fixture")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=args.scratch, prefix="layer-source.") as output:
        test(args.c2si.resolve(), args.tiny.resolve(), Path(output), args.gate_teacher)
