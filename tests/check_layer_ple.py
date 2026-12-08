#!/usr/bin/env python3
"""Replay vendor tiny PLE and a two-table variant through the canonical row reader."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import select
import shutil
import struct
import subprocess
import tempfile

from check_checkpoint_metadata import vendor_row_indices

INDEX = "model.safetensors.index.json"
BLOCK = 16_384
IDS = (19, 7, 11, 1, 4, 19, 11, 23) * 4 + (19, 7, 11, 1, 4)
ROW = (" ".join(map(str, (len(IDS), *IDS))) + "\n").encode()


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def split(path):
    raw = path.read_bytes()
    size = struct.unpack_from("<Q", raw)[0]
    return raw[8:8 + size], raw[8 + size:]


def make_two_tables(original, path):
    path.mkdir()
    config = json.loads((original / "config.json").read_bytes())
    text = config["text_config"]
    first, = text["ple_layer_ids"]
    assert 1 < first < text["num_hidden_layers"]
    text["ple_layer_ids"].append(first + 1)
    (path / "config.json").write_text(json.dumps(config))
    for name in ("generation_config.json", "tokenizer.json"):
        shutil.copyfile(original / name, path / name)
    index = json.loads((original / INDEX).read_bytes())
    owners = index["weight_map"]
    prefix = f".layers.{first - 1}.ple."
    for shard in sorted(set(owners.values())):
        raw, data = split(original / shard)
        tensors, payload = {}, bytearray()

        def append(name, shape, dtype, values):
            tensors[name] = dict(shape=shape, dtype=dtype, data_offsets=[len(payload), len(payload) + len(values)])
            payload.extend(values)

        for name, info in json.loads(raw).items():
            if name == "__metadata__":
                tensors[name] = info
                continue
            start, end = info["data_offsets"]
            values, shape = data[start:end], info["shape"]
            table = prefix in name and ".ngram_embedding.shard_" in name
            if table and name.endswith(f"shard_{text['split_ngram_parts'] - 1}.weight"):
                shape = [shape[0] + 2048, shape[1]]
                values += bytes(2048 * shape[1] * 2)
            append(name, shape, info["dtype"], values)
            if prefix in name:
                renamed = name.replace(prefix, f".layers.{first}.ple.")
                append(renamed, shape, info["dtype"], b"\x00\x3f" * (len(values) // 2) if table else values)
                owners[renamed] = shard
        header = json.dumps(tensors, separators=(",", ":")).encode()
        header += b" " * (-len(header) % 8)
        (path / shard).write_bytes(struct.pack("<Q", len(header)) + header + payload)
    (path / INDEX).write_text(json.dumps(index))


def run(command, row=b"", error=None):
    result = subprocess.run(command, input=row, capture_output=True, timeout=20)
    if error is None:
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode == 1 and error.encode() in result.stderr, result
    return result.stdout


def layout_for(checkpoint, output):
    (output / "headers").mkdir(parents=True)
    config, index = checkpoint / "config.json", checkpoint / INDEX
    for file in (config, index):
        shutil.copyfile(file, output / file.name)
    manifest = dict(schema=1, config_sha256=digest(config), index_sha256=digest(index), shards={})
    for shard in sorted(set(json.loads(index.read_bytes())["weight_map"].values())):
        original = checkpoint / shard
        header, _ = split(original)
        (output / "headers" / f"{shard}.json").write_bytes(header)
        manifest["shards"][shard] = dict(file_bytes=original.stat().st_size, source_sha256=digest(original),
                                         header_sha256=sha256(header).hexdigest())
    path = output / "shards.json"
    path.write_text(json.dumps(manifest))
    return digest(path), manifest["shards"]


def extract(cli, checkpoint, shards, names, output):
    fields = names.decode().split("\0")
    assert not fields.pop()
    by_shard = {}
    for shard, tensor in zip(fields[::2], fields[1::2], strict=True):
        by_shard.setdefault(shard, []).append(tensor)
    arguments = []
    for n, (shard, tensors) in enumerate(by_shard.items()):
        file = output / f"part-{n}.safetensors"
        pin = shards[shard]["source_sha256"]
        receipt = json.loads(run([cli, "extract-shard", checkpoint / INDEX, shard, pin, file, *tensors]))
        assert receipt["source_sha256"] == pin
        arguments.extend((shard, receipt["fragment_sha256"], file))
    return arguments


def expected_reads(fragments, layout, eos, row_bytes, heads_per):
    params = {}
    for fragment in fragments[2::3]:
        header, payload = split(fragment)
        for name, desc in json.loads(header).items():
            if ".ple_embedding." in name and desc["dtype"] == "I64":
                start, _ = desc["data_offsets"]
                params[name.rsplit(".", 1)[1]] = struct.unpack_from("<" + "q" * desc["shape"][0], payload, start)
    rows = list(vendor_row_indices(IDS, eos, params["layer_multipliers"], params["ngram_heads_vocab_sizes"],
                                   params["ngram_heads_offsets"]))
    heads = heads_per * (len(params["layer_multipliers"]) - 1)
    total = layout["rows"] * row_bytes
    reads = length = 0
    for first in range(0, len(rows), 16 * heads):
        group = rows[first:first + 16 * heads]
        for start in range(0, len(group), 64):
            blocks = {row * row_bytes // BLOCK for row in group[start:start + 64]}
            reads += len(blocks)
            length += sum(min(BLOCK, total - at * BLOCK) for at in blocks)
    return len(rows), reads, length


def check_resume(command, checkpoint, output, manifest_pin, deps, classic):
    source, state = output / "resume-incoming", output / "resume-state"
    source.mkdir()
    bundle = output / "resumed.ple"
    payload = state / f"bundle.{manifest_pin}.part"
    command = [*command, source, bundle, "--resume", state]

    def submit(proc, shard, remove):
        incoming = source / shard
        shutil.copyfile(checkpoint / shard, incoming)
        proc.stdin.write((shard + "\0").encode())
        proc.stdin.flush()
        assert select.select([proc.stdout], [], [], 20)[0], "no acknowledgement from resumed producer"
        line = proc.stdout.readline()
        assert line, proc.stderr.read().decode()
        ack = json.loads(line)
        pin = ack["checkpoint_sha256"]
        assert ack["event"] == "shard" and digest(state / f"{pin}.json") == pin
        if remove:
            incoming.unlink()
        return pin

    with subprocess.Popen([*command, "-"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE) as proc:
        try:
            first = submit(proc, deps[1], remove=True)
            run([*command, first], error="staging state is already in use")
            second = submit(proc, deps[0], remove=False)
        finally:
            proc.kill()
            proc.wait(timeout=20)
    assert not bundle.exists() and not (source / deps[1]).exists()
    assert first != second

    first_file = state / f"{first}.json"
    saved = first_file.read_bytes()
    first_parts = json.loads(saved)["parts"]
    second_parts = json.loads((state / f"{second}.json").read_bytes())["parts"]
    first_file.write_bytes(b" " + saved)
    run([*command, first], error="staging checkpoint SHA-256 mismatch")
    first_file.write_bytes(saved)

    def toggle(path, offset):
        with path.open("r+b") as f:
            f.seek(offset)
            byte = f.read(1)[0]
            f.seek(offset)
            f.write(bytes([byte ^ 1]))

    credited = int(first_parts[0]["offset"])
    uncredited = int(next(p["offset"] for p in second_parts if p not in first_parts))
    toggle(payload, credited)
    run([*command, first], error="acknowledged staging extent changed")
    toggle(payload, credited)
    # The second receipt was durable, but the controller kept only the first pin.
    # This unacknowledged extent is intentionally overwritten when the second source is replayed.
    toggle(payload, uncredited)
    displaced = state / "other.inode"
    payload.rename(displaced)
    shutil.copyfile(displaced, payload)
    run([*command, first], error="staged bundle identity differs")
    payload.unlink()
    displaced.rename(payload)

    stdout = run([*command, first], row=(deps[0] + "\0").encode()).splitlines()
    assert len(stdout) == 2
    new_ack, final = map(json.loads, stdout)
    assert new_ack["checkpoint_sha256"] == second
    assert final["event"] == "bundle" and final["file_sha256"] == digest(classic) == digest(bundle)
    assert bundle.read_bytes() == classic.read_bytes() and not payload.exists()
    # Crash after publish with no final stdout is equivalent to retrying the last shard pin.
    saved_stat = bundle.stat()
    assert json.loads(run([*command, second])) == final
    current_stat = bundle.stat()
    assert (saved_stat.st_ino, saved_stat.st_mtime_ns, saved_stat.st_ctime_ns) == (
        current_stat.st_ino, current_stat.st_mtime_ns, current_stat.st_ctime_ns)
    toggle(bundle, final["payload_bytes"])
    run([*command, second], error="cannot verify published bundle index")
    toggle(bundle, final["payload_bytes"])
    assert digest(bundle) == final["file_sha256"]
    print(json.dumps({"resume": "last pin, altered extents, concurrent writer and final recovery verified",
                      "sha256": final["file_sha256"], "bytes": bundle.stat().st_size}))


def assemble(cli, checkpoint, output, manifest_pin, shards, classic, original_receipt, move_sources):
    layout, stage = output / "layout", output / "incoming"
    stage.mkdir()
    command = [cli, "export-ple", layout, manifest_pin]
    deps = run([*command, "--deps"]).decode().split("\0")
    assert not deps.pop() and len(deps) == len(set(deps)) == 2
    owners = json.loads((checkpoint / INDEX).read_bytes())["weight_map"]
    table_parts = [(name, owner) for name, owner in owners.items() if ".ngram_embedding.shard_" in name]
    assert set(deps) == {owner for _, owner in table_parts}
    if not move_sources:
        # A/B/A/B in canonical order, with only one visit to either original shard.
        original_order = [owner for _, owner in sorted(table_parts)]
        assert original_order == deps * 2
    bundle = output / "progressive.ple"
    missing = output / "missing.ple"
    run([*command, stage, missing], error="missing table parts")
    assert not missing.exists() and not list(output.glob("*.part.*"))
    first = stage / deps[0]
    shutil.copyfile(checkpoint / deps[0], first)
    dup = output / "duplicate.ple"
    duplicate = (deps[0] + "\0").encode() * 2
    assert json.loads(run([*command, stage, dup], row=duplicate, error="duplicate or unexpected shard"))["event"] == "shard"
    assert not dup.exists() and not list(output.glob("*.part.*"))
    altered = bytearray(first.read_bytes())
    altered[-1] ^= 1
    first.write_bytes(altered)
    corrupt = output / "wrong-shard.ple"
    run([*command, stage, corrupt], row=(deps[0] + "\0").encode(), error="does not match the pinned shard")
    assert not corrupt.exists() and not list(output.glob("*.part.*"))
    first.unlink()

    def stage_one(proc, shard, dest, move):
        assert not list(stage.iterdir()) and not dest.exists()
        incoming, original = stage / shard, checkpoint / shard
        if move:
            original.rename(incoming)
        else:
            shutil.copyfile(original, incoming)
        st = incoming.stat()
        proc.stdin.write((shard + "\0").encode())
        proc.stdin.flush()
        assert select.select([proc.stdout], [], [], 20)[0], "no acknowledgement from producer"
        ack = json.loads(proc.stdout.readline())
        assert ack["event"] == "shard" and ack["source_sha256"] == shards[shard]["source_sha256"]
        assert ack["source_file_bytes"] == st.st_size and ack["source_allocated_bytes"] == st.st_blocks * 512
        staging, = output.glob("*.part.*")
        status = staging.stat()
        assert ack["bundle_file_bytes"] == status.st_size and ack["bundle_allocated_bytes"] == status.st_blocks * 512
        assert not dest.exists()
        incoming.unlink()
        return ack

    def ingest(dest, move=False, change_manifest=False, change_payload=False):
        manifest_path = layout / "shards.json"
        saved = manifest_path.read_bytes()
        with subprocess.Popen([*command, stage, dest], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE) as proc:
            try:
                # The input order can differ from canonical layer and part order.
                acks = [stage_one(proc, shard, dest, move) for shard in reversed(deps)]
                if change_manifest:
                    manifest_path.write_bytes(b" " + saved)
                if change_payload:
                    staged, = output.glob("*.part.*")
                    with staged.open("r+b") as f:
                        first = f.read(1)[0]
                        f.seek(0)
                        f.write(bytes([first ^ 1]))
                proc.stdin.close()
                code = proc.wait(timeout=20)
                if change_manifest or change_payload:
                    reason = b"cannot seal bundle index" if change_payload else b"does not match the pinned JSON"
                    assert code == 1 and reason in proc.stderr.read()
                    assert not dest.exists() and not list(output.glob("*.part.*"))
                    return None, acks
                assert code == 0, proc.stderr.read()
                return proc.stdout.read(), acks
            finally:
                manifest_path.write_bytes(saved)
                if proc.poll() is None:
                    proc.kill()

    if not move_sources:
        ingest(output / "changed-manifest.ple", change_manifest=True)
        ingest(output / "changed-payload.ple", change_payload=True)
        check_resume(command, checkpoint, output, manifest_pin, deps, classic)
    text, acks = ingest(bundle, move=move_sources)
    produced = json.loads(text)
    assert produced["source_manifest_sha256"] == manifest_pin
    for field in ("row_bytes", "payload_bytes", "layers", "index_sha256"):
        assert produced[field] == original_receipt[field]
    assert produced["file_sha256"] == digest(classic) == digest(bundle)
    assert bundle.read_bytes() == classic.read_bytes()
    status = bundle.stat()
    assert produced["file_bytes"] == status.st_size and produced["allocated_bytes"] == 512 * status.st_blocks
    assert not list(stage.iterdir()) and not list(output.glob("*.part.*"))
    print(json.dumps({"producer": produced["producer"], "sources": len(acks), "logical": status.st_size,
                      "allocated": 512 * status.st_blocks, "allocated_after_each": [x["bundle_allocated_bytes"] for x in acks]}))
    return bundle, text


def replay(cli, exporter, checkpoint, output, remove_sources):
    output.mkdir()
    model = json.loads((checkpoint / "config.json").read_bytes())["text_config"]
    manifest_pin, shards = layout_for(checkpoint, output / "layout")
    carries, bundle, receipt = (output / name for name in ("carries.f32", "table.ple", "table.json"))
    run([cli, "hidden", checkpoint, carries], row=ROW)
    receipt.write_bytes(run([exporter, "--export-ple", checkpoint, bundle, manifest_pin]))
    metadata = json.loads(receipt.read_bytes())
    assert metadata["source_manifest_sha256"] == manifest_pin
    original = carries.read_bytes()
    count = len(IDS) * model["hidden_size"] * model["hc_count"] * 4
    rows, eos = model["heads_per_ngram"], model["eos_token_id"]
    eos = eos[0] if isinstance(eos, list) else eos
    jobs = []
    for layer in metadata["layers"]:
        l = layer["layer"]
        assert l > 0
        base = [cli, "apply-layer", output / "layout", manifest_pin, str(l)]
        root = output / str(l)
        root.mkdir()
        carry = root / "in.f32"
        carry.write_bytes(original[(l - 1) * count:l * count])
        target = original[l * count:(l + 1) * count]
        moved = root / "carry.f32"
        legacy = root / "fragments"
        legacy.mkdir()
        deps = run([*base, "--deps"])
        raw = extract(cli, checkpoint, shards, deps, legacy)
        streamed = run([*base, "--deps", "--ple-bundle"])
        assert b".ngram_embedding.shard_" in deps and b".ngram_embedding.shard_" not in streamed
        pages = extract(cli, checkpoint, shards, streamed, root)
        expected = expected_reads(pages, layer, eos, metadata["row_bytes"], rows)
        jobs.append((base, carry, moved, target, raw, pages, expected))
    bundle, progressive = assemble(cli, checkpoint, output, manifest_pin, shards, bundle, metadata, remove_sources)
    receipt.write_bytes(progressive)
    receipt_pin = digest(receipt)
    if remove_sources:
        assert not any((checkpoint / shard).exists() for shard in shards)
    assert not list((output / "layout").glob("*.safetensors"))

    for base, carry, moved, target, raw, pages, expected in jobs:
        baseline = json.loads(run([*base, carry, moved, *raw], row=ROW))
        assert moved.read_bytes() == target
        moved.unlink()
        actual = json.loads(run([*base, carry, moved, "--ple-bundle", receipt_pin, receipt, bundle, *pages], row=ROW))
        assert moved.read_bytes() == target
        moved.unlink()
        assert actual["ple_table_tensor_bytes"] == baseline["ple_table_tensor_bytes"]
        assert actual["ple_hash_tensor_bytes"] == baseline["ple_hash_tensor_bytes"]
        assert actual["manifest_sha256"] == manifest_pin and actual["ple_receipt_sha256"] == receipt_pin
        assert (actual["ple_rows"], actual["ple_block_reads"], actual["ple_payload_read_bytes"]) == expected
        assert actual["ple_index_read_bytes"] == bundle.stat().st_size - metadata["payload_bytes"]
        assert actual["fragment_file_bytes"] < baseline["fragment_file_bytes"]
        if remove_sources:
            assert actual["ple_payload_read_bytes"] < actual["ple_table_tensor_bytes"]
        print(json.dumps({key: actual[key] for key in ("layer", "tokens", "carry_bytes", "ple_table_tensor_bytes",
                                                       "ple_rows", "ple_block_reads", "ple_payload_read_bytes",
                                                       "ple_index_read_bytes")}))

    base, carry, moved, _, _, pages, _ = jobs[0]
    wrong_source = output / "wrong-source.json"
    wrong_source.write_text(json.dumps({**metadata, "source_manifest_sha256": "0" * 64}))
    run([*base, carry, moved, "--ple-bundle", receipt_pin, wrong_source, bundle, *pages], row=ROW,
        error="does not match the pinned JSON")
    assert not moved.exists()
    run([*base, carry, moved, "--ple-bundle", digest(wrong_source), wrong_source, bundle, *pages], row=ROW,
        error="receipt does not identify this source manifest")
    assert not moved.exists()
    data = bytearray(bundle.read_bytes())
    corrupted = output / "corrupted.ple"
    block1 = metadata["layers"][0]["offset"]
    if len(jobs) == 2:
        block2 = metadata["layers"][1]["offset"]
        assert data[block1:block1 + BLOCK] != data[block2:block2 + BLOCK]
        data[block1:block1 + BLOCK], data[block2:block2 + BLOCK] = data[block2:block2 + BLOCK], data[block1:block1 + BLOCK]
        swapped_layout = output / "swapped.json"
        metadata["layers"].reverse()
        swapped_layout.write_text(json.dumps(metadata))
        run([*base, carry, moved, "--ple-bundle", digest(swapped_layout), swapped_layout, bundle, *pages], row=ROW,
            error="receipt extent does not match canonical layer")
        assert not moved.exists()
    else:
        data[block1] ^= 1
    corrupted.write_bytes(data)
    run([*base, carry, moved, "--ple-bundle", receipt_pin, receipt, corrupted, *pages], row=ROW,
        error="unreadable or unauthenticated table block")
    assert not moved.exists()
    data = bytearray(bundle.read_bytes())
    data[-1] ^= 1
    corrupted.write_bytes(data)
    run([*base, carry, moved, "--ple-bundle", receipt_pin, receipt, corrupted, *pages], row=ROW,
        error="truncated or unauthenticated bundle")
    assert not moved.exists()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("c2si", type=Path)
    parser.add_argument("test_tech", type=Path)
    parser.add_argument("vendor_tiny", type=Path)
    parser.add_argument("--scratch", type=Path, default=Path("build"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=args.scratch, prefix="layer-ple.") as contents:
        root = Path(contents)
        cli, exporter, original = args.c2si.resolve(), args.test_tech.resolve(), args.vendor_tiny.resolve()
        replay(cli, exporter, original, root / "vendor", False)
        doubled = root / "two-tables"
        make_two_tables(original, doubled)
        replay(cli, exporter, doubled, root / "two-table-replay", True)
