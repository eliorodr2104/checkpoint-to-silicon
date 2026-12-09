#!/usr/bin/env python3
"""Stage Qwen4 text indexer operands from local BF16 shards and a pinned layout."""
import argparse
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
import subprocess
import tempfile

CHUNK = 1 << 20
MAX_HEADER = 100_000_000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def json_object(raw):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), "duplicate JSON member")
        return obj

    record = json.loads(raw, object_pairs_hook=unique)
    require(isinstance(record, dict), "expected a JSON object")
    return record


def read_pinned(path, pin):
    require(isinstance(pin, str) and re.fullmatch(r"[a-f0-9]{64}", pin), f"{path}: invalid SHA-256 pin")
    with path.open("rb") as stream:
        raw = stream.read(MAX_HEADER + 1)
    require(len(raw) <= MAX_HEADER and sha(raw) == pin, f"{path}: metadata size or digest differs from its pin")
    return raw


def shard_header(stream, size):
    prefix = stream.read(8)
    require(len(prefix) == 8, "truncated safetensors prefix")
    length, = struct.unpack("<Q", prefix)
    require(0 < length <= MAX_HEADER and length <= size - 8, "invalid safetensors header extent")
    header = stream.read(length)
    require(len(header) == length, "truncated safetensors header")
    return prefix, header


def extent(tensor, shape, available):
    require(tensor["dtype"] == "BF16" and tensor["shape"] == shape, "QSA operand dtype or shape does not match config")
    start, end = tensor["data_offsets"]
    require(type(start) is int and type(end) is int and 0 <= start < end <= available
            and end - start == 2 * math.prod(shape), "invalid QSA BF16 operand extent")
    return start, end


def text_operands(config, owners):
    text = config["text_config"]
    require(config["model_type"] == "qwen4_moe" and text["model_type"] == "qwen4_moe_text",
            "expected the BF16 Qwen4 text checkpoint layout")
    layers = text["layer_types"]
    require(isinstance(layers, list) and len(layers) == text["num_hidden_layers"] and
            all(kind in ("linear_attention", "full_attention") for kind in layers), "invalid text layer list")
    heads, kv_heads, dim, width = (text[key] for key in ("indexer_n_heads", "indexer_kv_heads", "indexer_head_dim", "hidden_size"))
    require(all(type(n) is int and n > 0 for n in (heads, kv_heads, dim, width)) and kv_heads == 1,
            "unsupported QSA geometry")
    grouped = {}
    for layer, kind in enumerate(layers):
        if kind != "full_attention":
            continue
        key = f"model.language_model.layers.{layer}.self_attn.indexer."
        for suffix, shape in (("index_qk_proj.weight", [(heads + 1) * dim, width]),
                              ("q_layernorm.weight", [dim]), ("k_layernorm.weight", [dim])):
            name = key + suffix
            shard = owners[name]
            require(re.fullmatch(r"[A-Za-z0-9_.-]+[.]safetensors", shard), "invalid local shard basename")
            grouped.setdefault(shard, {})[name] = shape
    require(grouped, "the layout has no full-attention QSA tensors")
    return grouped


def fragment_hashes(path, shapes, origin, receipt):
    blob = hashlib.sha256()
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        require(size == receipt["fragment_bytes"], "fragment size differs from extractor receipt")
        prefix, header = shard_header(stream, size)
        blob.update(prefix)
        blob.update(header)
        metadata = json_object(header)
        require(metadata.pop("__metadata__") == origin and metadata.keys() == shapes.keys(),
                "fragment tensors or source identity differ from the request")
        extents = {name: extent(metadata[name], shape, size - stream.tell()) for name, shape in shapes.items()}
        ranges = sorted((start, end, name) for name, (start, end) in extents.items())
        hashes, position = {}, 0
        for start, end, name in ranges:
            require(start == position, "compact extents are not contiguous")
            digest = hashlib.sha256()
            while position < end:
                chunk = stream.read(min(CHUNK, end - position))
                require(chunk, "truncated compact tensor")
                digest.update(chunk)
                blob.update(chunk)
                position += len(chunk)
            hashes[name] = digest.hexdigest()
        require(stream.tell() == size and not stream.read(1) and blob.hexdigest() == receipt["fragment_sha256"],
                "fragment checksum differs from extractor receipt")
    return hashes


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish(staged, output):
    # APFS exclusive rename, as used by the compiler's staged linker.
    rename = ctypes.CDLL(None, use_errno=True).renamex_np
    rename.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(os.fsencode(staged), os.fsencode(output), 4):  # RENAME_EXCL
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), output)
    sync_directory(output.parent)


def stage(compiler, layout, pin, shard_dir, output):
    layout, shard_dir = layout.resolve(), shard_dir.resolve()
    output = output.parent.resolve() / output.name
    require(not output.exists() and not output.is_symlink(), f"{output}: expected a new output directory")
    manifest = json_object(read_pinned(layout / "shards.json", pin))
    require(manifest["schema"] == 1, "unsupported layout manifest")
    config = json_object(read_pinned(layout / "config.json", manifest["config_sha256"]))
    index = read_pinned(layout / "model.safetensors.index.json", manifest["index_sha256"])
    grouped = text_operands(config, json_object(index)["weight_map"])
    tensors, fragments = {}, {}
    with tempfile.TemporaryDirectory(prefix=".qsa-stage-", dir=output.parent) as tmp:
        tmp = Path(tmp)
        local, staged = tmp / "source", tmp / "package"
        local.mkdir()
        staged.mkdir()
        model_index = local / "model.safetensors.index.json"
        model_index.write_bytes(index)
        for shard, shapes in sorted(grouped.items()):
            record = manifest["shards"][shard]
            header = read_pinned(layout / "headers" / f"{shard}.json", record["header_sha256"])
            data = json_object(header)
            data_start = 8 + len(header)
            path = shard_dir / shard
            fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
            with os.fdopen(fd, "rb") as stream:
                info = os.fstat(stream.fileno())
                require(stat.S_ISREG(info.st_mode) and info.st_size == record["file_bytes"],
                        f"{path}: expected the original local shard size")
                _, actual = shard_header(stream, info.st_size)
                require(actual == header, f"{path}: source header differs from the pinned layout")
            (local / shard).symlink_to(path)
            destination = staged / shard
            source_sha = record["source_sha256"]
            completed = subprocess.run([compiler, "extract-shard", model_index, shard, source_sha, destination, *sorted(shapes)],
                                       stdout=subprocess.PIPE, check=True)
            result = json_object(completed.stdout)
            require(result["source_sha256"] == source_sha, f"{shard}: extractor source checksum differs")
            origin = dict(c2si_source_shard=shard, c2si_source_sha256=source_sha)
            hashes = fragment_hashes(destination, shapes, origin, result)
            for name, shape in shapes.items():
                begin, end = extent(data[name], shape, record["file_bytes"] - data_start)
                tensors[name] = dict(shard=shard, offset=data_start + begin, size=end - begin, sha256=hashes[name])
            fragments[shard] = dict(fragment_sha256=result["fragment_sha256"], source_sha256=source_sha,
                                    header_sha256=record["header_sha256"])
        data = (json.dumps(dict(layout_manifest_sha256=pin, tensors=tensors, fragments=fragments), sort_keys=True) + "\n").encode()
        with (staged / "receipt.json").open("xb") as file:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        sync_directory(staged)
        publish(staged, output)
    return f"{sha(data)}:{output / 'receipt.json'}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layout", type=Path, help="directory with the pinned config, index, headers and shards.json")
    parser.add_argument("manifest_sha256")
    parser.add_argument("local_shards", type=Path, help="directory with the original BF16 shards containing text QSA weights")
    parser.add_argument("output", type=Path, help="new directory for compact fragments and receipt")
    parser.add_argument("--c2si", type=Path, default=Path(__file__).resolve().parents[1] / "build/c2si")
    args = parser.parse_args()
    try:
        pin = stage(args.c2si.resolve(strict=True), args.layout, args.manifest_sha256, args.local_shards, args.output)
    except (OSError, KeyError, TypeError, ValueError, AttributeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Qwen4 index staging: {error}\n")
    print(pin)


if __name__ == "__main__":
    main()
