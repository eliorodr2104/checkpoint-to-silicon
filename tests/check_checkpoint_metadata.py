#!/usr/bin/env python3
"""Exercise metadata-only checkpoint inspection without loading a model."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
import tempfile


def safetensors(path, descriptors, payload):
    header = json.dumps(descriptors).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + payload)


def check_shard_extract(cli, directory):
    directory.mkdir()
    a = directory / "first.safetensors"
    b = directory / "second.safetensors"
    index = directory / "model.safetensors.index.json"
    output = directory / "selected.safetensors"
    first, gate, extra = "net.layers.0.key", 'net.layers.0."gate"', "net.layers.1.key"
    layout = {first: {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]},
              gate: {"dtype": "I64", "shape": [], "data_offsets": [8, 16]},
              extra: {"dtype": "F32", "shape": [1], "data_offsets": [16, 20]}}
    payload = bytes(range(20))
    safetensors(a, layout, payload)
    original = a.read_bytes()
    pinned = sha256(original).hexdigest()
    weight_map = {name: a.name for name in layout} | {"net.layers.0.value": b.name}
    index.write_text(json.dumps({"weight_map": weight_map}))

    def extract(*names, digest=pinned, error=None):
        return cli("extract-shard", index, a.name, digest, output, *names, error=error)

    assert not b.exists()
    receipt = json.loads(extract(gate, first))
    subset = output.read_bytes()
    assert receipt == {"source_sha256": pinned, "fragment_sha256": sha256(subset).hexdigest(),
                       "fragment_bytes": len(subset)}
    offset = 8 + struct.unpack("<Q", subset[:8])[0]
    descriptors = json.loads(subset[8:offset])
    assert descriptors.pop("__metadata__") == {"c2si_source_shard": a.name, "c2si_source_sha256": pinned}
    assert list(descriptors) == [gate, first]
    assert descriptors[gate] == dict(layout[gate], data_offsets=[0, 8])
    assert descriptors[first] == dict(layout[first], data_offsets=[8, 16])
    assert subset[offset:] == payload[8:16] + payload[:8]
    assert cli("extract-shard", index, a.name, pinned, output, first, error="must be a new file") == ""
    assert output.read_bytes() == subset
    assert a.read_bytes() == original and not b.exists()
    output.unlink()

    groups = directory / "groups.json"
    second = directory / "second.fragment"
    request = [{"output": str(output), "tensors": [gate, first]}, {"output": str(second), "tensors": [first]}]

    def batch(entries, pin=pinned, error=None):
        groups.write_text(json.dumps(entries))
        return cli("extract-shard", "--batch", index, a.name, pin, groups, error=error)

    receipts = [json.loads(line) for line in batch(request).splitlines()]
    assert receipts[0] == receipt and output.read_bytes() == subset
    second_bytes = second.read_bytes()
    second.unlink()
    output.unlink()
    assert json.loads(extract(first)) == receipts[1] and output.read_bytes() == second_bytes
    output.unlink()
    batch([request[0], request[0]], error="duplicate output")
    batch([request[0], dict(request[1], tensors=["net.layers.0.value"])], error="is not indexed in")
    batch(request, pin="0" * 64, error="SHA-256 does not match")
    batch([dict(request[0], tensors=[first + "\0extra"])], error="invalid tensor name")
    assert not output.exists() and not second.exists() and not list(directory.glob("*.part.*"))

    extract(first, first, error="duplicate tensor")
    extract("net.layers.0.value", error="is not indexed in")
    replacement = directory / "replacement.safetensors"
    safetensors(replacement, layout, b"\0" * len(payload))
    replacement.replace(a)
    extract(first, error="SHA-256 does not match")
    alternate_pin = sha256(a.read_bytes()).hexdigest()
    alternate = json.loads(extract(gate, first, digest=alternate_pin))
    different = output.read_bytes()
    assert len(different) == len(subset) and alternate["fragment_sha256"] == sha256(different).hexdigest()
    assert alternate["fragment_sha256"] != receipt["fragment_sha256"]
    alternate_descriptors = json.loads(different[8:offset])
    assert alternate_descriptors.pop("__metadata__")["c2si_source_sha256"] == alternate_pin
    assert alternate_descriptors == descriptors and different[offset:] == bytes(16)
    output.unlink()
    safetensors(a, {**layout, extra: dict(layout[extra], data_offsets=[17, 21])}, payload + b"\0")
    extract(first, digest=sha256(a.read_bytes()).hexdigest(), error="gap or overlap in tensor extents")
    duplicate = json.dumps(layout)[:-1] + ", " + json.dumps({first: layout[first]})[1:]
    a.write_bytes(struct.pack("<Q", len(duplicate)) + duplicate.encode() + payload)
    extract(first, digest=sha256(a.read_bytes()).hexdigest(), error="duplicate header key")
    a.write_bytes(original)
    index.write_text('{"weight_map": ' + json.dumps(weight_map)[:-1] + ", " + json.dumps({first: a.name})[1:] + "}")
    extract(first, error="duplicate weight_map tensor")
    index.write_text(json.dumps({"weight_map": weight_map | {"absent": a.name}}))
    extract(first, error="missing tensors from the shard index")
    assert not output.exists() and not list(directory.glob("*.part.*"))

    # A later shard of the same layer can be processed after the first has left staging.
    index.write_text(json.dumps({"weight_map": weight_map}))
    a.unlink()
    value = {"net.layers.0.value": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]}}
    safetensors(b, value, payload[:8])
    second_pin = sha256(b.read_bytes()).hexdigest()
    last = json.loads(cli("extract-shard", index, b.name, second_pin, output, *value))
    selected = output.read_bytes()
    assert last == {"source_sha256": second_pin, "fragment_sha256": sha256(selected).hexdigest(),
                    "fragment_bytes": len(selected)}
    offset = 8 + struct.unpack("<Q", selected[:8])[0]
    descriptors = json.loads(selected[8:offset])
    assert descriptors.pop("__metadata__") == {"c2si_source_shard": b.name, "c2si_source_sha256": second_pin}
    assert descriptors == value and selected[offset:] == payload[:8]


def vendor_row_indices(tokens, eos, multipliers, sizes, offsets):
    # Scalar oracle for Qwen4MoeTextNGramEmbedding at Transformers cff9901, independent of the C rolling state.
    heads_per = len(sizes) // (len(multipliers) - 1)
    for pos in range(len(tokens)):
        start = 1 + max((prev for prev in range(pos) if tokens[prev] == eos), default=-1)
        history = [tokens[pos - lag] if pos - lag >= start else eos for lag in range(len(multipliers))]
        for order in range(2, len(multipliers) + 1):
            mixed = 0
            for value, multiplier in zip(history[:order], multipliers):
                mixed ^= value * multiplier
            for head in range((order - 2) * heads_per, (order - 1) * heads_per):
                yield offsets[head] + mixed % sizes[head]


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("test_tech", nargs="?", type=Path)
    args = parser.parse_args()
    binary = args.binary.resolve()

    def cli(*command, error=None):
        result = subprocess.run([binary, *command], capture_output=True, text=True, timeout=15)
        if error is None:
            assert result.returncode == 0, result.stderr
        else:
            assert result.returncode == 1 and error in result.stderr, result
        return result.stdout

    with tempfile.TemporaryDirectory(dir=binary.parent, prefix="checkpoint-metadata-") as temporary:
        folder = Path(temporary)
        check_shard_extract(cli, folder / "subset")
        config = {"model_type": "qwen4_moe", "text_config": {"model_type": "qwen4_moe_text"}}
        (folder / "config.json").write_text(json.dumps(config))
        part = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
        multipliers = "model.language_model.layers.1.ple.ple_embedding.layer_multipliers"
        head = "lm_head.weight"
        a, b = folder / "part-a.safetensors", folder / "part-b.safetensors"
        desc_a = {multipliers: {"dtype": "I64", "shape": [3], "data_offsets": [512, 536]},
                  part: {"dtype": "BF16", "shape": [2, 128], "data_offsets": [0, 512]}}
        desc_b = {head: {"dtype": "BF16", "shape": [2, 4], "data_offsets": [0, 16]}}
        index = folder / "model.safetensors.index.json"

        def weight_map(**changes):
            tensors = {part: a.name, multipliers: a.name, head: b.name}
            tensors.update(changes)
            index.write_text(json.dumps({"weight_map": tensors}))

        def inspect(error=None):
            return cli("inspect", folder, "--metadata-only", error=error)

        safetensors(a, desc_a, bytes(536))
        safetensors(b, desc_b, bytes(16))
        weight_map()
        good = inspect()
        assert "scope        safetensors metadata only" in good
        assert "text_type    qwen4_moe_text" in good
        assert "3 in 2 file(s), 552 data bytes" in good
        assert "forward unchecked, lowering unchecked" in good

        cli("inspect", folder, error='no recipe for model_type "qwen4_moe"')
        cli("compile", folder, "-o", folder / "bin", error='no recipe for model_type "qwen4_moe"')
        plan = folder / "bits.json"
        plan.write_text("{}")
        cli("lower", folder, plan, "-o", folder / "lowered", error='no recipe for model_type "qwen4_moe"')
        assert not (folder / "bin").exists() and not (folder / "lowered").exists()

        weight_map(**{head: "../part-b.safetensors"})
        inspect("invalid weight_map file name")
        weight_map(**{head: "missing.safetensors"})
        inspect("cannot open regular safetensors file")
        weight_map(**{head: a.name})
        inspect("missing tensors from the shard index")
        weight_map()

        b.write_bytes(struct.pack("<Q", 2) + b"{]")
        inspect("bad header")
        b.write_bytes(struct.pack("<Q", 200) + b"{}")
        inspect("header length 200 past the end")
        safetensors(b, desc_b, bytes(15))
        inspect("data outside the file")
        safetensors(b, desc_b, bytes(17))
        inspect("trailing data after tensor extents")

        direct = folder / "model.safetensors"
        safetensors(direct, desc_b, bytes(16))
        assert "1 in 1 file(s), 16 data bytes" in inspect()

        vision = {"model.visual.patch_embed.proj.weight": {"dtype": "BF16", "shape": [3, 2, 2, 2, 2], "data_offsets": [0, 96]}}
        safetensors(direct, vision, bytes(96))
        assert "1 in 1 file(s), 96 data bytes" in inspect()
        tensor = vision["model.visual.patch_embed.proj.weight"]
        tensor["shape"] = [1, 3, 2, 2, 2, 2]
        safetensors(direct, vision, bytes(96))
        inspect("bad shape")
        tensor["shape"] = [1 << 52, 1 << 12, 1, 1, 1]
        safetensors(direct, vision, bytes(96))
        inspect("shape size overflow")

        known = {"model_type": "llama", "hidden_size": 8, "intermediate_size": 16, "vocab_size": 16,
                 "num_hidden_layers": 1, "num_attention_heads": 1, "max_position_embeddings": 32,
                 "tie_word_embeddings": True}
        (folder / "config.json").write_text(json.dumps(known))
        shapes = {"model.embed_tokens.weight": [16, 8], "model.norm.weight": [8]}
        shapes.update({f"model.layers.0.{name}.weight": shape for name, shape in
                       [("input_layernorm", [8]), ("post_attention_layernorm", [8]),
                        ("self_attn.q_proj", [8, 8]), ("self_attn.k_proj", [8, 8]),
                        ("self_attn.v_proj", [8, 8]), ("self_attn.o_proj", [8, 8]),
                        ("mlp.gate_proj", [16, 8]), ("mlp.up_proj", [16, 8]), ("mlp.down_proj", [8, 16])]})
        descriptors, end = {}, 0
        for name, shape in shapes.items():
            end_next = end + 2 * shape[0] * (shape[1] if len(shape) == 2 else 1)
            descriptors[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [end, end_next]}
            end = end_next
        safetensors(direct, descriptors, bytes(end))
        assert f"{len(shapes)} in 1 file(s), {end} data bytes" in inspect()
        standard = cli("inspect", folder)
        assert "tied with the head" in standard and "metadata only" not in standard
        direct.unlink()

        config["text_config"].update(num_hidden_layers=2, ple_layer_ids=[2], ngram_size=3, heads_per_ngram=2,
                                     ple_embed_dim=512, split_ngram_parts=3, vocab_size=1 << 31, eos_token_id=[7, 11])
        (folder / "config.json").write_text(json.dumps(config))
        parts = [part.replace("shard_0", f"shard_{i}") for i in range(3)]
        offsets_name = multipliers.replace("layer_multipliers", "ngram_heads_offsets")
        sizes_name = multipliers.replace("layer_multipliers", "ngram_heads_vocab_sizes")
        desc_a = {parts[2]: {"dtype": "BF16", "shape": [14, 128], "data_offsets": [0, 3584]},
                  multipliers: {"dtype": "I64", "shape": [3], "data_offsets": [3584, 3608]},
                  parts[0]: {"dtype": "BF16", "shape": [8, 128], "data_offsets": [3608, 5656]},
                  offsets_name: {"dtype": "I64", "shape": [4], "data_offsets": [5656, 5688]}}
        desc_b = {sizes_name: {"dtype": "I64", "shape": [4], "data_offsets": [0, 32]},
                  parts[1]: {"dtype": "BF16", "shape": [10, 128], "data_offsets": [32, 2592]}}
        weights = [(1 << 32) - n for n in (1, 7, 65)]
        sizes = [3, 5, 7, 11]
        offsets = [0, 3, 8, 15]
        a_bytes = (b"".join(bytes([row]) * 256 for row in range(18, 32)) + struct.pack("<3q", *weights)
                   + b"".join(bytes([row]) * 256 for row in range(8)) + struct.pack("<4q", *offsets))
        b_bytes = struct.pack("<4q", *sizes) + b"".join(bytes([row]) * 256 for row in range(8, 18))
        safetensors(a, desc_a, a_bytes)
        safetensors(b, desc_b, b_bytes)

        def reindex():
            index.write_text(json.dumps({"weight_map": {name: path for path, desc in
                                                       ((a.name, desc_a), (b.name, desc_b)) for name in desc}}))

        def lookup(error=None):
            ids = [6, (1 << 31) - 1, 7, 7, 11, 0, 3, 5, 7, 8, 1, 2]
            full = list(vendor_row_indices(ids, 7, weights, sizes, offsets))
            packed = [row for segment in (ids[:5], ids[5:])
                      for row in vendor_row_indices(segment, 7, weights, sizes, offsets)]
            assert full != packed
            serialized = " ".join(str(value) for value in [*ids, *full, *packed]) + "\n"
            result = subprocess.run([args.test_tech.resolve(), "--ple-rows", folder], input=serialized,
                                    capture_output=True, text=True, timeout=15)
            if error is None:
                assert result.returncode == 0, result.stderr
                assert "agree with the oracle and fetch the BF16 rows" in result.stdout
            else:
                assert result.returncode == 1 and error in result.stderr, result

        reindex()
        assert "3 BF16 parts, 256 bytes per row" in inspect()
        if args.test_tech:
            lookup()
            safetensors(a, desc_a, a_bytes[:3584] + struct.pack("<q", -1) + a_bytes[3592:])
            assert "3 BF16 parts, 256 bytes per row" in inspect()
            lookup("negative I64 parameter")
            safetensors(a, desc_a, a_bytes[:3584] + struct.pack("<q", (1 << 63) - 1) + a_bytes[3592:])
            lookup("multiplier exceeds signed hash range")
            safetensors(a, desc_a, a_bytes)
            safetensors(b, desc_b, struct.pack("<q", 40) + b_bytes[8:])
            lookup("head 0 exceeds table")
            safetensors(b, desc_b, b_bytes)

            # Add the same storage geometry at layer zero without reusing its file extents.
            for path, desc, payload in ((a, desc_a, a_bytes), (b, desc_b, b_bytes)):
                extra = {}
                for name, metadata in desc.items():
                    assert "layers.1." in name
                    extra[name.replace("layers.1.", "layers.0.")] = {
                        **metadata, "data_offsets": [at + len(payload) for at in metadata["data_offsets"]]
                    }
                desc.update(extra)
                safetensors(path, desc, payload + payload)
            config["text_config"]["ple_layer_ids"] = [2, 1]
            (folder / "config.json").write_text(json.dumps(config))
            reindex()
            cut = subprocess.run([args.test_tech.resolve(), "--ple-cut", folder], capture_output=True, text=True, timeout=15)
            assert cut.returncode == 0, cut.stderr
            for path, desc, payload in ((a, desc_a, a_bytes), (b, desc_b, b_bytes)):
                for name in list(desc):
                    if "layers.0." in name:
                        del desc[name]
                safetensors(path, desc, payload)
            config["text_config"]["ple_layer_ids"] = [2]
            (folder / "config.json").write_text(json.dumps(config))
            reindex()


        desc_b[parts[1]]["shape"] = [20, 64]  # same payload length, incompatible row width
        safetensors(b, desc_b, b_bytes)
        inspect("PLE: BF16 row geometry disagrees with config")
        desc_b[parts[1]]["shape"] = [10, 128]
        desc_b[sizes_name]["dtype"] = "F64"
        safetensors(b, desc_b, b_bytes)
        inspect("PLE: invalid or duplicate I64 parameter")
        desc_b[sizes_name]["dtype"] = "I64"
        safetensors(b, desc_b, b_bytes)
        wrong_name = parts[0].replace("layers.1", "layers.0")
        desc_a[wrong_name] = desc_a.pop(parts[0])
        safetensors(a, desc_a, a_bytes)
        reindex()
        inspect("PLE: wrong layer or missing/duplicate part")
        desc_a["unrelated"] = desc_a.pop(wrong_name)
        safetensors(a, desc_a, a_bytes)
        reindex()
        inspect("PLE: expected 3 table parts, found 2")
        desc_a[parts[0]] = desc_a.pop("unrelated")
        desc_a["unrelated"] = desc_a.pop(offsets_name)
        safetensors(a, desc_a, a_bytes)
        reindex()
        inspect("missing I64 parameter ngram_heads_offsets")

    print("checkpoint metadata: shard index, BF16/I64 extents, PLE hash lookups, malformed sources, gated execution")


if __name__ == "__main__":
    run()
