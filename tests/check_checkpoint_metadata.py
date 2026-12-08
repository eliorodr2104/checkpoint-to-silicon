#!/usr/bin/env python3
"""Exercise metadata-only checkpoint inspection without loading a model."""

import argparse
import json
from pathlib import Path
import struct
import subprocess
import tempfile


def safetensors(path, descriptors, payload):
    header = json.dumps(descriptors).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + payload)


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

        config["text_config"].update(num_hidden_layers=2, ple_layer_ids=[2], ngram_size=2, heads_per_ngram=1,
                                     ple_embed_dim=128, split_ngram_parts=3)
        (folder / "config.json").write_text(json.dumps(config))
        parts = [part.replace("shard_0", f"shard_{i}") for i in range(3)]
        desc_a = {parts[2]: {"dtype": "BF16", "shape": [1, 128], "data_offsets": [0, 256]},
                  parts[0]: {"dtype": "BF16", "shape": [2, 128], "data_offsets": [256, 768]}}
        desc_b = {parts[1]: {"dtype": "BF16", "shape": [2, 128], "data_offsets": [0, 512]}}
        a_bytes = bytes([4] * 256 + [0] * 256 + [1] * 256)
        b_bytes = bytes([2] * 256 + [3] * 256)
        safetensors(a, desc_a, a_bytes)
        safetensors(b, desc_b, b_bytes)
        index.write_text(json.dumps({"weight_map": {parts[2]: a.name, parts[1]: b.name, parts[0]: a.name}}))
        assert "3 BF16 parts, 256 bytes per row" in inspect()
        if args.test_tech:
            lookup = subprocess.run([args.test_tech.resolve(), "--ple-rows", folder], check=True, capture_output=True,
                                    text=True, timeout=15)
            assert "checkpoint PLE manifest drives a BF16 lookup across both files" in lookup.stdout

        desc_b[parts[1]]["shape"] = [4, 64]  # same payload length, incompatible row width
        safetensors(b, desc_b, b_bytes)
        inspect("PLE: BF16 row geometry disagrees with config")
        desc_b[parts[1]]["shape"] = [2, 128]
        safetensors(b, desc_b, b_bytes)
        wrong_name = parts[0].replace("layers.1", "layers.0")
        desc_a[wrong_name] = desc_a.pop(parts[0])
        safetensors(a, desc_a, a_bytes)
        index.write_text(json.dumps({"weight_map": {parts[2]: a.name, parts[1]: b.name, wrong_name: a.name}}))
        inspect("PLE: wrong layer or missing/duplicate part")
        desc_a.pop(wrong_name)
        safetensors(a, desc_a, a_bytes[:256])
        index.write_text(json.dumps({"weight_map": {parts[2]: a.name, parts[1]: b.name}}))
        inspect("PLE: expected 3 table parts, found 2")

    print("checkpoint metadata: shard index, BF16/I64 extents, PLE bindings, malformed sources, gated execution")


if __name__ == "__main__":
    run()
