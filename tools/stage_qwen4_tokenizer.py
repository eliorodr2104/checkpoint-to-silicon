#!/usr/bin/env python3
"""Stage C2Si's text tokenizer from the pinned local Qwen4-35B-A3B tokenizer assets."""

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import tempfile


MODEL = "Qwen/Qwen4-35B-A3B"
REVISION = "e45bb9529f2e6c3f4c2c91984926a3e1619f296d"
SOURCE_ASSETS = {
    "config.json": (3831, "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba"),
    "tiktoken.model": (4827458, "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315"),
    "tokenizer_config.json": (7334, "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15"),
    "tokenizer-compat/tokenizer.json": (13305274, "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"),
}
BASE, TOTAL = 248_044, 248_320
CODEC_DIRECTORY = "c2si-tokenizer"
DECLARATION = {"version": 1, "directory": CODEC_DIRECTORY, "corpus": "ordinary"}


def require(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def pinned(directory, name):
    path = directory / name
    length, digest = SOURCE_ASSETS[name]
    require(path.is_file() and path.stat().st_size == length,
            f"{path}: missing or wrong size for {MODEL}@{REVISION}")
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == digest, f"{path}: SHA-256 differs from {MODEL}@{REVISION}")
    return data


def complete_codec(compat, rank_bytes, vendor, vocabulary, ordinary_count):
    """Check equivalence of the byte ranks and fill the protocol's reserved control IDs."""
    base_model = compat["model"]
    split, byte_level = compat["pre_tokenizer"]["pretokenizers"]
    require(vendor["tokenizer_class"] == "Qwen4Tokenizer" and
            split["pattern"]["Regex"] == vendor["pretokenize_regex"] and
            not byte_level["add_prefix_space"] and not byte_level["use_regex"] and
            compat["normalizer"] is None and base_model["type"] == "BPE" and base_model["ignore_merges"],
            "incompatible Qwen4 byte pre-tokenizer or BPE options")
    ranks = [None] * ordinary_count
    for line in rank_bytes.splitlines():
        spelling, number = line.split()
        rank = int(number)
        require(0 <= rank < ordinary_count and ranks[rank] is None, "invalid or repeated tiktoken rank")
        ranks[rank] = base64.b64decode(spelling, validate=True)

    # The GPT-2 byte-to-Unicode alphabet used by tokenizer.json.
    printable = {*range(33, 127), *range(161, 173), *range(174, 256)}
    byte_for = {chr(i): i for i in printable}
    byte_for.update((chr(256 + j), i) for j, i in enumerate(i for i in range(256) if i not in printable))
    vocab = base_model["vocab"]
    require(set(vocab.values()) == set(range(ordinary_count)) and len(vocab) == ordinary_count and
            all(ranks[rank] == bytes(byte_for[c] for c in name) for name, rank in vocab.items()),
            "tokenizer.json ordinary IDs do not match the tiktoken byte ranks")

    known = {int(i): item.copy() for i, item in vendor["added_tokens_decoder"].items()}
    require(all(ordinary_count <= i < vocabulary for i in known) and
            {i: {**item, "id": i} for i, item in known.items()} ==
            {item["id"]: item for item in compat["added_tokens"]}, "declared control IDs differ between the vendor assets")
    reserved = {"single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True}
    added = [{**known.get(i, {**reserved, "content": f"<|reserved_token_{i}|>"}), "id": i}
             for i in range(ordinary_count, vocabulary)]
    # Six vendor code markers have special=false in the display decoder. Keep that metadata;
    # all of these slots are still outside the ordinary ranks and require a typed control.
    require(len({item["content"] for item in added}) == len(added), "duplicate Qwen4 control token spelling")
    return {**compat, "added_tokens": added}


def encode(record):
    return (json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode()


def verify_if_exists(path, expected):
    if path.is_symlink() or path.exists():
        require(path.is_file() and not path.is_symlink() and path.read_bytes() == expected,
                f"{path}: existing file differs from the staged codec")
        return True
    return False


def publish(directory, codec, config):
    paths = {directory / CODEC_DIRECTORY / "tokenizer.json": encode(codec),
             directory / CODEC_DIRECTORY / "tokenizer_config.json": encode(config),
             directory / "tokenizer-source.json": encode(DECLARATION)}
    target = directory / CODEC_DIRECTORY
    require(not target.is_symlink() and (not target.exists() or target.is_dir()),
            f"{target}: expected a regular directory")
    if target.exists():
        require(set(target.iterdir()) <= paths.keys(), f"{target}: contains files outside the staged codec")
    missing = {path: data for path, data in paths.items() if not verify_if_exists(path, data)}
    if not missing:
        return
    target.mkdir(exist_ok=True)
    require(not target.is_symlink(), f"{target}: expected a regular directory")
    with tempfile.TemporaryDirectory(dir=directory, prefix=".c2si-tokenizer.") as temporary:
        for i, (path, data) in enumerate(missing.items()):
            # Publish the source declaration last. An interrupted write can be completed without overwriting files.
            staged = Path(temporary) / str(i)
            staged.write_bytes(data)
            try:
                os.link(staged, path)
            except FileExistsError:
                require(verify_if_exists(path, data), f"{path}: file changed during staging")


def stage(directory):
    config = json.loads(pinned(directory, "config.json"))
    require(config.get("model_type") == "qwen4_moe" and config["text_config"]["vocab_size"] == TOTAL,
            "unexpected Qwen4 text vocabulary")
    vendor = json.loads(pinned(directory, "tokenizer_config.json"))
    codec = complete_codec(json.loads(pinned(directory, "tokenizer-compat/tokenizer.json")),
                           pinned(directory, "tiktoken.model"), vendor, TOTAL, BASE)
    saved_config = {"c2si_chat_protocol": "qwen4-text-v1", "c2si_source": {"model": MODEL, "revision": REVISION},
                    **{key: vendor[key] for key in ("bos_token", "eos_token", "pad_token", "unk_token")}}
    publish(directory, codec, saved_config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help=f"local checkout at revision {REVISION}")
    args = parser.parse_args()
    try:
        stage(args.checkpoint)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"Qwen4 tokenizer staging: {error}\n")
    print(f"{args.checkpoint / CODEC_DIRECTORY}: {BASE:,} ordinary byte ranks and {TOTAL - BASE} controls ({REVISION})")


if __name__ == "__main__":
    main()
