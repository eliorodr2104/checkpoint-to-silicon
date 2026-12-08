#!/usr/bin/env python3
"""Compare classic and detached C2Si gates on a generated checkpoint and mock native scorer."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


DOMAINS = ("en", "it")
VOCAB, WIDTH, CONTEXT = 17, 64, 512


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value) + "\n")


def pin(path):
    return f"{sha(path)}:{path}"


def checkpoint(path):
    path.mkdir()
    write_json(path / "config.json", dict(
        model_type="qwen2", architectures=["Qwen2ForCausalLM"], hidden_size=WIDTH,
        intermediate_size=WIDTH, num_hidden_layers=1, num_attention_heads=1,
        num_key_value_heads=1, head_dim=WIDTH, vocab_size=VOCAB, max_position_embeddings=CONTEXT,
        hidden_act="silu", rms_norm_eps=1e-6, rope_theta=10000, tie_word_embeddings=True,
        fixture_path=str(path),
    ))
    write_json(path / "generation_config.json", {"eos_token_id": 16})
    write_json(path / "tokenizer-source.json", dict(version=1, directory="codec", corpus="ordinary"))
    codec = path / "codec"
    codec.mkdir()
    write_json(codec / "tokenizer.json", {"fixture": "uses explicit IDs"})
    write_json(codec / "tokenizer_config.json", {"fixture": "metadata only"})
    p = "model.layers.0."
    tensors = {
        "model.embed_tokens.weight": (VOCAB, WIDTH),
        "model.norm.weight": (WIDTH,),
        p + "input_layernorm.weight": (WIDTH,),
        p + "post_attention_layernorm.weight": (WIDTH,),
        **{p + f"self_attn.{op}_proj.weight": (WIDTH, WIDTH) for op in "qkvo"},
        **{p + f"self_attn.{op}_proj.bias": (WIDTH,) for op in "qkv"},
        **{p + f"mlp.{op}_proj.weight": (WIDTH, WIDTH) for op in ("gate", "up", "down")},
    }
    for i, entries in enumerate((list(tensors.items())[::2], list(tensors.items())[1::2]), 1):
        header, data = {}, bytearray()
        for name, shape in entries:
            count = shape[0] * (shape[1] if len(shape) == 2 else 1)
            begin = len(data)
            data.extend((b"\x80\x3f" if "norm" in name else b"\0\0") * count)
            header[name] = dict(dtype="BF16", shape=shape, data_offsets=[begin, len(data)])
        name = f"model-{i:05}-of-00002.safetensors"
        text = json.dumps(header).encode()
        text += b" " * (-len(text) % 8)
        (path / name).write_bytes(struct.pack("<Q", len(text)) + text + data)
        if i == 1:
            index = {name_: name for name_, _ in entries}
        else:
            index.update({name_: name for name_, _ in entries})
    write_json(path / "model.safetensors.index.json", {"weight_map": index})


def fake_candidate(path, mask, experts, ple):
    info = dict(vocab_size=VOCAB, readout_rows=VOCAB, context_limit=CONTEXT,
                readout_mask_sha256=mask, expert_file_bytes=experts, ple_file_bytes=ple)
    path.write_text(f"""#!{sys.executable}
import json, math, os, sys
if sys.argv[1:] == ["info"]:
    print({json.dumps(json.dumps(info))})
else:
    assert sys.argv[1:] == ["score"]
    assert os.path.isfile(os.environ["MODEL_SCORE_TOP"])
    rows = [line.split() for line in sys.stdin]
    with open(os.environ["TEST_GATE_CALLS"], "a") as log:
        print(os.getenv("MODEL_SCORE_STEP", "prefill"), len(rows), file=log)
    for row in rows:
        assert len(row) == {CONTEXT + 1} and row[0] == "{CONTEXT}"
        print("ROW", ({CONTEXT}-1)*math.log({VOCAB}), {CONTEXT}-1, 0, {CONTEXT}-1)
""")
    path.chmod(0o700)


def run_test(c2si, root, cache):
    original, rows, binary, teacher = (root / name for name in ("source", "rows", "candidate", "teacher.bin"))
    report, calls = root / "report.json", root / "calls"
    checkpoint(original)
    rows.mkdir()
    for i, domain in enumerate(DOMAINS):
        (rows / f"{domain}.ids").write_text("".join(
            f"{CONTEXT} " + " ".join(str((i + r + t) % VOCAB) for t in range(CONTEXT)) + "\n" for r in range(64)))
    env = {k: v for k, v in os.environ.items() if not k.startswith(("MODEL_", "MODELC_", "QWEN_"))}
    env.update(MODELC_THREADS="1", VECLIB_MAXIMUM_THREADS="1", MODELC_TMPDIR=str(root), TEST_GATE_CALLS=str(calls))

    def run(*args, expected=0, diagnostic="", overrides=None):
        result = subprocess.run([c2si, *args], env=dict(env, **(overrides or {})),
                                capture_output=True, text=True, timeout=30)
        assert result.returncode == expected and diagnostic in result.stderr, result
        return json.loads(result.stdout) if result.stdout else None

    exported = run("gate-teacher", original, teacher, "--gate-rows", rows)
    assert exported == dict(teacher_sha256=sha(teacher), teacher_rows_scored_per_language=64)
    raw = teacher.read_bytes()
    length, = struct.unpack_from("<I", raw)
    manifest = json.loads(raw[4:4 + length])
    mask = hashlib.sha256(struct.pack("<II", 1, VOCAB) + bytes([1]) * VOCAB).hexdigest()
    assets = dict(experts=b"fixture experts", ple=b"fixture PLE")
    fake_candidate(binary, mask, *(len(assets[name]) for name in ("experts", "ple")))
    for name, contents in assets.items():
        binary.with_suffix(f".{name}").write_bytes(contents)
    metadata = {name: original / name for name in ("config.json", "generation_config.json")}
    metadata.update({name: original / "codec" / name for name in ("tokenizer.json", "tokenizer_config.json")})
    for name, path in metadata.items():
        binary.with_suffix(f".{name}").write_bytes(path.read_bytes())
    hashes = dict(binary=sha(binary), checkpoint=manifest["checkpoint_sha256"], checkpoint_index=manifest["index_sha256"])
    hashes.update({name: sha(binary.with_suffix(f".{name}")) for name in (*metadata, *assets)})
    receipt = dict(
        gate_binding=dict(version=1, domain_mask=3, context_limit=CONTEXT, source_readout=VOCAB,
                          prefill_rows=64, decode_rows=16, tokens_per_row=512, reference_top=16),
        tokenizer=dict(corpus="ordinary", fingerprint_sha256=manifest["tokenizer_fingerprint_sha256"]),
        vocabulary=dict(tokens=VOCAB, readout_rows=VOCAB), languages=DOMAINS, ple_file_bytes=len(assets["ple"]),
        workload_cohorts=dict(version=1, gate_ids_sha256=manifest["gate_ids_sha256"], gate_rows_per_domain=64,
                              gate_tokens_per_row=512),
        search_cohort=dict(version=1, readout_mask_sha256=mask), sha256=hashes,
    )
    write_json(report, receipt)
    pinned_teacher, pinned_report = pin(teacher), pin(report)
    args = ("gate", "--teacher", pinned_teacher, binary, "--candidate-report", pinned_report)
    cache_record = cache / f"gate-{manifest['reference_key']}.bin"
    assert not cache_record.exists()
    try:
        ordinary = run("gate", original, binary, "--gate-rows", rows)
    finally:
        cache_record.unlink(missing_ok=True)
    original.rename(root / "retired-source")
    detached = run(*args)
    assert calls.read_text().splitlines() == ["prefill 64", "prefill 64", "1 16", "1 16"] * 2
    assert detached["gate_teacher"] == dict(teacher_source="pinned_export", teacher_rows_scored_per_language=0)
    del detached["gate_teacher"], ordinary["gate_teacher"]
    assert detached.pop("gate_provenance") == dict(teacher_sha256=sha(teacher), candidate_report_sha256=sha(report))
    assert detached == ordinary
    before = calls.read_bytes()

    for file in (teacher, report, binary, *(binary.with_suffix(f".{name}") for name in (*metadata, *assets))):
        contents = file.read_bytes()
        file.write_bytes(bytes([contents[0] ^ 1]) + contents[1:])
        run(*args, expected=1, diagnostic="SHA-256 mismatch")
        file.write_bytes(contents)

    def wrong(path, value, diagnostic):
        edited = json.loads(json.dumps(receipt))
        target = edited
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
        write_json(report, edited)
        run(*args[:-1], pin(report), expected=1, diagnostic=diagnostic)
        write_json(report, receipt)

    wrong(("sha256", "checkpoint"), list(reversed(hashes["checkpoint"])), "ordered checkpoint shard")
    wrong(("sha256", "checkpoint_index"), "0" * 64, "source config, checkpoint index or tokenizer differs")
    wrong(("gate_binding", "domain_mask"), 7, "domain mask")
    wrong(("gate_binding", "decode_rows"), 2, "gate protocol")
    wrong(("gate_binding", "context_limit"), CONTEXT - 1, "candidate context")
    wrong(("search_cohort", "readout_mask_sha256"), "0" * 64, "candidate effective readout mask")
    wrong(("workload_cohorts", "gate_ids_sha256"), "0" * 64, "gate cohort differs")
    run(*args, expected=1, diagnostic="full gate protocol", overrides={"MODELC_GATE_PARITY": "1"})
    run(*args, expected=1, diagnostic="attested expert file", overrides={"MODEL_EXPERT_FILE": str(binary)})
    bad = root / "bad-teacher.bin"
    changed = bytearray(raw)
    changed[4 + length] ^= 1
    bad.write_bytes(changed)
    run(*args[:2], pin(bad), *args[3:], expected=1, diagnostic="rows do not match")
    assert calls.read_bytes() == before and not list(root.glob("modelc-detached-gate-*"))
    print("Classic and detached 64/16 gate results are identical; altered inputs failed before scoring.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--c2si", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True, help="existing private APFS scratch directory on the same volume")
    parser.add_argument("--cache", type=Path, required=True, help="compiler's build/cache directory for legacy gate cleanup")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="detached-gate-", dir=args.work.resolve()) as directory:
        run_test(args.c2si.absolute(), Path(directory), args.cache.resolve())


if __name__ == "__main__":
    main()
