"""Run after make. Pass the context-512 fixture from tools/make_tiny_qwen4.py."""
import json
import math
import os
import re
from pathlib import Path
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile

import check_layer_quant as q
from check_layer_ple import split, run, digest
from check_qwen4_native import SETTINGS, NATIVE_MODE_LIMIT, logits, ids_bytes, score_scores
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.bench_ablation import embedded_payload


def stage(cli, tiny, work):
    # Double the fixture rank to one group. Repack the BF16 rows before fitting anything.
    source = work / "source"
    source.mkdir()
    cfg = json.loads((tiny / "config.json").read_bytes())
    assert cfg["text_config"]["hc_lowrank"] == 16 and cfg["text_config"]["hidden_size"] == 128
    cfg["text_config"]["hc_lowrank"] = 32
    (source / "config.json").write_text(json.dumps(cfg))
    for name in ("model.safetensors.index.json", "generation_config.json", "tokenizer.json"):
        shutil.copyfile(tiny / name, source / name)
    for shard in tiny.glob("*.safetensors"):
        assert shard.stat().st_size < 3 << 20
        header, data = split(shard)
        tensors, payload = json.loads(header), bytearray()
        for name, spec in tensors.items():
            if name == "__metadata__":
                continue
            start, end = spec["data_offsets"]
            raw = data[start:end]
            if ".input_mix_weight_" in name:
                spec["shape"][spec["shape"].index(16)] = 32
                if ".layers.0.attn_hyper_connection.input_mix_weight_down." in name:
                    # An outlier per group forces Q8 alongside the ordinary fixture's Q4.
                    raw = (b"\x80\x3d" + b"\x80\x3b" * 31) * 512
                elif "_down." in name:
                    raw *= 2
                else:
                    raw = b"".join(raw[i:i+32] * 2 for i in range(0, len(raw), 32))
            spec["data_offsets"] = [len(payload), len(payload) + len(raw)]
            payload.extend(raw)
        header = json.dumps(tensors).encode()
        header += b" " * (-len(header) % 8)
        (source / shard.name).write_bytes(struct.pack("<Q", len(header)) + header + payload)
    layout, manifest, shards, ple, bindings = q.stage_fixture(cli, source, work)
    lower = [cli, "lower-stages", layout, manifest]
    plan = work / "plan.json"
    plan.write_bytes(run([*lower, "--plan-uniform", "4"]))
    entries, previous, carry, bf = [], "-", "-", None
    for layer in ("embed", 0, 1, 2, 3, "head"):
        out = work / f"q-{layer}"
        run(q.stage_command(cli, layout, manifest, plan, ple, bindings, layer,
                            q.pinned(bf) if layer == "head" else previous, out), row=q.IDS)
        previous = q.pinned(out / "receipt.json")
        entries.append(previous)
        if layer != "head":
            data = work / f"bf-{layer}" / "carry.f32"
            data.parent.mkdir()
            raw = run([cli, "apply-layer", layout, manifest, str(layer), "--memory", "1", "--calibrate", carry, data,
                       *(["--after", q.pinned(bf)] if bf else []), *(ple if layer == 1 else []), *bindings[layer]], row=q.IDS)
            carry, bf = q.pinned(data), data.parent / "receipt.json"
            bf.write_bytes(raw)
    fragments = work / "fragments"
    fragments.mkdir()
    operands = q.extract(cli, source, shards, run([*lower, "--deps", "--ple-bundle"]), fragments)
    run([*lower, "--bits", q.pinned(plan), work / "lower", *ple, *operands], row=("\n".join(entries) + "\n").encode())


def compare(reference, candidate):
    peak = error = kl = 0
    for a, b in zip(reference, candidate, strict=True):
        peak = max(peak, *map(abs, a))
        error = max(error, *(abs(x-y) for x, y in zip(a, b, strict=True)))
        z = sum(map(math.exp, a))
        kl = max(kl, math.log(sum(map(math.exp, b))/z) + sum(math.exp(x)*(x-y)/z for x, y in zip(a, b)))
    print(f"max abs {error:.6g}, relative infinity norm {error/peak:.6g}, worst row KL {kl:.6g}")
    assert error < .02 and error/peak < .05 and kl < 1e-5


def check(cli, work):
    layout, lower = work / "layout", work / "lower"
    receipt = lower / "receipt.json"
    link = [cli, "link-staged", layout, digest(layout / "shards.json"), q.pinned(receipt)]
    weights = lower / "weights.bin"
    row = list(range(2, 66))
    ids = ids_bytes([row])
    times = {}

    def invoke(cmd, data=b"", reject=None, **settings):
        result = subprocess.run(cmd, input=data, capture_output=True, env=os.environ | settings, timeout=120)
        if reject:
            assert result.returncode == 1 and reject in result.stderr, result.stderr
        else:
            assert result.returncode == 0, result.stderr
        return result.stdout

    def model(name, *options, **settings):
        out = work / name
        ack = json.loads(invoke([*link, out, "--languages", "code", "--target", "m4", *options], **settings))
        assert digest(out / "model.json") == ack["candidate_report_sha256"]
        report = json.loads((out / "model.json").read_bytes())
        binary = out / "model"
        payload = embedded_payload(binary)
        assert payload["sha256"] == report["sha256"]["payload"]
        print(name, payload["bytes"], flush=True)
        return binary, payload

    mixed = ["--hyper", "mixed"]
    compact_env = dict(MODELC_HYPER_COMPACT="1")
    shared_env = dict(compact_env, MODELC_SHARED_COMPACT="1")
    # Settings are checked before anything is read: the pinned receipt of these links does not exist.
    absent = [*link[:-1], f"{'0' * 64}:{work / 'absent'}", work / "invalid"]
    invoke(absent, **compact_env, reject=b"MODELC_HYPER_COMPACT")
    invoke([*absent, *mixed], MODELC_HYPER_COMPACT="2", reject=b"MODELC_HYPER_COMPACT")
    invoke([*absent, *mixed], MODELC_SHARED_COMPACT="1", reject=b"MODELC_SHARED_COMPACT")
    invoke([*absent, *mixed], **compact_env, MODELC_SHARED_COMPACT="yes", reject=b"MODELC_SHARED_COMPACT")
    runtime = Path(__file__).resolve().parents[1] / "runtime/tech/moe.c"
    hooked = "MODEL_COMPACT_SHARED" in runtime.read_text()
    if not hooked:
        invoke([*absent, *mixed], **shared_env, reject=b"no packed shared expert")
    schedule = lower / "schedule.h"
    old = schedule.read_bytes()
    sealed = receipt.read_bytes()
    # A re-pinned but malformed layout must fail before publication.
    schedule.write_bytes(old.replace(b"struct hyper_w o1_", b"struct unknown o1_", 1))
    invalid = json.loads(sealed)
    invalid["files"]["schedule.h"]["sha256"] = digest(schedule)
    receipt.write_text(json.dumps(invalid))
    invoke([*link[:-1], q.pinned(receipt), work / "invalid", *mixed],
           MODELC_HYPER_COMPACT="1", reject=b"compact hyper:")
    if hooked:
        schedule.write_bytes(old.replace(b"struct shared_moe_w o", b"struct shared_moe_x o", 1))
        invalid["files"]["schedule.h"]["sha256"] = digest(schedule)
        receipt.write_text(json.dumps(invalid))
        invoke([*link[:-1], q.pinned(receipt), work / "invalid", *mixed], **shared_env, reject=b"compact shared:")
    assert not (work / "invalid").exists() and not list(work.glob("invalid.part.*"))
    schedule.write_bytes(old)
    receipt.write_bytes(sealed)
    base, original = model("default")
    paired, alternative = model("paired", *mixed)
    packed, compact = model("compact", *mixed, MODELC_HYPER_COMPACT="1")
    assert original == dict(bytes=weights.stat().st_size, sha256=digest(weights))
    assert json.loads(invoke([packed, "info"]))["compact_hyper"]
    invoke([packed, "info"], MODEL_HYPER_MIXED="0", reject=b"no BF16 fallback")
    # Account independently for all nine down/up pairs and eight Q8 injections.
    projection = 512 * 32
    injection = 512 * 4
    bf = (18 * projection + 8 * injection) * 2
    assert alternative["bytes"] == original["bytes"] + projection // 32 * (15*18 + 34)
    assert compact["bytes"] == original["bytes"] - bf + projection // 32 * (17*18 + 34) + 8 * injection // 32 * 34
    blob = packed.read_bytes()
    original_data = weights.read_bytes()
    reads = re.findall(rb"\{(\d+), (\d+), (\d+), (SIZE_MAX|\d+)\}", old)
    reads = [r for r in reads if int(r[1]) - int(r[0]) == 512 * 4]
    assert len(reads) == 9
    for _, down, up, inject in reads:
        for pos, count in [(down, projection), (up, projection), (inject, injection)]:
            if pos != b"SIZE_MAX":
                assert original_data[int(pos):int(pos)+count*2] not in blob
    binaries = [base, packed]
    if hooked:
        small, shared = model("shared", *mixed, **shared_env)
        # Gate, up and down of the four 128 x 128 shared experts: BF16 to a half scale and 32 bytes per group.
        matrix = 128 * 128
        assert compact["bytes"] - shared["bytes"] == 12 * (matrix * 2 - matrix // 32 * 34)
        assert json.loads((work / "shared/model.json").read_bytes())["shared_expert"] == "compact-q8g32-v1"
        blob = small.read_bytes()
        experts = [list(map(int, e)) for e in re.findall(rb"\{(\d+), (\d+), (\d+), (\d+)\}\}", old)]
        experts = [e for e in experts if e[1] - e[0] == e[2] - e[1] == matrix * 2]
        assert len(experts) == 4
        for *matrices, mix in experts:
            assert not any(original_data[pos:pos+matrix*2] in blob for pos in matrices)
            assert original_data[mix:mix+256] in blob
        binaries.append(small)
    else:
        print("shared experts: skipped, runtime/tech/moe.c has no MODEL_COMPACT_SHARED path")
    raw = invoke([base, "logits", "1"], ids)
    assert raw == invoke([paired, "logits", "1"], ids)
    result = invoke([packed, "logits", "1"], ids)
    assert result == invoke([packed, "logits", "1"], ids, MODEL_HYPER_MIXED="1")
    compare(logits(raw, [row])[0], logits(result, [row])[0])
    if hooked:
        compare(logits(raw, [row])[0], logits(invoke([small, "logits", "1"], ids), [row])[0])
    for binary in binaries:
        score = invoke([binary, "score"], ids)
        stepped = invoke([binary, "score"], ids, MODEL_SCORE_STEP="1")
        gap = abs(score_scores(score, [row])[0] - score_scores(stepped, [row])[0]) / (len(row) - 1)
        print(binary.parent.name, "prefill vs decode NLL/token gap", gap)
        assert gap < NATIVE_MODE_LIMIT
    order = [(base, {}), (paired, {"MODEL_HYPER_MIXED": "1"}), *((b, {}) for b in binaries[1:])]
    for binary, mode in order + order[::-1]:
        data = invoke([binary, "serve"], (b"generate 32\n" + ids) * 8, **mode)
        metrics = [json.loads(line[8:]) for line in data.splitlines() if line.startswith(b"METRICS ")]
        assert len(metrics) == 8
        times.setdefault(binary.parent.name, []).extend(m["decode_ms"]/m["decode_steps"] for m in metrics[1:])
    print("median ms/step", {name: statistics.median(values) for name, values in times.items()})


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir="build") as directory:
        work = Path(directory).resolve()
        for key in list(os.environ):
            if key.startswith(("MODELC_", "MODEL_", "QWEN_")):
                del os.environ[key]
        os.environ.update(SETTINGS, MODELC_TMPDIR=str(work), MODELC_MOE_WEIGHTING="2", MODELC_MOE_PRIOR="64",
                          MODEL_DELTANET_DIRECT_TOKENS="512", MODEL_REUSE="0")
        cli = Path("build/c2si").resolve()
        stage(cli, Path(sys.argv[1]).resolve(), work)
        check(cli, work)
