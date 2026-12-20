#!/usr/bin/env python3
"""A params.json hybrid checkpoint through the shared pipeline: quantize with explicit widths, lower, link, run.

The tiny Megatron-named fixture of check_hybrid_reference.py (its dimensions raised to the packed tiles and quantization
groups) is quantized at uniform 8-bit and at mixed low widths by build/test_hybrid_native, the C peer, which also writes
the shared FP32 reference's logits on the source and on the same quantized codes, and lowers. `c2si lower` must produce
the same payload; the linked native binary's logits must match the packed reference within the compiler search's
per-token agreement (tight), the C FP32 reference must match NumPy, and the packed logits stay near NumPy (loose).
Prefill, token steps and the direct DeltaNet scan must agree. Needs NumPy (PYTHON=build/certify-venv/bin/python).
"""
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile

try:
    import numpy as np
except ImportError:  # plain `make test` on a Python without NumPy, as check_hybrid_reference
    print("check_hybrid_native: SKIPPED (no NumPy in this Python)")
    sys.exit(0)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "tools"))
import check_hybrid_reference as h
from make_tiny_inkling import write_safetensors, write_tokenizer

# The fixtures (pattern, width, exact): the recurrent and FFN layers alone at the reference's width, and every stored-layer
# kind (the sparse-indexed attention, the latent MoE with its shared expert) at a width twice the experts' latent, so the
# latent is its own width. exact: through more layers the int8 activations' rounding moves this random fixture's short
# rows past the limit (0.083 nats on 6 tokens measured for M-ME at 8 bits) and a routing flip separates prefill from token
# steps (1.5e-3), so the per-row and mode agreements run on a second link that keeps the residual plane of every product
# input (RESIDUAL_INPUTS, about 16-bit activations: 8e-4 and 7e-5); the default link's long-row gap and top-1 are
# reported (M-*EME at 8 bits: 0.03 nats, 85%). The
# index's top-k is 2, so every row but the first tokens selects (MODEL_QSA=1: the sparse attention, off by default).
# agreed: the leading positions of each row where the C FP32 reference must equal NumPy (None: all). In M-*EME the long
# row's token 142 puts an attention input within 8e-7 of an E4M3 rounding midpoint, where float32 and float64 round to
# neighbours (as with the real weights, docs/design/nano-standardization.md); its later positions differ by up to 2e-3.
CASES = (("M-", 64, False, None), ("M-*EME", 128, True, 142))
PATTERN = CASES[0][0]
# The block-scaled matrices round their inputs to E4M3 (P["quantization"]): a rounding step is 1/8 of a value, so any
# difference before it (the int8 or 16-bit activations, the summation order of prefill against token steps) moves
# whole steps and, through this random fixture's top-k routing and index selections, whole nats on some positions. In
# NumPy a relative perturbation of 1e-5 of every rounded input moves 40 tokens by 0.008 nats per token with the rounding
# and by 4e-6 without. Measured with it: native and packed up to 0.026 (M- mixed, 6 tokens), prefill and token steps
# 0.0026 (M-*EME mixed); without it 0.017 and 7.7e-5. The runtime rounds only with MODEL_FP8_INPUTS=1 (off by default):
# without it the residual-plane link differs from packed by 0.19 nats on M-*EME at 8 bits, so the check selects it.
PACKED_NLL_LIMIT = 0.04   # per token (the compiler search's agreement limit is 0.025, check_qwen4_native)
ORACLE_NLL_LIMIT = 0.1    # per token, packed codes against the NumPy forward of the source (loose)
MODE_NLL_LIMIT = 4e-3     # per token, chunked prefill against token steps and the direct scan
SETTINGS = dict(MODELC_THREADS="1", VECLIB_MAXIMUM_THREADS="1", MODELC_MOE_ROWS="1", MODELC_MOE_REFIT="0",
                MODEL_THREADS="1", MODEL_PREFILL="neon", MODEL_DECODE="cpu", MODEL_KV="0", MODEL_DRAFT="0",
                MODEL_LOCK="0", MODEL_MEMORY="128M", MODEL_FP8_INPUTS="1")
CHARACTERS = " !\"#$%&'()*+,-"  # the fixture tokenizer's byte tokens below the vocabulary of 48


def fixture(d, width=64):
    h.PATTERN, h.PREVIOUS, h.W = PATTERN, set(), width
    h.DK = h.DV = h.HEAD_DIM = h.INDEX_DIM = 32
    h.LATENT = h.EXPERT_HIDDEN = 64
    P = dict(h.P, dim=width, n_layers=len(PATTERN), hybrid_layer_pattern=PATTERN, head_dim=32, max_position_embeddings=1024,
             eos_token_id=1, gdp=dict(h.P["gdp"], qk_head_dim=32, v_head_dim=32),
             dsa=dict(h.P["dsa"], head_dim=32, sharing=",".join("full" if c == "*" else "off" for c in PATTERN)),
             moe=dict(h.P["moe"], expert_hidden_dim=64, expert_latent_dim=64))
    tensors, weights, scaled = h.fixture()
    d.mkdir()
    (d / "params.json").write_text(json.dumps(P))
    names = sorted(tensors)
    shards = {"a.safetensors": names[::2], "b.safetensors": names[1::2]}
    for shard, keys in shards.items():
        write_safetensors(d / shard, {k: tensors[k] for k in keys})
    (d / "consolidated.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: s for s, keys in shards.items() for k in keys}}))
    write_tokenizer(d)
    return P, weights, scaled, tensors


def corpora(path):
    path.mkdir()
    rng = random.Random(20261219)
    line = lambda: "".join(rng.choices(CHARACTERS, k=120))
    for domain in ("wiki", "code", "math", "reasoning"):
        for split in ("train", "valid", "test"):
            (path / f"{domain}-{split}.txt").write_text("\n".join(line() for _ in range(1500)))
    for split, count in (("train", 8000), ("dev", 1500), ("test", 1500)):
        (path / f"it-{split}.conllu").write_text("".join(f"# text = {line()}\n1\tx\t_\n\n" for _ in range(count)))


def widths(P, bits, experts=None):
    labels = ["head", "embedding"]
    kinds = {"M": "qkvzo", "-": ("up", "down"), "*": ("q", "k", "v", "o", "index_q"),
             "E": ("experts", "shared_up", "shared_down", "latent_down", "latent_up")}
    layer, moe = -1, []
    for kind in P["hybrid_layer_pattern"]:
        layer += kind != "E"  # a mixer's MoE is in its stored layer
        labels += [f"{layer}.{m}" for m in kinds[kind]]
        if kind != "E": moe.append(None)
        else: moe[-1] = [experts] * P["moe"]["num_experts"]
    recipe = {"bits": {label: bits(label) for label in labels}}
    if experts: recipe["experts"] = moe  # every expert at this width ("mx4": its MXFP4 source as it is)
    return recipe


def expert_extents(schedule, path, size):
    """The expert file's extents as the schedule's model_experts table places them (width 0: none)."""
    text = schedule.read_text()
    table = text[text.index("model_experts[MODEL_LAYERS][MODEL_EXPERTS] = {"):]
    table = table[:table.index("};")]
    data = path.read_bytes()
    return [data[int(offset):int(offset) + size] for offset, width in re.findall(r"\{(\d+), (\d+)\}", table) if int(width)]


def nll(logits, ids):
    x = logits.astype(np.float64)
    m = x.max(1, keepdims=True)
    lse = m[:, 0] + np.log(np.exp(x - m).sum(1))
    return float((lse[:-1] - x[np.arange(len(ids) - 1), ids[1:]]).sum() / (len(ids) - 1))


def budget_compile(d, run, c2si):
    """compile --budget through the automatic path (expert measurement, allocation, gate) under MODEL_MEMORY, twice: the
    second run must reuse the sensitivity table, the gate teacher and every calibrated layer, and give the same payload.
    The calibration records keep one carry (MODELC_CACHE_CARRY=last), the newest record's.
    --quality 10: on this random fixture 4-bit embedding rows alone cost 0.4 nats (the MoE allocator's widest)."""
    reports, logs = [], []
    for attempt in (1, 2):
        out = d / f"budget-{attempt}"
        command = [c2si, "compile", d / "model", "-o", out, "--budget", "330000", "--quality", "10", "--corpora", d / "corpora",
                   "--sensitivity", d / "sensitivity", "--cache", d / "cache", "--memory", "1", "--target", "m4",
                   "--report", d / f"report-{attempt}.json"]
        (d / "cache").mkdir(exist_ok=True)
        p = subprocess.run(list(map(str, command)), env=dict(run.env, MODELC_CACHE_CARRY="last",
                           DEVELOPER_DIR=os.environ.get("DEVELOPER_DIR", "/Library/Developer/CommandLineTools")), capture_output=True)
        logs.append(p.stderr.decode())
        assert not p.returncode, f"compile --budget failed:\n{logs[-1][-2000:]}"
        reports.append(json.loads((d / f"report-{attempt}.json").read_text()))
    first, second = reports
    assert first["passed_quality_gate"] and first["experts"] == second["experts"] and first["bits"] == second["bits"]
    assert "mx4" in json.dumps(first["experts"]), "the MXFP4 experts' source width (no error, fewer bytes) was not chosen"
    for line in ("sensitivity: read from", "compile: reused gate reference", "compile: reused reference search panels"):
        assert line in logs[1], f"second compile did not reuse: {line}"
    layers = len(re.findall(r"quantize: bound layer \d+ ", logs[1]))
    assert layers and len(re.findall(r"quantize: bound layer \d+ from cache", logs[1])) == layers, "layers recalibrated"
    segments = sorted(p.stat().st_size for p in (d / "cache").glob("*.segment"))
    assert len(segments) > 1 and segments[-1] > sum(segments[:-1]), f"more than one record keeps a carry: {segments}"
    for part in ("payload", "experts"):  # the linked binary carries its own build identity
        assert first["sha256"][part] == second["sha256"][part], f"budget compile: the {part} differs"
    return (f"compile --budget: {first['weights_bytes']} bytes, experts {first['expert_width_counts']}, gate passed, "
            f"second run from caches")


def check(pattern, width, exact, agreed, env):
    global PATTERN
    PATTERN = pattern
    c2si, peer = ROOT / "build" / "c2si", ROOT / "build" / "test_hybrid_native"

    if "*" in pattern: env = dict(env, MODEL_QSA="1")

    def run(*command, stdin=None, **extra):
        p = subprocess.run(list(map(str, command)), env=dict(env, **extra), input=stdin, capture_output=True)
        assert not p.returncode, f"{command[0]} {command[1]} failed:\n{p.stderr.decode()[-2000:]}"
        return p.stdout
    run.env = env

    with tempfile.TemporaryDirectory(dir=ROOT / "build") as directory:
        d = Path(directory)
        P, weights, scaled, tensors = fixture(d / "model", width)
        corpora(d / "corpora")
        rng = random.Random(3)
        ids = [34 + i for i in rng.choices(range(len(CHARACTERS)), k=300)]
        rows = [ids[:6], ids[6:19], ids[:6], ids]  # short, beyond the index's top-k, a repeat, long
        (d / "ids").write_text("".join(f"{len(r)} {' '.join(map(str, r))}\n" for r in rows))
        oracle = [np.asarray(h.reference(P, weights, scaled, r)) for r in rows]
        V = P["vocab_size"]
        summary = []
        plans = [("uniform 8-bit", lambda label: 8, None),
                 # the index query at 4 bits: at 2 its selections leave the source's (0.12 nats on the long row)
                 ("mixed", lambda label: {"head": 6, "embedding": 4, "2.index_q": 4}.get(label, 2 + len(label) % 3), None)]
        if "E" in pattern: plans.append(("mx4 experts", lambda label: 8, "mx4"))  # the MXFP4 experts kept as they are
        for name, bits, experts in plans:
            out = d / name.replace(" ", "-")
            out.mkdir()
            recipe = out / "widths.json"
            recipe.write_text(json.dumps(widths(P, bits, experts)))
            run(peer, d / "model", recipe, d / "corpora", d / "ids", out)
            cli = out / "cli"
            cli.mkdir()
            run(c2si, "lower", d / "model", recipe, "-o", cli, "--corpora", d / "corpora", "--memory", "1", "--reconstruct", "off")
            for file in ("weights.bin", "schedule.h", "forward.h"):
                assert (cli / file).read_bytes() == (out / file).read_bytes(), f"{name}: c2si lower and the C peer differ on {file}"
            if experts == "mx4":  # each expert's extent is its source tensors' bytes: up's pairs and scales, then down's
                source = {b"".join(np.asarray(tensors[k + suffix][1], np.uint8).tobytes() for k in (p + "w1.weight", p + "w2.weight")
                                   for suffix in ("", "_scale"))
                          for p in {k[:k.index(".w1.weight") + 1] for k in tensors if k.endswith(".w1.weight") and ".experts." in k}}
                kept = expert_extents(out / "schedule.h", out / "weights.bin.experts", len(next(iter(source))))
                assert len(kept) == len(source) and set(kept) == source, f"{name}: expert bytes differ from the source's"
                assert "#define MODEL_EXPERT_MX4 1" in (out / "schedule.h").read_text()
            binary = out / "model.bin"
            tools = os.environ.get("DEVELOPER_DIR", "/Library/Developer/CommandLineTools")
            run(c2si, "link", out / "schedule.h", out / "weights.bin", binary, DEVELOPER_DIR=tools)
            agreeing = binary
            if exact:
                (out / "exact").mkdir()
                (out / "exact" / "schedule.h").write_text("#define RESIDUAL_INPUTS 63\n" + (out / "schedule.h").read_text())
                (out / "exact" / "forward.h").write_bytes((out / "forward.h").read_bytes())
                agreeing = out / "exact" / "model.bin"
                run(c2si, "link", out / "exact" / "schedule.h", out / "weights.bin", agreeing, DEVELOPER_DIR=tools)
            teacher = np.fromfile(out / "teacher.f32", np.float32)
            packed = np.fromfile(out / "packed.f32", np.float32)
            at, worst = 0, dict(native=0., oracle=0., top1=1., numpy=0., logit=0.)
            for r, want in zip(rows, oracle):
                n = len(r)
                t, p = teacher[at * V:(at + n) * V].reshape(n, V), packed[at * V:(at + n) * V].reshape(n, V)
                at += n
                assert np.allclose(t[:agreed], want[:agreed], atol=3e-5, rtol=3e-5), f"{name}: C FP32 reference differs from NumPy"
                logits = lambda b: np.frombuffer(run(b, "logits", "1", stdin=f"{n} {' '.join(map(str, r))}\n".encode()),
                                                 np.float32).reshape(n, V)
                native, close = logits(binary), logits(agreeing)
                assert np.isfinite(native).all(), f"{name}: nonfinite native logits"
                gap, drift = abs(nll(close, r) - nll(p, r)), abs(nll(p, r) - nll(want, r))
                top1 = float((close.argmax(1) == p.argmax(1)).mean())
                assert gap <= PACKED_NLL_LIMIT, f"{name}, {n} tokens: native and packed differ by {gap:.3g} nats per token"
                if n == len(ids):  # the long row: short rows' per-token averages are too noisy for a fixed limit
                    default = abs(nll(native, r) - nll(p, r)), float((native.argmax(1) == p.argmax(1)).mean())
                    assert drift <= ORACLE_NLL_LIMIT, f"{name}: packed codes drift {drift:.3g} nats per token from NumPy"
                    assert top1 >= .9, f"{name}: native and packed agree on the top token at {top1:.0%} of positions"
                worst = dict(native=max(worst["native"], gap), oracle=max(worst["oracle"], drift), top1=min(worst["top1"], top1),
                             numpy=max(worst["numpy"], abs(nll(native, r) - nll(want, r))),
                             logit=max(worst["logit"], float(np.abs(native[:agreed] - want[:agreed]).max())))
            scores = {}
            # streamed: a 16 KiB expert budget maps none of the experts' file and reads each from it into two slots
            for mode, extra in (("prefill", {}), ("steps", {"MODEL_SCORE_STEP": "1"}), ("direct", {"MODEL_DELTANET_DIRECT_TOKENS": "64"}),
                                ("streamed", {"MODEL_BUDGET": "16K"} if "E" in pattern else {})):
                lines = run(agreeing, "score", stdin=(d / "ids").read_bytes(), **extra).decode().splitlines()
                scores[mode] = [float(x.split()[1]) / (len(r) - 1) for x, r in zip([x for x in lines if x.startswith("ROW ")], rows)]
                assert len(scores[mode]) == len(rows) and scores[mode][0] == scores[mode][2], f"{name}: {mode} scores"
            assert scores["streamed"] == scores["prefill"], f"{name}: streamed experts change the scores"
            modes = max(abs(a - b) for mode in ("steps", "direct") for a, b in zip(scores["prefill"], scores[mode]))
            assert modes <= MODE_NLL_LIMIT, f"{name}: prefill and token steps differ by {modes:.3g} nats per token"
            summary.append(f"{name}: native-packed {worst['native']:.2g}"
                           + (f" (default link, long row {default[0]:.2g}, top-1 {default[1]:.0%})" if exact else "")
                           + f", packed-NumPy {worst['oracle']:.2g} nats/token, top-1 {worst['top1']:.0%}, prefill-steps {modes:.2g}"
                           + f", native-NumPy {worst['numpy']:.2g} nats/token (largest logit difference {worst['logit']:.2g})")
        if "E" in pattern: summary.append(budget_compile(d, run, c2si))
    return f"{pattern}{' (residual-plane agreement)' if exact else ''}: " + "; ".join(summary)


def main():
    env = {k: v for k, v in os.environ.items() if not k.startswith(("MODEL_", "MODELC_", "VECLIB_"))}
    env.update(SETTINGS)
    cases = [c for c in CASES if len(sys.argv) < 2 or c[0] in sys.argv[1:]]
    print("check_hybrid_native: quantized, lowered, linked and run; " + "; ".join(check(*c, env) for c in cases))


if __name__ == "__main__":
    main()
