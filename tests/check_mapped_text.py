"""Independent, small text forward including multiple recurrent updates and sparse selection."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from make_tiny_inkling import bf16, write_safetensors, write_tokenizer

P = dict(n_layers=4, hybrid_layer_pattern="M-*E", layer_naming_convention="megatron", dim=32,
         n_heads=2, head_dim=16, n_kv_heads=1, norm_eps=1e-5, hidden_dim=64, vocab_size=40,
         max_position_embeddings=512, tied_embeddings=False, nope="nope", ssmax_scaling=False,
         ffn_type="squared_relu", squared_relu_tanh_clamp_scale=2,
         gdp=dict(n_qk_heads=1, n_v_heads=1, qk_head_dim=32, v_head_dim=32, num_householder=3,
                  conv_kernel_size=2, output_gate="mamba2", decay=dict(activation="softplus")),
         dsa=dict(n_heads=2, head_dim=16, topk=2, rope_head_dim=0, ssmax_scaling=False, norm_eps=1e-6),
         residual=dict(wide_residual=dict(num_residuals=3, wide_embedding=False, retention=dict(max_forget=.1))),
         moe=dict(num_experts=3, num_experts_per_tok=2, expert_hidden_dim=32, expert_latent_dim=32,
                  num_shared_experts=1, num_expert_groups=1, expert_latent_rms_norm=True, shortcut_moe_pos1=True,
                  use_load_balancing_bias=True, router_bias_space="score", renorm_strategy="NORMALIZED_SIGMOID",
                  routed_scale=2.5),
         quantization=dict(block_size_in=32, block_size_out=1, qformat_weight="fp8_e4m3"),
         converted=dict(PackMxfp4RoutedExperts=True))


def fixture():
    rng = np.random.default_rng(42)
    tensors, weights = {}, {}

    def add(key, *shape, mean=0):
        a = rng.normal(mean, .15, shape)
        tensors[key] = "BF16", a
        weights[key] = (bf16(a).astype(np.uint32) << 16).view(np.float32).astype(float)

    add("tok_embeddings.weight", 40, 32)
    add("output.weight", 40, 32)
    add("norm.weight", 32, mean=1)
    add("wide_residual_readout.read_logit", 3)
    for i, op in enumerate(P["hybrid_layer_pattern"]):
        prefix = f"layers.{i}."
        kind = "attention" if op in "M*" else "ffn"
        for name in ("reader.read_logit", "writer.write_logit", "writer.discount.retention_logit"):
            add(prefix + kind + "_connection." + name, 3)
        add(prefix + kind + "_norm.weight", 32, mean=1)
        if op in "M*":
            a = prefix + "attention."
            for key, n in zip("qkvo", [32, 96, 96, 32] if i == 0 else [32, 16, 16, 32]):
                add(a + "w" + key + ".weight", n, 32)
                if i == 0 and key != "o":
                    add(a + key + "_conv1d.weight", n, 2, mean=.6)
            if i == 0:
                for name, n in (("wo_gate", 32), ("w_decay", 1), ("w_beta", 3)):
                    add(a + name + ".weight", n, 32)
                add(a + "o_norm.weight", 32, mean=1)
                add(a + "decay.A_log", 1)
                add(a + "decay.dt_bias", 1)
            else:
                for key, n in (("wq_b", 32), ("wk", 16), ("weights_proj", 2)):
                    add(a + "indexer." + key + ".weight", n, 32)
                for key, n in (("q_input_norm", 32), ("k_norm", 16)):
                    add(a + "indexer." + key + ".weight", n, mean=1)
                    add(a + "indexer." + key + ".bias", n)
        else:
            name, n = ("ffn.ffn", 64) if i == 1 else ("shared_experts", 32)
            add(prefix + name + ".w1.weight", n, 32)
            add(prefix + name + ".w2.weight", 32, n)
    add(prefix + "shortcut_moe_reader.read_logit", 3)
    add(prefix + "shortcut_moe_pre_norm.weight", 32, mean=1)
    add(prefix + "routed_expert_norm.weight", 32, mean=1)
    for key in ("down", "up"):
        add(prefix + "routed_expert_" + key + "_proj.weight", 32, 32)
    add(prefix + "gate.weight", 3, 32)
    # One BF16 matrix with fixed weight scales, one already serialized as E4M3.
    for kind, key in enumerate(("layers.1.ffn.ffn.w1", "layers.1.ffn.ffn.w2")):
        shape = weights[key+".weight"].shape
        if kind == 0:
            tensors[key+".qscale_weight"] = "F32", np.full((shape[0], shape[1]//32), 1/512)
            weights[key+".weight"] = round_fp8(weights[key+".weight"]*512)/512
        else:
            codes = rng.integers(0, 2, shape, dtype=np.uint8)
            tensors[key+".weight"] = "F8_E4M3", 56 + 128*codes
            tensors[key+".qscale_weight"] = "U8", np.full((shape[0], shape[1]//32), 124)
            weights[key+".weight"] = np.where(codes, -.125, .125)
    bias = np.array([-.1, .1, .3], dtype=np.float32)
    tensors[prefix + "router_biases"] = "F32", bias
    weights[prefix + "router_biases"] = bias
    table = np.array([0, .5, 1, 1.5, 2, 3, 4, 6])
    for i in range(3):
        for j in (1, 2):
            key = prefix + f"experts.{i}.w{j}.weight"
            codes = rng.integers(16, size=(32, 32), dtype=np.uint8)
            scales = rng.integers(121, 124, size=(32, 1), dtype=np.uint8)
            tensors[key] = "U8", codes[:, ::2] + 16 * codes[:, 1::2]
            tensors[key + "_scale"] = "U8", scales
            weights[key] = table[codes % 8] * np.where(codes < 8, 1, -1) * 2.**(scales.astype(int)-127)
    return tensors, weights


def round_fp8(z):
    step = 2.**(np.floor(np.log2(np.maximum(abs(z), 2.**-6))) - 3)
    return np.clip(np.rint(z / step) * step, -448, 448)


def mx(x):
    groups = x.reshape(-1, 32)
    scale = 2.**(np.floor(np.log2(np.maximum(abs(groups).max(1, keepdims=True), 1e-25))) - 8)
    return (round_fp8(groups / scale) * scale).ravel()


def reference(w, ids):
    def sigmoid(x):
        return 1 / (1 + np.exp(-x))

    def rms(x):
        return x / np.sqrt(np.mean(x*x) + 1e-5)

    def norm(x, key):
        return (x - x.mean()) / np.sqrt(x.var() + 1e-6) * w[key + ".weight"] + w[key + ".bias"]

    def ffn(x, key, packed=False):
        cast = mx if packed else lambda y: y
        z = w[key + ".w1.weight"] @ cast(x)
        return w[key + ".w2.weight"] @ cast((2*np.maximum(np.tanh(z/2), 0))**2)

    state, prev = np.zeros((32, 32)), {}
    keys, values, index = [], [], []
    for token in ids:
        streams = np.tile(w["tok_embeddings.weight"][token], (3, 1))
        for i, op in enumerate("M-*E"):
            p = f"layers.{i}."
            kind = "attention" if op in "M*" else "ffn"
            c = p + kind + "_connection."
            x = rms(sigmoid(w[c+"reader.read_logit"]) @ streams) * w[p+kind+"_norm.weight"]
            a = p + "attention."
            if op == "M":
                qkv = []
                for key in "qkv":
                    z = w[a+"w"+key+".weight"] @ x
                    prev[key], z = z, (w[a+key+"_conv1d.weight"] * np.stack([prev.get(key, z*0), z], 1)).sum(1)
                    qkv.append(z * sigmoid(z))
                q, k, v = qkv
                dt = w[a+"w_decay.weight"] @ x + w[a+"decay.dt_bias"]
                state *= np.exp(-np.exp(w[a+"decay.A_log"]) * np.logaddexp(dt, 0))
                for u, t, b in zip(k.reshape(3, 32), v.reshape(3, 32), sigmoid(w[a+"w_beta.weight"] @ x)):
                    u = u / np.sqrt(u@u + 1e-6)
                    state += b * np.outer(u, t-u@state)
                z = w[a+"wo_gate.weight"] @ x
                out = (q @ state) / np.sqrt(32*(q@q + 1e-6))
                y = w[a+"wo.weight"] @ (rms(out*z*sigmoid(z)) * w[a+"o_norm.weight"])
            elif op == "-":
                y = ffn(x, p+"ffn.ffn", True)
            elif op == "*":
                saved = streams.copy()
                q = (w[a+"wq.weight"] @ x).reshape(2, 16)
                keys.append(w[a+"wk.weight"] @ x)
                values.append(w[a+"wv.weight"] @ x)
                b = a+"indexer."
                index.append(norm(w[b+"wk.weight"] @ x, b+"k_norm"))
                iq = (w[b+"wq_b.weight"] @ norm(x, b+"q_input_norm")).reshape(2, 16)
                rank = np.maximum(index @ iq.T, 0) @ (w[b+"weights_proj.weight"] @ x)
                use = np.argsort(-rank, kind="stable")[:2]
                probs = np.exp(q @ np.array(keys)[use].T / 4)
                y = w[a+"wo.weight"] @ ((probs / probs.sum(1, keepdims=True)) @ np.array(values)[use]).ravel()
            else:
                z = rms(sigmoid(w[p+"shortcut_moe_reader.read_logit"]) @ saved) * w[p+"shortcut_moe_pre_norm.weight"]
                scores = sigmoid(w[p+"gate.weight"] @ z)
                use = np.argsort(-(scores + w[p+"router_biases"]))[:2]
                latent = w[p+"routed_expert_down_proj.weight"] @ z
                routed = sum(scores[e] * ffn(latent, p+f"experts.{e}", True) for e in use)
                routed = rms(routed * 2.5 / scores[use].sum()) * w[p+"routed_expert_norm.weight"]
                y = ffn(x, p+"shared_experts") + w[p+"routed_expert_up_proj.weight"] @ routed
            streams *= 1 - .1 * sigmoid(-w[c+"writer.discount.retention_logit"])[:, None]
            streams += 2 * sigmoid(w[c+"writer.write_logit"])[:, None] * y
    return w["output.weight"] @ (rms(sigmoid(w["wide_residual_readout.read_logit"]) @ streams) * w["norm.weight"])


def score_test(binary, directory):
    ids = [1, 5, 2, 8, 3]
    losses = []
    for i in range(1, len(ids)):
        raw = subprocess.check_output([binary, "logits", directory, *map(str, ids[:i])])
        row = np.frombuffer(raw, "<f4").astype(float)
        losses.append(np.logaddexp.reduce(row) - row[ids[i]])
    request = "5 1 5 2 8 3\n" * 2
    profiled = subprocess.check_output([binary, "score-routes", directory], input=request, text=True).splitlines()
    assert len(profiled) == 4 and profiled[1] == profiled[3]
    counts = profiled[1].split()
    assert counts[0] == "ROUTES" and len(counts) == 4 and sum(map(int, counts[1:])) == 2*len(losses)
    for width in ("1", "3", "8"):
        out = subprocess.check_output([binary, "score", directory], input=request, text=True,
                                      env=dict(os.environ, MODEL_BATCH=width, MODEL_VERIFY="lazy"))
        assert len(out.splitlines()) == 2
        for line in out.splitlines():
            tag, nll, count = line.split()
            assert tag == "ROW" and int(count) == len(losses)
            np.testing.assert_allclose(float(nll), sum(losses), rtol=1e-10)


def sweep_test(binary, directory, full=False):
    # The 17th sequence crosses the shared 8192-position window. Distinct rows expose leaked state.
    length, count = (512, 17) if full else (36, 3)
    rng = np.random.default_rng(128)
    ids = rng.integers(0, 40, (count, length))
    ids[-1] = ids[0]
    request = "".join(f"{length} " + " ".join(map(str, row)) + "\n" for row in ids)
    cmd = [binary, "score-routes", directory]
    baseline = subprocess.check_output(cmd, input=request, text=True,
                                       env=dict(os.environ, MODEL_BATCH="1", MODEL_SCORE_ROWS="0"))
    env = dict(os.environ, MODEL_BATCH="8", MODEL_SCORE_ROWS=str(count), MODEL_VERIFY="lazy",
               MODEL_KV_SPILL=str(directory), MODEL_KV_SPILL_RAM="6K")
    window = subprocess.check_output(cmd, input=request, text=True, env=env)
    assert window == baseline and window.splitlines()[:2] == window.splitlines()[-2:]
    if full:
        top = directory / "scorer-top"
        native = [binary, "score", directory]
        reference = subprocess.check_output(native, input=request, text=True, env=dict(env, MODELC_WRITE_TOP=str(top)))
        assert reference.splitlines() == baseline.splitlines()[::2]
        raw = top.read_bytes()
        assert len(raw) == count*(length-1)*16*8
        top.write_bytes((16).to_bytes(4, "little")+raw)
        settings = dict(env, MODELC_NATIVE_ROWS=str(count), MODEL_SCORE_TOP=str(top),
                        MODELC_SCORE_GROUP_ROWS=str(count))
        prefill = subprocess.check_output(native, input=request, text=True, env=settings)
        decode = subprocess.check_output(native, input=request, text=True, env=dict(settings, MODEL_SCORE_STEP="1"))
        assert prefill == decode and len(decode.splitlines()) == count+1
        for line, expected in zip(decode.splitlines(), reference.splitlines()):
            assert line.startswith(expected+" ") and abs(float(line.split()[3])) < 1e-5 and int(line.split()[4]) == length-1
        top.write_bytes((16).to_bytes(4, "little")+b"\\xff"*4+raw[4:])
        assert subprocess.run(native, input=request, text=True, env=settings, capture_output=True).returncode
        top.unlink()
    if not full:
        for bad in (request[:-length], request+"2 1 2\n", request.replace(f"{length} ", "2 ", 1)):
            assert subprocess.run(cmd, input=bad, text=True, capture_output=True, env=env).returncode


def gate_test(directory, compiler):
    # Synthetic scorers exercise all five panels and both sides of the bound.
    for domain in ("en", "it", "math", "code", "reasoning"):
        (directory / (domain+".ids")).write_text(("512" + " 1"*512 + "\n")*64)
    program = directory / "scorer"
    program.write_text(f"#!{sys.executable}\n" + """import os, sys, json
if sys.argv[1] == "info":
    print(json.dumps(dict(backend="mapped-text", layout_sha256="a"*64, hot_bytes=int(sys.argv[0].endswith("candidate")), context=512, vocab=40, shards=1)))
else:
    assert sys.argv[1] == "score"
    assert os.environ["MODEL_SCORE_ROWS"] == ("0" if os.environ["MODEL_BATCH"] == "1" else "320")
    for i, line in enumerate(sys.stdin):
        assert len(line.split()) == 513
        shift = float(os.environ["SHIFT"]) if os.environ["MODEL_BATCH"] == "1" and i >= 64 else 0
        print("ROW", 511 * (1 + shift), 511)
""")
    program.chmod(0o700)
    candidate = directory / "candidate"
    candidate.symlink_to(program.name)
    for shift in ("0", "0.06"):
        result = subprocess.run([compiler, "gate-mapped", directory, program, candidate, "--gate-rows", directory],
                                env=dict(os.environ, SHIFT=shift, MODELC_TMPDIR=str(directory)), text=True,
                                capture_output=True)
        report = json.loads(result.stdout)
        assert report["passed"] == (shift == "0") == (result.returncode == 0)
        assert report["prefill"]["rows"] == 64 and report["decode"]["rows"] == 16
        assert report["decode"]["it"]["bound_pct"] == 0
        np.testing.assert_allclose(report["decode"]["reasoning"]["bound_pct"], 100*np.expm1(float(shift)))
    assert not list(directory.glob("mapped-rows-*"))


def expert_test(directory, compiler, tensors, shards, index):
    # Known exact ternary and Q3 projection groups. Random projections stay in MX4.
    for j, pair in enumerate(([2, 10, 0, 0], [0, 2, 4, 5]), 1):
        key = f"layers.3.experts.0.w{j}.weight"
        codes = np.tile(np.array(pair, np.uint8), (32, 8))
        tensors[key] = "U8", codes[:, ::2] + 16*codes[:, 1::2]
    # One unused MiB in the middle of the embedding provides an independent integrity block.
    for name in ("tok_embeddings.weight", "output.weight"):
        tensors[name] = "BF16", np.tile(tensors[name][1], (1000, 1))
    (directory / "params.json").write_text(json.dumps(dict(P, vocab_size=40000)))
    for file in shards:
        write_safetensors(directory / file, {k: t for k, t in tensors.items() if index[k] == file})
    for invalid in ("0", "nan", "-.1", "0.2x", "2"):
        assert subprocess.run([compiler, "inspect", directory, "--expert-rms", invalid], capture_output=True).returncode
    option = ["--expert-rms", "0.001"]
    estimate = subprocess.check_output([compiler, "inspect", directory, *option], text=True)
    package = directory / "adaptive"
    command = [compiler, "compile", directory, "--weights", "mixed", *option, "-o"]
    subprocess.run([*command, package, "--standalone"], check=True)
    binary = package / "model"
    info = json.loads(subprocess.check_output([binary, "info"]))
    assert info["expert_projections"] == dict(ternary=1, q3=1, mx4=4)
    sweep_test(binary, directory)
    assert f"payload_bytes={info['hot_bytes']}" in estimate
    trial = directory / "adaptive-trial"
    subprocess.run([*command, trial], check=True)
    assert f"trial_bytes={trial.with_suffix('.hot').stat().st_size}" in estimate
    args = ["logits", directory, "1", "5", "2", "8"]
    lazy = dict(os.environ, MODEL_VERIFY="lazy", MODEL_PREFETCH="2", MODEL_EXPERT_CACHE="4K")
    expected = subprocess.check_output([trial, *args])
    assert expected == subprocess.check_output([binary, *args], env=lazy)
    assert expected == subprocess.check_output([binary, *args], env=dict(os.environ, MODEL_BATCH="1"))
    assert np.isfinite(np.frombuffer(expected, "<f4")).all()
    with (package / "model.hot").open("r+b") as f:
        f.seek(1 << 20)
        byte = f.read(1)[0]
        f.seek(1 << 20)
        f.write(bytes([byte ^ 1]))
    assert subprocess.run([binary, *args], env=dict(os.environ, MODEL_VERIFY="full"), capture_output=True).returncode
    assert subprocess.check_output([binary, *args], env=lazy) == expected
    assert subprocess.run([binary, "logits", directory, "20000"], env=lazy, capture_output=True).returncode
    assert subprocess.run([binary, *args], env=dict(os.environ, MODEL_VERIFY="off"), capture_output=True).returncode


def automatic_test(directory, compiler):
    write_tokenizer(directory)
    corpora = directory / "corpora"
    corpora.mkdir()
    # Byte-level BPE maps a space to ID 34, within the tiny vocabulary.
    for name in ("wiki-test.txt", "math-test.txt", "code-test.txt", "reasoning-test.txt",
                 "it-test.conllu", "it-train.conllu"):
        (corpora / name).write_text(("# text = " if name.endswith("conllu") else "") + " "*65536)
    target = directory / "automatic"
    command = [compiler, "compile", directory, "-o", target, "--weights", "search", "--corpora", corpora, "--cache", directory / "cache"]
    env = dict(os.environ, MODELC_TMPDIR=str(directory))
    for options in (["--budget", "1"], ["--budget", "1GB"], ["--verification", "search"], ["--expert-rms", ".2"]):
        result = subprocess.run(command+options, capture_output=True, env=env)
        assert result.returncode and not target.exists() and not list(directory.glob(".package-*"))
    if not os.getenv("C2SI_TEST_FULL_PANEL"):
        return
    subprocess.run(command, env=env, check=True)
    report = json.loads((target / "report.json").read_text())
    info = json.loads(subprocess.check_output([target / "model", "info"]))
    sweep_test(target / "model", directory, True)
    assert info["standalone"] and not info["shards"] and not (target / "reference").exists()
    assert info["hot_bytes"] == report["weights_bytes"] == min(
        a["weights_bytes"] for a in report["attempts"] if max(a["gap_nats"].values()) <= np.log1p(.05)-.006)
    assert report["profiled_experts"] == 3 and len(report["search_input_ids_sha256"]) == 64
    assert len(report["checkpoint_sha256"]) == 64
    assert len(list((directory / "cache").glob("routes-*.bin"))) == 1
    assert len(list((directory / "cache").glob("teacher-*.bin"))) == 1
    assert not list(target.glob("score.ids*"))
    for side in ("prefill", "decode"):
        for lang in ("en", "it", "code", "math", "reasoning"):
            result = report["gate"][side][lang]
            assert np.isfinite(result["kl_nat"]) and 0 <= result["top1_agreement_pct"] <= 100
    assert report["gate"]["passed"] and report["gate"]["layout_sha256"] == info["layout_sha256"]
    assert report["gate"]["prefill"]["rows"] == 64 and report["gate"]["decode"]["rows"] == 16
    assert subprocess.run(command, capture_output=True, env=env).returncode
    # The search still sees the same rows. Only the held-out Italian IDs exceed the vocabulary.
    (corpora / "it-train.conllu").write_text("# text = " + "x"*65536)
    failed = directory / "rejected"
    rejected = subprocess.run([compiler, "compile", directory, "-o", failed, "--weights", "search", "--corpora", corpora,
                               "--cache", directory / "cache"],
                              capture_output=True, text=True, env=env)
    assert "reused reference search panels and routes" in rejected.stderr and "reused gate reference" not in rejected.stderr, rejected.stderr[-500:]
    assert rejected.returncode and "verifying selected package" in rejected.stderr and not failed.exists()
    assert json.loads((target / "report.json").read_text()) == report
    assert not list(directory.glob(".package-*")) and not list(directory.glob("mapped-rows-*"))


def fit_test(directory, compiler):
    # Both expert directions span multiple native tiles. Force a real fit on a small training cohort.
    directory.mkdir()
    tensors, _ = fixture()
    config = dict(P, moe=dict(P["moe"], expert_latent_dim=64, expert_hidden_dim=128))
    (directory / "params.json").write_text(json.dumps(config))
    rng = np.random.default_rng(77)
    prefix = "layers.3."
    for name, shape in (("routed_expert_norm", (64,)), ("routed_expert_down_proj", (64, 32)),
                        ("routed_expert_up_proj", (32, 64)), ("shared_experts.w1", (128, 32)),
                        ("shared_experts.w2", (32, 128))):
        tensors[prefix+name+".weight"] = "BF16", rng.normal(1 if len(shape)==1 else 0, .05, shape)
    for expert in range(3):
        for projection, rows, cols in ((1, 128, 64), (2, 64, 128)):
            key = prefix+f"experts.{expert}.w{projection}.weight"
            tensors[key] = "U8", rng.integers(256, size=(rows, cols//2), dtype=np.uint8)
            tensors[key+"_scale"] = "U8", rng.integers(121, 124, size=(rows, cols//32), dtype=np.uint8)
    write_safetensors(directory / "consolidated.safetensors", tensors)
    write_tokenizer(directory)
    corpora = directory / "corpora"
    corpora.mkdir()
    for prefix in ("wiki", "code", "math", "reasoning", "it"):
        for split in ("train", "test"):
            path = corpora / (prefix+"-"+split+(".conllu" if prefix=="it" else ".txt"))
            path.write_text(("# text = " if prefix=="it" else "")+" "*(262144 if prefix=="it" else 65536))
    target = directory / "automatic"
    command = [compiler, "compile", directory, "-o", target, "--weights", "search", "--corpora", corpora, "--cache", directory / "cache"]
    env = dict(os.environ, MODELC_TMPDIR=str(directory), MODELC_MOE_ROWS="1")
    subprocess.run(command, env=env, check=True)
    report = json.loads((target / "report.json").read_text())
    info = json.loads(subprocess.check_output([target / "model", "info"]))
    assert report["gate"]["passed"] and report["gptq_options"] == 6 and len(report["calibration_input_ids_sha256"]) == 64
    assert info["expert_projections"]["mx4"] < 6 and not (target / "moments.f32").exists()
    sweep_test(target / "model", directory, True)


def check(directory):
    tensors, weights = fixture()
    config = directory / "params.json"
    config.write_text(json.dumps(P))
    shards = ["a.safetensors", "b.safetensors"]
    index = {name: shards[i % 2] for i, name in enumerate(tensors)}
    for file in shards:
        write_safetensors(directory / file, {k: t for k, t in tensors.items() if index[k] == file})
    (directory / "consolidated.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    binary = directory / "decoder"
    compiler = "build/c2si"
    subprocess.run([compiler, "inspect", directory], check=True)
    subprocess.run([compiler, "compile", directory, "--weights", "source", "-o", binary], check=True)
    score_test(binary, directory)
    sweep_test(binary, directory, bool(os.getenv("C2SI_TEST_FULL_PANEL")))
    gate_test(directory, compiler)
    wrong = [compiler, "gate-mapped", directory, binary, binary, "--gate-rows", directory]
    assert subprocess.run(wrong, capture_output=True).returncode
    for ids in ([1], [1, 5, 2, 8]):
        result = subprocess.check_output([binary, "logits", directory, *map(str, ids)])
        logits = np.frombuffer(result, dtype="<f4")
        np.testing.assert_allclose(logits, reference(weights, ids), atol=3e-5, rtol=3e-5)
    prompts = [[1, 5, 2, 8], [1, 5, 2, 9], [1, 5, 2, 9, 3], [2, 5, 2, 8],
               list(range(36)), list(range(32)) + [7, 1, 5]]
    requests = "".join(f"generate 2\n{len(ids)} " + " ".join(map(str, ids)) + "\n" for ids in prompts)
    def replay(mode, depth, width="8", cache="0"):
        dump = directory / (mode + width + cache + ".bin")
        env = dict(os.environ, MODEL_DUMP_LOGITS=str(dump), MODEL_REUSE=mode, MODEL_PREFETCH=depth,
                   MODEL_BATCH=width, MODEL_EXPERT_CACHE=cache)
        if mode == "aligned":
            env.update(MODEL_KV_SPILL=str(directory), MODEL_KV_SPILL_RAM="6K", MODEL_ALIGNED_PREFIX="auto")
        result = subprocess.check_output([binary, "serve", directory], input=requests, env=env, text=True)
        records = [json.loads(s[8:]) for s in result.splitlines() if s.startswith("METRICS ")]
        assert len(records) == len(prompts)
        if mode == "aligned":
            assert [r["reused_tokens"] for r in records] == [0, 3, 3, 0, 0, 32]
            assert records[-1]["kv_evictions"] and records[0]["expert_page_hints"]
        if width != "1":
            assert records[-2]["expert_merges"]
        if cache == "4K":
            assert sum(r["expert_hits"] for r in records) > 0
            assert max(r["expert_cache_bytes"] for r in records) <= 4096
        else:
            assert all(not r["expert_cache_bytes"] for r in records)
        return dump.read_bytes(), [s for s in result.splitlines() if s.startswith("TOKEN ")]
    cold = replay("0", "0", "1")
    assert len(cold[0]) == len(prompts) * (8+4*40)
    assert cold == replay("aligned", "2")
    assert cold == replay("aligned", "2", "3", "4K")
    assert cold == replay("0", "0", "7", "1")
    for width in ("0", "9", "bad"):
        assert subprocess.run([binary, "logits", directory, "1"], env=dict(os.environ, MODEL_BATCH=width),
                              capture_output=True).returncode
    compact = subprocess.check_output([binary, "serve", directory], input=requests, text=True,
                                      env=dict(os.environ, MODEL_REUSE="turn", MODEL_HEAD_GREEDY="1"))
    assert [s for s in compact.splitlines() if s.startswith("TOKEN ")] == cold[1]
    assert subprocess.run([binary, "generate", directory, "1", "40"], capture_output=True).returncode
    for bits in (8, 4):
        candidate = directory / f"decoder-q{bits}"
        sidecar = candidate.with_suffix(".hot")
        command = [compiler, "compile", directory, "--weights", f"q{bits}", "-o", candidate]
        subprocess.run(command, check=True)
        info = json.loads(subprocess.check_output([candidate, "info"]))
        packed = sidecar.read_bytes()
        assert info["dense_bits"] == bits and len(packed) == info["hot_bytes"]
        for key in ("output.weight", "layers.1.ffn.ffn.w1.weight"):
            groups = weights[key].astype(np.float32).reshape(-1, 32)
            top = (1 << (bits-1))-1
            peak = np.max(np.abs(groups), axis=1)
            scale = np.where(peak, peak/top, 1).astype("<f2")
            codes = np.clip(np.rint(groups/scale.astype(np.float32)[:, None]), -top, top).astype(np.int8)
            if bits == 4:
                codes = (codes[:, :16] & 15) | (codes[:, 16:] << 4)
            assert scale.tobytes()+codes.tobytes() in packed
        args = [candidate, "logits", directory, "1", "5", "2", "8"]
        actual = subprocess.check_output(args)
        assert np.isfinite(np.frombuffer(actual, "<f4")).all()
        assert actual == subprocess.check_output(args, env=dict(os.environ, MODEL_BATCH="1"))
        sidecar.write_bytes(bytes([packed[0] ^ 1])+packed[1:])
        assert subprocess.run(args, capture_output=True).returncode
        candidate.unlink()
        assert subprocess.run(command, capture_output=True).returncode and not candidate.exists()
        assert sidecar.read_bytes()[0] == packed[0] ^ 1
    mixed = directory / "mixed"
    package = directory / "package"
    command = [compiler, "compile", directory, "--weights", "mixed", "-o"]
    subprocess.run([*command, mixed], check=True)
    subprocess.run([*command, package, "--standalone"], check=True)
    info = json.loads(subprocess.check_output([package / "model", "info"]))
    if os.getenv("C2SI_TEST_FULL_PANEL"):
        check_gate = [compiler, "gate-mapped", directory, binary, package / "model", "--gate-rows", directory]
        result = subprocess.run(check_gate, text=True, capture_output=True, env=dict(os.environ, MODELC_TMPDIR=str(directory)))
        measured = json.loads(result.stdout)
        assert measured["passed"] == (result.returncode == 0)
        for domain in ("en", "it", "math", "code", "reasoning"):
            assert measured["decode"][domain] == measured["prefill"][domain]
            assert measured["decode"][domain]["bound_pct"] == measured["decode"][domain]["delta_pct"]
    score_test(package / "model", directory)
    sweep_test(package / "model", directory)
    assert info["standalone"] and not info["shards"] and info["q8_matrices"]
    assert info["q4_matrices"] == 1 and info["q8_matrices"] == 13
    assert subprocess.run([*command, package, "--standalone"], capture_output=True).returncode
    args = ["1", "5", "2", "8"]
    output = subprocess.check_output([mixed, "logits", directory, *args])
    assert output == subprocess.check_output([package / "model", "logits", package, *args])
    expected = subprocess.check_output([mixed, "serve", directory], input=requests, text=True)
    actual = subprocess.check_output([package / "model", "serve"], input=requests, text=True,
                                     env=dict(os.environ, MODEL_REUSE="aligned", MODEL_EXPERT_CACHE="4K"))
    def tokens(text):
        return [s for s in text.splitlines() if s.startswith("TOKEN ")]
    assert len(tokens(expected)) == 2*len(prompts) and tokens(actual) == tokens(expected)
    with (package / "model.hot").open("r+b") as f:
        f.truncate(info["hot_bytes"]-1)
    assert subprocess.run([package / "model", "logits", package, *args], capture_output=True).returncode
    for mode in ("source", "q3"):
        assert subprocess.run([compiler, "compile", directory, "--weights", mode, "--standalone",
                               "-o", directory / "bad"], capture_output=True).returncode
        assert not (directory / "bad").exists()
    assert not list(directory.glob(".package-*"))
    assert not list(directory.glob(".hot-*"))
    automatic_test(directory, compiler)
    if os.getenv("C2SI_TEST_FULL_PANEL"):
        fit_test(directory / "fit", compiler)
    config.write_text(json.dumps(dict(P, dim=64)))
    assert subprocess.run([compiler, "inspect", directory], capture_output=True).returncode
    with (directory / shards[0]).open("r+b") as f:
        f.seek(9)
        f.write(b"!")
    assert subprocess.run([binary, "logits", directory, "1"], capture_output=True).returncode
    expert_test(directory, compiler, tensors, shards, index)
    print("mapped text: dense, delta product, sparse MQA, mixed MoE, integrity and scoring OK")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir="build") as root:
        check(Path(root))
