"""The shared FP32 reference on a params.json hybrid checkpoint against an independent NumPy forward.

A tiny Megatron-named checkpoint whose layer pattern has all four stored-layer kinds (a delta-rule mixer, a squared-ReLU
FFN, each mixer followed by a latent MoE), one MoE named with its own layer index and one with its mixer's, block-scaled
sources (E4M3 blocks, MXFP8, MXFP4). `c2si hidden` runs the composition through src/reference; its logits must match
the forward below for prompts shorter and longer than the sparse index's top-k. Needs NumPy: run with
PYTHON=build/certify-venv/bin/python (make test-hybrid-reference).
"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

try:
    import numpy as np
except ImportError:  # plain `make test` on a Python without NumPy; PYTHON=build/certify-venv/bin/python runs it
    print("check_hybrid_reference: SKIPPED (no NumPy in this Python)")
    sys.exit(0)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from make_tiny_inkling import bf16, write_safetensors

PATTERN = "M-*EME"
PREVIOUS = {5}  # E positions whose tensors carry their mixer's layer index
W, V, QK, VH, DK, DV, U, TAPS = 64, 48, 2, 2, 16, 16, 3, 3
HEADS, HEAD_DIM, INDEX_HEADS, INDEX_DIM, TOPK = 2, 16, 2, 16, 2
EXPERTS, TOP, EXPERT_HIDDEN, LATENT, HIDDEN, STREAMS = 4, 2, 32, 32, 64, 3
P = dict(n_layers=len(PATTERN), hybrid_layer_pattern=PATTERN, layer_naming_convention="megatron", dim=W,
         n_heads=HEADS, head_dim=HEAD_DIM, n_kv_heads=1, norm_eps=1e-5, hidden_dim=HIDDEN, vocab_size=V,
         max_position_embeddings=256, tied_embeddings=False, nope="nope", ssmax_scaling=False,
         ffn_type="squared_relu", squared_relu_tanh_clamp_scale=2,
         gdp=dict(n_qk_heads=QK, n_v_heads=VH, qk_head_dim=DK, v_head_dim=DV, num_householder=U,
                  conv_kernel_size=TAPS, output_gate="mamba2", decay=dict(activation="softplus")),
         dsa=dict(n_heads=INDEX_HEADS, head_dim=INDEX_DIM, topk=TOPK, rope_head_dim=0, ssmax_scaling=False,
                  norm_eps=1e-6, sharing=",".join("full" if c == "*" else "off" for c in PATTERN)),
         residual=dict(wide_residual=dict(num_residuals=STREAMS, wide_embedding=False, retention=dict(max_forget=.1))),
         moe=dict(num_experts=EXPERTS, num_experts_per_tok=TOP, expert_hidden_dim=EXPERT_HIDDEN,
                  expert_latent_dim=LATENT, num_shared_experts=1, num_expert_groups=1, expert_latent_rms_norm=True,
                  shortcut_moe_pos1=True, use_load_balancing_bias=True, router_bias_space="score",
                  renorm_strategy="NORMALIZED_SIGMOID", routed_scale=2.5),
         # The block-scaled matrices' products read their inputs as dynamic FP8 E4M3 blocks of 32 (mx below).
         quantization=dict(qformat_weight="fp8_e4m3", qscheme_weight="BLOCK", block_size_in=32, block_size_out=1,
                           use_ue8m0_for_qscales=True, qdynamic_act=True, qformat_act="fp8_e4m3", qscheme_act="BLOCK"))


def round_fp8(z):
    step = 2.**(np.floor(np.log2(np.maximum(abs(z), 2.**-6))) - 3)
    return np.clip(np.rint(z / step) * step, -448, 448)


def mx(x):  # the block-scaled sources' rounding of their products' inputs
    groups = x.reshape(-1, 32)
    scale = 2.**(np.floor(np.log2(np.maximum(abs(groups).max(1, keepdims=True), 1e-25))) - 8)
    return (round_fp8(groups / scale) * scale).ravel()


def fixture():
    rng = np.random.default_rng(7)
    tensors, weights, scaled = {}, {}, set()

    def add(key, *shape, mean=0.):
        a = rng.normal(mean, .15, shape)
        tensors[key] = "BF16", a
        weights[key] = (bf16(a).astype(np.uint32) << 16).view(np.float32).astype(float)

    def e4m3_blocks(key):  # BF16 values on an E4M3 grid of per-block F32 scales
        rows, columns = weights[key].shape
        scale = rng.choice([1/256, 1/512, 1/1024], (rows, columns // 32))
        tensors[key[:-len(".weight")] + ".qscale_weight"] = "F32", scale
        weights[key] = round_fp8(weights[key] / np.repeat(scale, 32, 1)) * np.repeat(scale, 32, 1)
        scaled.add(key)

    add("tok_embeddings.weight", V, W)
    add("output.weight", V, W)
    add("norm.weight", W, mean=1)
    add("wide_residual_readout.read_logit", STREAMS)
    for i, op in enumerate(PATTERN):
        p = f"layers.{i - (i in PREVIOUS)}."
        kind = "attention" if op in "M*" else "ffn"
        for name in ("reader.read_logit", "writer.write_logit", "writer.discount.retention_logit"):
            add(p + kind + "_connection." + name, STREAMS)
        add(p + kind + "_norm.weight", W, mean=1)
        a = p + "attention."
        if op == "M":
            for key, n in zip("qkv", (QK * DK, QK * U * DK, VH * U * DV)):
                add(a + "w" + key + ".weight", n, W)
                add(a + key + "_conv1d.weight", n, TAPS, mean=.4)
            for name, n in (("wo_gate", VH * DV), ("w_decay", VH), ("w_beta", VH * U)):
                add(a + name + ".weight", n, W)
            add(a + "wo.weight", W, VH * DV)
            add(a + "o_norm.weight", VH * DV, mean=1)
            add(a + "decay.A_log", VH)
            add(a + "decay.dt_bias", VH)
        elif op == "*":
            for key, n in zip("qkvo", (HEADS * HEAD_DIM, HEAD_DIM, HEAD_DIM)):
                add(a + "w" + key + ".weight", n, W)
            add(a + "wo.weight", W, HEADS * HEAD_DIM)
            e4m3_blocks(a + "wq.weight")
            b = a + "indexer."
            for key, n in (("wq_b", INDEX_HEADS * INDEX_DIM), ("wk", INDEX_DIM), ("weights_proj", INDEX_HEADS)):
                add(b + key + ".weight", n, W)
            e4m3_blocks(b + "wq_b.weight")
            for key, n in (("q_input_norm", W), ("k_norm", INDEX_DIM)):
                add(b + key + ".weight", n, mean=1)
                add(b + key + ".bias", n)
        elif op == "-":
            add(p + "ffn.ffn.w1.weight", HIDDEN, W)
            e4m3_blocks(p + "ffn.ffn.w1.weight")
            key = p + "ffn.ffn.w2.weight"  # serialized as E4M3 codes, with E8M0 block scales
            codes = rng.integers(0, 2, (W, HIDDEN), dtype=np.uint8)
            tensors[key] = "F8_E4M3", 56 + 128 * codes
            tensors[p + "ffn.ffn.w2.qscale_weight"] = "U8", np.full((W, HIDDEN // 32), 124)
            weights[key] = np.where(codes, -.125, .125)
            scaled.add(key)
        else:
            add(p + "shared_experts.w1.weight", EXPERT_HIDDEN, W)
            add(p + "shared_experts.w2.weight", W, EXPERT_HIDDEN)
            if i in PREVIOUS: e4m3_blocks(p + "shared_experts.w1.weight")
            add(p + "shortcut_moe_reader.read_logit", STREAMS)
            add(p + "shortcut_moe_pre_norm.weight", W, mean=1)
            add(p + "routed_expert_norm.weight", LATENT, mean=1)
            add(p + "routed_expert_down_proj.weight", LATENT, W)
            add(p + "routed_expert_up_proj.weight", W, LATENT)
            add(p + "gate.weight", EXPERTS, W)
            bias = rng.normal(0, .2, EXPERTS).astype(np.float32)
            tensors[p + "router_biases"] = "F32", bias
            weights[p + "router_biases"] = bias
            table = np.array([0, .5, 1, 1.5, 2, 3, 4, 6])
            for e in range(EXPERTS):
                for j, shape in ((1, (EXPERT_HIDDEN, LATENT)), (2, (LATENT, EXPERT_HIDDEN))):
                    key = p + f"experts.{e}.w{j}.weight"
                    codes = rng.integers(16, size=shape, dtype=np.uint8)
                    scales = rng.integers(121, 124, size=(shape[0], shape[1] // 32), dtype=np.uint8)
                    tensors[key] = "U8", codes[:, ::2] + 16 * codes[:, 1::2]
                    tensors[key + "_scale"] = "U8", scales
                    weights[key] = table[codes % 8] * np.where(codes < 8, 1, -1) * np.repeat(2.**(scales.astype(int) - 127), 32, 1)
                    scaled.add(key)
    tensors["vision_encoder.patch.weight"] = "BF16", rng.normal(0, 1, (4, 4))  # ignored by the recipe
    return tensors, weights, scaled


def reference(P, w, scaled, ids, previous=(), characters=None, trace=None):
    """Logits [T][vocab] of params P over the first `characters` of the layer pattern; trace collects the streams after
    each stored layer, per token. w: name -> float array; scaled: the names of block-scaled matrices."""
    pattern = P["hybrid_layer_pattern"][:characters]
    g, d, m = P["gdp"], P["dsa"], P["moe"]
    QK, VH, DK, DV, U, TAPS = (g[k] for k in ("n_qk_heads", "n_v_heads", "qk_head_dim", "v_head_dim", "num_householder",
                                              "conv_kernel_size"))
    HEADS, HEAD_DIM, STREAMS = P["n_heads"], P["head_dim"], P["residual"]["wide_residual"]["num_residuals"]
    CLAMP, FORGET = P["squared_relu_tanh_clamp_scale"], P["residual"]["wide_residual"]["retention"]["max_forget"]
    eps = P["norm_eps"]

    def sigmoid(x): return 1 / (1 + np.exp(-x))
    def rms(x): return x / np.sqrt(np.mean(x * x, -1, keepdims=True) + eps)
    def norm(x, key): return (x - x.mean()) / np.sqrt(x.var() + d["norm_eps"]) * w[key + ".weight"] + w[key + ".bias"]
    def silu(x): return x * sigmoid(x)
    def l2(x): return x / np.sqrt((x * x).sum(-1, keepdims=True) + 1e-6)
    def act(z): return (CLAMP * np.maximum(np.tanh(z / CLAMP), 0))**2
    def mv(key, x): return w[key] @ (mx(x) if key in scaled else x)
    def ffn(x, key): return mv(key + ".w2.weight", act(mv(key + ".w1.weight", x)))

    state = {i: np.zeros((VH, DK, DV)) for i, c in enumerate(pattern) if c == "M"}
    history = {i: {k: np.zeros((TAPS - 1, n)) for k, n in zip("qkv", (QK * DK, QK * U * DK, VH * U * DV))}
               for i in state}
    cache = {i: ([], [], []) for i, c in enumerate(pattern) if c == "*"}
    logits = []
    for token in ids:
        streams = np.tile(w["tok_embeddings.weight"][token], (STREAMS, 1))
        if trace is not None: trace.append([])
        for i, op in enumerate(pattern):
            p = f"layers.{i - (i in previous)}."
            kind = "attention" if op in "M*" else "ffn"
            c = p + kind + "_connection."
            x = rms(sigmoid(w[c + "reader.read_logit"]) @ streams) * w[p + kind + "_norm.weight"]
            a = p + "attention."
            if op in "M*": saved = streams.copy()  # the shortcut of the MoE after this mixer
            if op == "M":
                conv = {}
                for key in "qkv":
                    z = mv(a + "w" + key + ".weight", x)
                    window = np.vstack([history[i][key], z])
                    history[i][key] = window[1:]
                    conv[key] = silu((w[a + key + "_conv1d.weight"] * window.T).sum(1))
                q = l2(conv["q"].reshape(QK, DK)) / np.sqrt(DK)
                k, v = l2(conv["k"].reshape(QK, U, DK)), conv["v"].reshape(VH, U, DV)
                beta = sigmoid(mv(a + "w_beta.weight", x)).reshape(VH, U)
                decay = -np.exp(w[a + "decay.A_log"]) * np.logaddexp(mv(a + "w_decay.weight", x) + w[a + "decay.dt_bias"], 0)
                gate = silu(mv(a + "wo_gate.weight", x)).reshape(VH, DV)
                out = np.zeros((VH, DV))
                for h in range(VH):
                    S, kh = state[i][h], h // (VH // QK)
                    S *= np.exp(decay[h])
                    for u in range(U):
                        S += beta[h, u] * np.outer(k[kh, u], v[h, u] - k[kh, u] @ S)
                    out[h] = q[kh] @ S
                y = mv(a + "wo.weight", rms(out * gate).ravel() * w[a + "o_norm.weight"])
            elif op == "-":
                y = ffn(x, p + "ffn.ffn")
            elif op == "*":
                keys, values, index = cache[i]
                q = mv(a + "wq.weight", x).reshape(HEADS, HEAD_DIM)
                keys.append(mv(a + "wk.weight", x))
                values.append(mv(a + "wv.weight", x))
                b = a + "indexer."
                index.append(norm(mv(b + "wk.weight", x), b + "k_norm"))
                iq = mv(b + "wq_b.weight", norm(x, b + "q_input_norm")).reshape(d["n_heads"], d["head_dim"])
                rank = np.maximum(np.array(index) @ iq.T, 0) @ mv(b + "weights_proj.weight", x)
                use = np.argsort(-rank, kind="stable")[:d["topk"]]
                s = q @ np.array(keys)[use].T / np.sqrt(HEAD_DIM)
                probs = np.exp(s - s.max(1, keepdims=True))
                y = mv(a + "wo.weight", ((probs / probs.sum(1, keepdims=True)) @ np.array(values)[use]).ravel())
            else:
                z = rms(sigmoid(w[p + "shortcut_moe_reader.read_logit"]) @ saved) * w[p + "shortcut_moe_pre_norm.weight"]
                scores = sigmoid(mv(p + "gate.weight", z))
                use = np.argsort(-(scores + w[p + "router_biases"]), kind="stable")[:m["num_experts_per_tok"]]
                latent = mv(p + "routed_expert_down_proj.weight", z)
                routed = sum(scores[e] * ffn(latent, p + f"experts.{e}") for e in use)
                routed = rms(routed * m["routed_scale"] / scores[use].sum()) * w[p + "routed_expert_norm.weight"]
                y = ffn(x, p + "shared_experts") + mv(p + "routed_expert_up_proj.weight", routed)
            streams *= 1 - FORGET * sigmoid(-w[c + "writer.discount.retention_logit"])[:, None]
            streams += 2 * sigmoid(w[c + "writer.write_logit"])[:, None] * y
            if trace is not None and pattern[i + 1:i + 2] != "E": trace[-1].append(streams.copy())
        if trace is None:
            readout = rms(sigmoid(w["wide_residual_readout.read_logit"]) @ streams) * w["norm.weight"]
            logits.append(mv("output.weight", readout))
    return np.array(logits)


def main():
    root = Path(__file__).resolve().parents[1]
    binary = str(root / "build" / "c2si")
    tensors, weights, scaled = fixture()
    with tempfile.TemporaryDirectory() as directory:
        d = Path(directory)
        (d / "params.json").write_text(json.dumps(P))
        names = sorted(tensors)
        shards = {"a.safetensors": names[::2], "b.safetensors": names[1::2]}
        for shard, keys in shards.items(): write_safetensors(d / shard, {k: tensors[k] for k in keys})
        (d / "consolidated.safetensors.index.json").write_text(
            json.dumps({"weight_map": {k: s for s, keys in shards.items() for k in keys}}))
        shown = subprocess.run([binary, "inspect", directory], capture_output=True, text=True, check=True).stdout
        for line in ("4 stored layers", "block recurrent, applications 0", "block ffn, applications 1",
                     "block recurrent_moe, applications 3", "block attention_moe, applications 2", "ignored 1",
                     "native lowering applies: CPU with sparse indexed attention"):
            assert line in shown, f"inspect does not show {line!r}:\n{shown}"
        worst = 0.
        rng = np.random.default_rng(3)
        for T in (1, TOPK, TOPK + 3, 11):
            ids = [int(i) for i in rng.integers(V, size=T)]
            out = d / "hidden.bin"
            subprocess.run([binary, "hidden", directory, str(out)], input=f"{T} {' '.join(map(str, ids))}\n",
                           text=True, check=True, capture_output=True)
            got = np.fromfile(out, dtype=np.float32)[-T * V:].reshape(T, V)
            want = reference(P, weights, scaled, ids, PREVIOUS)
            error = np.abs(got - want).max()
            assert np.allclose(got, want, atol=3e-5, rtol=3e-5), f"{T} tokens: max error {error}"
            worst = max(worst, error)
        # A layer reusing another's index selection is refused by name.
        shared = dict(P, dsa=dict(P["dsa"], sharing=P["dsa"]["sharing"].replace("full", "shared")))
        (d / "params.json").write_text(json.dumps(shared))
        refused = subprocess.run([binary, "inspect", directory], capture_output=True, text=True)
        assert refused.returncode and '"shared"' in refused.stderr, refused.stderr
    print(f"check_hybrid_reference: {PATTERN} through the shared reference matches NumPy (max error {worst:.2g})")


if __name__ == "__main__":
    main()
