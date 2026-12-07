"""Exercise the mapped DSpark loader and optional one-block reference on a tiny checkpoint."""

import copy
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile


def write_sidecar(path, header, payload):
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    path.write_bytes(struct.pack("<Q", len(text)) + text + payload)


def fixture(width, vocab, padded, visits, context, cap):
    heads, kv_heads, dim, hidden, layers, rank = 2, 1, 4, 8, 3, 2
    mtp = dict(hidden_size=width, num_hidden_layers=layers, num_attention_heads=heads, num_key_value_heads=kv_heads,
               head_dim=dim, intermediate_size=hidden, max_position_embeddings=context, block_size=4, markov_rank=rank,
               torch_dtype="bfloat16", markov_head_type="rnn_hidden", q_bias=False, o_bias=False, rms_norm_eps=1e-6,
               rope_theta=1000000, local_layer_ids=[0, 2], sliding_window_size=2, target_layer_ids=visits)
    shapes = {
        "fuse_weight": [layers + 1, len(visits)], "mask_embed": [width], "norm.weight": [width],
        "markov_head.dflare_norm.weight": [width], "markov_head.hidden_out.bias": [width],
        "markov_head.hidden_out.weight": [width, rank], "markov_head.markov_w1.weight": [padded, rank],
        "markov_head.rnn_proj.bias": [3 * rank], "markov_head.rnn_proj.weight": [3 * rank, 2 * (width + rank)],
    }
    layer_shapes = {
        "dflare_norm.weight": [width], "input_layernorm.weight": [width], "post_attention_layernorm.weight": [width],
        "self_attn.q_norm.weight": [dim], "self_attn.k_norm.weight": [dim], "self_attn.k_norm_ctx.weight": [dim],
        "self_attn.q_proj.weight": [heads * dim, width], "self_attn.k_proj.weight": [kv_heads * dim, width],
        "self_attn.v_proj.weight": [kv_heads * dim, width], "self_attn.o_proj.weight": [width, heads * dim],
        "self_attn.k_proj_ctx.weight": [kv_heads * dim, width], "self_attn.v_proj_ctx.weight": [kv_heads * dim, width],
        "mlp.gate_proj.weight": [hidden, width], "mlp.up_proj.weight": [hidden, width], "mlp.down_proj.weight": [width, hidden],
    }
    for l in range(layers):
        shapes.update({f"layers.{l}.{name}": shape for name, shape in layer_shapes.items()})
    header = {"__metadata__": {"format": "pt"}}
    payload = bytearray()
    for name, shape in shapes.items():
        count = shape[0] * (shape[1] if len(shape) == 2 else 1)
        start = len(payload)
        words = [0x3f80] if "norm" in name else [0xbe00, 0x3d80, 0x3e00, 0xbd80, 0x0000]
        payload.extend(b"".join(struct.pack("<H", words[(i + start // 2) % len(words)]) for i in range(count)))
        header[name] = dict(dtype="BF16", shape=shape, data_offsets=[start, len(payload)])
    assert len(shapes) == 54 and cap > 0 and vocab <= padded
    return mtp, header, payload


def run(binary, command, prompt=None):
    return subprocess.run([binary, *command], input=prompt, text=True, capture_output=True, check=False)


def greedy_rows(binary, root, ids, width, vocab, visits):
    dump = root / "target.hidden"
    process = run(binary, [str(root), "--hidden", str(dump)], f"{len(ids)} {' '.join(map(str, ids))}\n")
    assert process.returncode == 0, process.stderr
    output = dump.read_bytes()
    dump.unlink()
    start = (visits + 1) * len(ids) * width * 4
    return [max(range(vocab), key=row.__getitem__) for row in struct.iter_unpack(f"<{vocab}f", output[start:])]


def native_requests(binary, args, request, directory=None, drafts="0", reuse="0"):
    settings = dict(os.environ, MODEL_PREFILL="neon", MODEL_KV="0", MODEL_DRAFT=drafts, MODEL_REUSE=reuse,
                    MODEL_THREADS="2", MODEL_LOCK="0", MODEL_MEMORY="96M")
    settings.pop("MODEL_MTP_DIR", None)
    settings.pop("QWEN_MTP_DIR", None)
    if drafts is None:
        settings.pop("MODEL_DRAFT", None)
        settings.pop("QWEN_DRAFT", None)
    if directory:
        settings["MODEL_MTP_DIR"] = str(directory)
    p = subprocess.run([binary, *args], env=settings, input=request, text=True, capture_output=True, check=False)
    assert p.returncode == 0, p.stderr
    batches = []
    tokens = []
    for line in p.stdout.splitlines():
        if line.startswith("TOKEN "):
            tokens.append(int(line.split()[1]))
        elif line.startswith("METRICS "):
            batches.append((tokens, json.loads(line.removeprefix("METRICS "))))
            tokens = []
    assert not tokens and batches, p.stdout
    return batches, p.stderr


def check_native(builder, root, config, header, payload):
    prepared = subprocess.run([builder, str(root)], env=dict(os.environ, MODELC_KEEP="1"), text=True, capture_output=True, check=False)
    assert prepared.returncode == 0, prepared.stdout + prepared.stderr
    path = re.search(r"^test_inkling_native: binary kept in (build/inkling\.[A-Za-z0-9]+)$", prepared.stdout, re.M)
    assert path, prepared.stdout
    build = Path(path[1]).resolve()
    native = build / "bin"
    try:
        assert json.loads(subprocess.check_output([native, "info"], text=True))["dspark"] is True
        limit = 20
        prompt = [5, 17, 42, 99] + [(13 * i + 21) % 97 + 1 for i in range(12)]
        request = f"{len(prompt)} {' '.join(map(str, prompt))}\n"
        [(baseline, _)], _ = native_requests(native, ["generate", str(limit)], request)
        assert len(baseline) > 2 and any(tok != baseline[1] for tok in baseline[2:]), baseline
        [(mapped, stats)], _ = native_requests(native, ["generate", str(limit)], request, root, "3")
        assert mapped == baseline and stats["mtp_proposed"] > 0, (mapped, baseline, stats)

        # A controlled head proposes the baseline's second token repeatedly, giving both accepted and rejected trials.
        # The target binary still reads its existing embedded weights, and the draft uses this BF16 head on its own.
        fixed = root / "fixed"
        fixed.mkdir()
        (fixed / "config.json").write_text(json.dumps(config))
        data = bytearray(payload)
        begin, end = header["markov_head.hidden_out.weight"]["data_offsets"]
        data[begin:end] = bytes(end - begin)
        begin, end = header["markov_head.hidden_out.bias"]["data_offsets"]
        data[begin:end] = struct.pack("<H", 0x4280) + bytes(end - begin - 2)  # BF16 64
        write_sidecar(fixed / "mtp.safetensors", header, data)
        target = config["text_config"]
        width, padded = target["hidden_size"], target["vocab_size"]
        raw_head = bytearray(padded * width * 2)
        struct.pack_into("<H", raw_head, baseline[1] * width * 2, 0x3f80)
        write_sidecar(fixed / "model.safetensors", {"model.llm.unembed.weight": dict(
            dtype="BF16", shape=[padded, width], data_offsets=[0, len(raw_head)])}, raw_head)
        requests = f"generate {limit}\n{request}" * 2
        repeated, _ = native_requests(native, ["serve"], requests, fixed, "3", reuse="1")
        assert len(repeated) == 2
        for tokens, metrics in repeated:
            assert tokens == baseline and metrics["reused_tokens"] == 0, (tokens, baseline, metrics)
            assert 0 < metrics["accepted_drafts"] < metrics["mtp_proposed"], metrics
            assert 0 < metrics["mtp_verify_ms"] <= metrics["decode_ms"], metrics
            assert 0 < metrics["mtp_context_ms"] <= metrics["prefill_ms"] + metrics["decode_ms"], metrics
        for short in (1, 2):
            [(tokens, metrics)], _ = native_requests(native, ["generate", str(short)], request, fixed, "3")
            assert tokens == baseline[:short] and metrics.get("mtp_proposed", 0) == short - 1, (tokens, metrics)
        [(tokens, metrics)], _ = native_requests(native, ["generate", "2"], request, fixed, None)
        assert tokens == baseline[:2] and "mtp_proposed" not in metrics, (tokens, metrics)
        (fixed / "mtp.safetensors").unlink()
        [(without, metrics)], stderr = native_requests(native, ["generate", str(limit)], request, fixed, "3")
        assert without == baseline and "mtp_proposed" not in metrics and "is absent" in stderr
        print("DSpark native: BF16 readout, accepted and rejected proposals, two serve turns, and absent-sidecar fallback match greedy")
    finally:
        shutil.rmtree(build)


def main(binary, tiny=None, native_builder=None):
    with tempfile.TemporaryDirectory(prefix="modelc-dspark-") as scratch:
        root = Path(scratch)
        if tiny:
            tiny = Path(tiny).resolve()
            config = json.loads((tiny / "config.json").read_text())
            target = config["text_config"]
            for name in ("model.safetensors", "hf_quant_config.json", "tokenizer.json"):
                (root / name).symlink_to(tiny / name)
        else:
            target = dict(hidden_size=4, num_hidden_layers=4, vocab_size=10, unpadded_vocab_size=9,
                          final_logit_softcapping=2, model_max_length=32,
                          loop_config=dict(core_start=1, core_end=3, num_passes=2, is_varloop=False))
            config = dict(model_type="inkling2_loop", text_config=target)
        loop = target["loop_config"]
        end = target["num_hidden_layers"] + (loop["num_passes"] - 1) * (loop["core_end"] - loop["core_start"])
        mtp, header, data = fixture(target["hidden_size"], target["unpadded_vocab_size"], target["vocab_size"],
                                    [0, loop["core_start"], loop["core_end"], end], target.get("model_max_length", 32),
                                    target["final_logit_softcapping"])
        config["mtp_config"] = mtp
        (root / "config.json").write_text(json.dumps(config))
        sidecar = root / "mtp.safetensors"
        write_sidecar(sidecar, header, data)
        args = ["--dspark-checkpoint", str(root)]
        good = run(binary, args)
        assert good.returncode == 0 and "3 layers, 4 taps, rank 2, block 4" in good.stdout, good.stderr
        if tiny:
            ids = [5, 17, 42, 99]
            proposal = run(binary, [str(root), "--dspark"], f"{len(ids)} {' '.join(map(str, ids))}\n")
            assert proposal.returncode == 0, proposal.stderr
            match = re.fullmatch(r"DSpark anchor (\d+), proposed ((?:\d+ ){2}\d+), accepted ([0-3]), target next (\d+)\n", proposal.stdout)
            assert match, proposal.stdout
            anchor, accepted, next_id = map(int, (match[1], match[3], match[4]))
            drafts = list(map(int, match[2].split()))
            width, vocab = target["hidden_size"], target["unpadded_vocab_size"]
            assert anchor == greedy_rows(binary, root, ids, width, vocab, end)[-1]
            target_ids = greedy_rows(binary, root, [*ids, anchor, *drafts], width, vocab, end)[len(ids):]
            assert target_ids[:accepted] == drafts[:accepted] and target_ids[accepted] == next_id
            assert accepted == len(drafts) or next_id != drafts[accepted]
            if native_builder:
                check_native(native_builder, root, config, header, data)
        for problem, expected in (("shape", "wrong BF16 shape"), ("overlap", "overlaps"), ("fraction", "fractional start offset")):
            bad = copy.deepcopy(header)
            if problem == "shape":
                bad["markov_head.hidden_out.weight"]["shape"].reverse()
            elif problem == "overlap":
                bad["layers.0.self_attn.k_norm.weight"]["data_offsets"] = bad["layers.0.self_attn.q_norm.weight"]["data_offsets"]
            else:
                bad["mask_embed"]["data_offsets"][0] += 0.5
            write_sidecar(sidecar, bad, data)
            failure = run(binary, args)
            assert failure.returncode and expected in failure.stderr, (problem, failure.stderr)
        print("DSpark sidecar: valid schema, corruption refused" + (", tiny proposal verified" if tiny else ""))


if __name__ == "__main__":
    main(*sys.argv[1:])
