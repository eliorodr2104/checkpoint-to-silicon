#!/usr/bin/env python3
"""Tiny random inkling2_loop checkpoint in the layout of thinkingmachines/Inkling-2-Mini: nested config.json
(model_type inkling2_loop, text_config with loop_config), tensor names model.llm.*, routers BF16 with an F32 bias,
attention-residual and message queries F32, experts stacked as w13 (gate and up rows interleaved) and w2. Experts of
layers 0-5 are NVFP4 (U8 codes, F8_E4M3 scale per 16 columns, per-expert amax / 2688), of layers 6-7 MXFP8 (F8_E4M3
values, E8M0 scale per 32 columns), with an hf_quant_config.json naming the groups as the real one does.

8 layers in attention-residual blocks of 2; layers 2-5 looped 3 times (2 blocks per pass, as the real 6-17); full
attention on layers 1, 3 and 7 (one before, one inside and one after the loop), sliding windows elsewhere. The sizes
are small and the thresholds low so that every nonlinearity is visible in a 24-token row: window 6, relative extent 12,
log scaling from position 8, query/key and relative-state clipping at about the median norm, softcaps on the experts and
the logits, a padded head (vocab 320, 300 used) whose padded rows are random. Deterministic (numpy seed 0).
tokenizer.json: byte-level BPE without merges (byte b is token 2 + b) behind the o200k split, so the compiler can
tokenize the corpora (compile, gate). Needs numpy only.
Usage: make_tiny_inkling.py OUT_DIR"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

TEXT = dict(
    model_type='inkling2_loop_text', torch_dtype='bfloat16', hidden_size=64, num_hidden_layers=8, vocab_size=320,
    unpadded_vocab_size=300, num_attention_heads=4, num_key_value_heads=2, head_dim=16, swa_num_attention_heads=4,
    swa_num_key_value_heads=1, swa_head_dim=16, d_rel=4, rel_extent=12, sliding_window_size=6, q_bias=False,
    o_bias=False, log_scaling_n_floor=8, log_scaling_alpha=0.1, rms_norm_eps=1e-5, use_value_norm_no_gamma=True,
    qk_l2_clip_threshold=1.2, rel_l2_clip_threshold=0.7,
    layer_types=['hybrid_sliding', 'hybrid', 'hybrid_sliding', 'hybrid', 'hybrid_sliding', 'hybrid_sliding',
                 'hybrid_sliding', 'hybrid'],
    local_layer_ids=[0, 2, 4, 5, 6], sconv_kernel_size=4, final_logit_softcapping=2.0, n_layers_per_attn_res_block=2,
    attn_res_normalize_values=True, n_routed_experts=8, num_experts_per_tok=3, n_shared_experts=0,
    intermediate_size=32, mlp_gate_softcap=0.5, mlp_up_softcap=1.0, route_scale=2.5, use_gate_bias=True,
    eos_token_id=1, loop_config=dict(core_start=2, core_end=6, num_passes=3, gate_rank=8, is_varloop=False))
CONFIG = dict(dtype='bfloat16', architectures=['Inkling2LoopForConditionalGeneration'], model_type='inkling2_loop',
              eos_token_id=1, text_config=TEXT, quantization_config=dict(quant_method='modelopt', quant_algo='NVFP4'))
NVFP4_LAYERS, MXFP8_LAYERS = range(0, 6), range(6, 8)

E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], np.float32)


def fp8_table():
    """The 256 float8_e4m3fn values (NaN at 0x7f and 0xff)."""
    b = np.arange(256)
    sign, exponent, mantissa = np.where(b & 0x80, -1.0, 1.0), (b >> 3) & 15, b & 7
    value = np.where(exponent == 0, mantissa / 8 * 2.0 ** -6, (1 + mantissa / 8) * 2.0 ** (exponent - 7.0)) * sign
    value[(b & 0x7f) == 0x7f] = np.nan
    return value.astype(np.float32)


FP8 = fp8_table()
FP8_POSITIVE = FP8[:127]  # 0x00..0x7e, increasing


def to_fp8(x):
    """Nearest float8_e4m3fn code of each value (saturating at 448)."""
    a = np.clip(np.abs(x), 0, 448)
    i = np.clip(np.searchsorted(FP8_POSITIVE, a), 1, 126)
    i -= (a - FP8_POSITIVE[i - 1]) <= (FP8_POSITIVE[i] - a)
    return (i | np.where(x < 0, 0x80, 0)).astype(np.uint8)


def nvfp4(w):
    """[E, R, C] floats -> codes [E, R, C/2] (even column in the low nibble), scales [E, R, C/16], amax [E], 2688."""
    E, R, C = w.shape
    amax = np.abs(w).reshape(E, -1).max(1).astype(np.float32)
    factor = amax / np.float32(2688)
    blocks = w.reshape(E, R, C // 16, 16)
    scale = to_fp8(np.abs(blocks).max(-1) / 6 / factor[:, None, None])
    step = FP8[scale] * factor[:, None, None]
    x = np.abs(blocks) / np.where(step > 0, step, 1)[..., None]
    code = np.abs(x[..., None] - E2M1).argmin(-1) | np.where(blocks < 0, 8, 0)
    code = code.reshape(E, R, C).astype(np.uint8)
    return code[..., 0::2] | code[..., 1::2] << 4, scale, amax, np.array([2688], np.float32)


def mxfp8(w):
    """[E, R, C] floats -> F8_E4M3 values [E, R, C], E8M0 scales [E, R, C/32] (2^(s - 127))."""
    E, R, C = w.shape
    blocks = w.reshape(E, R, C // 32, 32)
    exponent = np.floor(np.log2(np.maximum(np.abs(blocks).max(-1), 1e-30))).astype(np.int64) - 8
    values = to_fp8(blocks / np.exp2(exponent.astype(np.float64))[..., None])
    return values.reshape(E, R, C), (exponent + 127).astype(np.uint8)


def bf16(a):
    bits = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)
    return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def write_safetensors(path, tensors):
    """tensors: name -> (dtype, array); F32/BF16 from float arrays, U8/F8_E4M3 from uint8 arrays."""
    header, offset, blobs = {}, 0, []
    for name, (dtype, a) in tensors.items():
        data = (bf16(a) if dtype == 'BF16' else a.astype(np.float32) if dtype == 'F32' else a.astype(np.uint8)).tobytes()
        header[name] = dict(dtype=dtype, shape=list(a.shape), data_offsets=[offset, offset + len(data)])
        offset += len(data)
        blobs.append(data)
    text = json.dumps(header).encode()
    text += b' ' * (-len(text) % 8)
    with open(path, 'wb') as f:
        f.write(struct.pack('<Q', len(text)) + text)
        for b in blobs: f.write(b)


def weights(c, rng):
    W, L, V, E, F, R = (c[k] for k in ('hidden_size', 'num_hidden_layers', 'vocab_size', 'n_routed_experts',
                                       'intermediate_size', 'd_rel'))
    loop, K, block = c['loop_config'], c['sconv_kernel_size'], c['n_layers_per_attn_res_block']
    normal = lambda *shape, std=0.05: rng.normal(0, std, shape).astype(np.float32)
    near1 = lambda *shape: (1 + 0.2 * rng.standard_normal(shape)).astype(np.float32)
    bf, f32 = lambda a: ('BF16', a), lambda a: ('F32', a)
    t = {'model.llm.embed.weight': bf(normal(V, W, std=0.5)), 'model.llm.embed_norm.weight': bf(near1(W)),
         'model.llm.norm.weight': bf(near1(W)), 'model.llm.unembed.weight': bf(normal(V, W, std=0.15)),
         'model.llm.attn_res.output_query': f32(normal(W, std=0.25))}
    loops = loop['core_end'] - loop['core_start']
    t['model.llm.middle_cycle_cross_pass_queries'] = f32(normal(2 * loops, W, std=0.25))
    t['model.llm.middle_cycle_cross_pass_kv_queries'] = f32(normal(2 * loops, W, std=0.25))
    for l in range(L):
        full = c['layer_types'][l] == 'hybrid'
        H, KV, D = ((c['num_attention_heads'], c['num_key_value_heads'], c['head_dim']) if full else
                    (c['swa_num_attention_heads'], c['swa_num_key_value_heads'], c['swa_head_dim']))
        extent = c['rel_extent'] if full else c['sliding_window_size']
        p = f'model.llm.layers.{l}.'
        if l > 0: t[f'model.llm.attn_res.attn_queries.{l - 1}'] = f32(normal(*((3, W) if full else (W,)), std=0.25))
        t[f'model.llm.attn_res.mlp_queries.{l}'] = f32(normal(W, std=0.25))
        if full:
            for n in 'qkv': t[p + f'{n}_input_norm.weight'] = bf(near1(W))
            for n in 'kv': t |= {p + f'attn.{n}_sconv.static_w': bf(normal(K, KV * D, std=0.15)),
                                 p + f'attn.{n}_sconv.weight_proj': bf(normal(KV * K, W, std=0.15))}
        else:
            t[p + 'attn_norm.weight'] = bf(near1(W))
            for n in 'kv': t[p + f'attn.{n}_sconv.weight'] = bf(normal(KV * D, 1, K, std=0.15))
        t |= {p + 'mlp_norm.weight': bf(near1(W)),
              p + 'attn.wq_du.weight': bf(normal(H * D, W)), p + 'attn.wk_dv.weight': bf(normal(KV * D, W)),
              p + 'attn.wv_dv.weight': bf(normal(KV * D, W)), p + 'attn.q_l2_clip.scale': bf(near1(H, D)),
              p + 'attn.wr_du.weight': bf(normal(H * R, W)), p + 'attn.rel_l2_clip.scale': bf(near1(H, R)),
              p + 'attn.rel_logits_proj.proj': bf(normal(R, extent, std=0.5)),
              p + 'attn.attn_sink_proj.weight': bf(normal(H, W, std=0.15)),
              p + 'attn.gate_attn.weight': bf(normal(H * D, W)), p + 'attn.wo_ud.weight': bf(normal(W, H * D, std=0.15)),
              p + 'attn_sconv.weight': bf(normal(W, 1, K, std=0.15)), p + 'mlp_sconv.weight': bf(normal(W, 1, K, std=0.15)),
              p + 'mlp.gate.weight': bf(normal(E, W, std=0.25)), p + 'mlp.gate.bias': f32(normal(E, std=0.15))}
        if loop['core_start'] <= l < loop['core_end']:
            for n in ('attn', 'k', 'v', 'mlp'):
                q = p + f'controllers.{n}.'
                t |= {q + 'down_weight': bf(normal(loop['gate_rank'], 2 * W, std=0.15)),
                      q + 'forget_weight': bf(normal(W, loop['gate_rank'], std=0.15)),
                      q + 'gain_weight': bf(normal(W, loop['gate_rank'], std=0.15))}
        gate, up, down = normal(E, F, W, std=0.15), normal(E, F, W, std=0.15), normal(E, W, F, std=0.15)
        w13 = np.stack((gate, up), axis=2).reshape(E, 2 * F, W)  # checkpoint rows: gate 0, up 0, gate 1, up 1, ...
        for name, w in (('w13_weight', w13), ('w2_weight', down)):
            q = p + 'mlp.experts.' + name
            if l in NVFP4_LAYERS:
                codes, scale, amax, denominator = nvfp4(w)
                t |= {q: ('U8', codes), q + '_scale': ('F8_E4M3', scale), q + '_amax': f32(amax),
                      q + '_outer_scale_denominator': f32(denominator)}
            else:
                values, scale = mxfp8(w)
                t |= {q: ('F8_E4M3', values), q + '_scale': ('U8', scale)}
    return t


def quant_config(tensors):
    expert = lambda layers, suffix: [f'model.llm.layers.{l}.mlp.experts.{w}' for l in layers for w in ('w13_weight', 'w2_weight')]
    rest = sorted(n for n, (d, _) in tensors.items() if d == 'BF16' and n != 'model.llm.unembed.weight')
    return {'model': {'parameter_groups': [
        dict(compute_dtype='float32', output_dtype='float32', required_activation_quantization=None,
             tensors=sorted(n for n, (d, _) in tensors.items() if d == 'F32' and '_amax' not in n and '_outer' not in n),
             weight_block_shape=[], weight_transform='cast'),
        dict(compute_dtype='bfloat16', output_dtype='bfloat16', required_activation_quantization=None, tensors=rest,
             weight_block_shape=[], weight_transform='cast'),
        dict(compute_dtype='nvfp4', output_dtype='uint8', required_activation_quantization=dict(
            amax_type='per_token', block_size=16, format='nvfp4_e2m1', rounding='nearest', scale_dtype='float8_e4m3fn',
            scale_selection_rule='fouroversix_mae'), tensors=expert(NVFP4_LAYERS, ''), weight_block_shape=[1, 16],
             weight_scale_format='amax_denominator', weight_transform='nvfp4_nearest'),
        dict(compute_dtype='mxfp8', output_dtype='float8_e4m3fn', required_activation_quantization=dict(
            block_size=32, format='mxfp8_e4m3', rounding='nearest', scale_dtype='ue8m0'), tensors=expert(MXFP8_LAYERS, ''),
             weight_block_shape=[32, 32], weight_transform='mxfp8_nearest'),
        dict(compute_dtype='bfloat16', fwd_output_dtype='float32', output_dtype='bfloat16',
             required_activation_quantization=None, tensors=['model.llm.unembed.weight'], weight_block_shape=[],
             weight_transform='cast')]}, 'quant_method': 'inkling2'}


O200K = "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"


def write_tokenizer(d):
    """Byte-level BPE without merges: byte b is token 2 + b (GPT-2's byte-to-character map), split as o200k."""
    chars = [b for b in range(256) if 33 <= b <= 126 or 161 <= b <= 172 or 174 <= b <= 255]
    extra = [b for b in range(256) if b not in chars]
    to_char = {b: chr(b) for b in chars} | {b: chr(256 + i) for i, b in enumerate(extra)}
    split = dict(type='Split', pattern=dict(Regex=O200K), behavior='Isolated', invert=False)
    level = dict(type='ByteLevel', add_prefix_space=False, trim_offsets=True, use_regex=False)
    (d / 'tokenizer.json').write_text(json.dumps(dict(
        version='1.0', added_tokens=[], normalizer=None, pre_tokenizer=dict(type='Sequence', pretokenizers=[split, level]),
        model=dict(type='BPE', vocab={to_char[b]: 2 + b for b in range(256)}, merges=[]))))


def main():
    if len(sys.argv) != 2: sys.exit(__doc__)
    d = Path(sys.argv[1])
    d.mkdir(parents=True, exist_ok=True)
    tensors = weights(TEXT, np.random.default_rng(0))
    (d / 'config.json').write_text(json.dumps(CONFIG, indent=2))
    (d / 'hf_quant_config.json').write_text(json.dumps(quant_config(tensors), indent=2))
    write_safetensors(d / 'model.safetensors', tensors)
    write_tokenizer(d)
    print(d)


if __name__ == '__main__':
    main()
