#!/usr/bin/env python3
"""Independent MLX forward pass of a dense Llama/Qwen checkpoint (q/k norms, separate head, RoPE scaling), to check
`modelc score` (FP32 reference).
Reads "COUNT ID ..." sequences from stdin and prints the same SCORE line for float32 and for float16 weights and
activations with the FP32 MLX configuration, so the C reference can be compared with both."""
import argparse
import json
import sys
from pathlib import Path


def inverse_frequencies(config, dim):
    """Rotary inverse frequencies with transformers' rope_scaling rules (default, linear, llama3)."""
    import math
    theta = config.get('rope_theta', 10000.0)
    inv = [theta ** (-2 * i / dim) for i in range(dim // 2)]
    s = config.get('rope_scaling') or {}
    kind, factor = s.get('rope_type', s.get('type', 'default')), s.get('factor', 1.0)
    if kind == 'linear': return [f / factor for f in inv]
    if kind != 'llama3': return inv
    low, high, original = s['low_freq_factor'], s['high_freq_factor'], s['original_max_position_embeddings']
    out = []
    for f in inv:
        wavelength = 2 * math.pi / f
        if wavelength < original / high: out.append(f)
        elif wavelength > original / low: out.append(f / factor)
        else:
            smooth = (original / wavelength - low) / (high - low)
            out.append((1 - smooth) * f / factor + smooth * f)
    return out

def score(weights, config, ids, dtype):
    import mlx.core as mx
    W = {k: v.astype(dtype) for k, v in weights.items()}
    heads, kv, width = config['num_attention_heads'], config['num_key_value_heads'], config['hidden_size']
    dim = config.get('head_dim') or width // heads
    eps, theta = config['rms_norm_eps'], config.get('rope_theta', 10000.0)
    periods = mx.array([1 / f for f in inverse_frequencies(config, dim)], dtype=mx.float32)  # MLX takes 1 / frequency
    tokens = mx.array(ids)[None]
    x = W['model.embed_tokens.weight'][tokens[:, :-1]]
    T = x.shape[1]
    def lin(name, v):
        y = v @ W[name + '.weight'].T
        return y + W[name + '.bias'] if name + '.bias' in W else y
    for l in range(config['num_hidden_layers']):
        p = f'model.layers.{l}.'
        h = mx.fast.rms_norm(x, W[p + 'input_layernorm.weight'], eps)
        q = lin(p + 'self_attn.q_proj', h).reshape(1, T, heads, dim).transpose(0, 2, 1, 3)
        k = lin(p + 'self_attn.k_proj', h).reshape(1, T, kv, dim).transpose(0, 2, 1, 3)
        v = lin(p + 'self_attn.v_proj', h).reshape(1, T, kv, dim).transpose(0, 2, 1, 3)
        if p + 'self_attn.q_norm.weight' in W:
            q = mx.fast.rms_norm(q, W[p + 'self_attn.q_norm.weight'], eps)
            k = mx.fast.rms_norm(k, W[p + 'self_attn.k_norm.weight'], eps)
        q = mx.fast.rope(q, dim, traditional=False, base=None, scale=1.0, offset=0, freqs=periods)
        k = mx.fast.rope(k, dim, traditional=False, base=None, scale=1.0, offset=0, freqs=periods)
        a = mx.fast.scaled_dot_product_attention(q, k, v, scale=dim ** -0.5, mask='causal')
        x = x + lin(p + 'self_attn.o_proj', a.transpose(0, 2, 1, 3).reshape(1, T, heads * dim))
        h = mx.fast.rms_norm(x, W[p + 'post_attention_layernorm.weight'], eps)
        g = lin(p + 'mlp.gate_proj', h)
        x = x + lin(p + 'mlp.down_proj', g * mx.sigmoid(g) * lin(p + 'mlp.up_proj', h))
    x = mx.fast.rms_norm(x, W['model.norm.weight'], eps)
    head = W.get('lm_head.weight', W['model.embed_tokens.weight'])
    logits = (x @ head.T).astype(mx.float32)[0]
    target = tokens[0, 1:]
    nll = mx.logsumexp(logits, axis=-1) - mx.take_along_axis(logits, target[:, None], axis=-1)[:, 0]
    hits = mx.sum(mx.argmax(logits, axis=-1) == target)
    return float(mx.sum(nll).item()), T, int(hits.item())

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', type=Path)
    args = p.parse_args()
    config = json.loads((args.model / 'config.json').read_text())
    if config.get('model_type') not in ('llama', 'qwen2', 'qwen3'):
        p.error(f"{config.get('model_type')}: this checker supports dense Llama and Qwen only; use check_inkling.py for Inkling")
    import mlx.core as mx
    files = sorted(args.model.glob('*.safetensors'))
    weights = {}
    for f in files: weights.update(mx.load(str(f)))
    numbers = [int(x) for x in sys.stdin.read().split()]
    sequences = []
    while numbers:
        n = numbers[0]; sequences.append(numbers[1:1 + n]); numbers = numbers[1 + n:]
    for name, dtype in (('float32', mx.float32), ('float16', mx.float16)):
        total = [0.0, 0, 0]
        for ids in sequences:
            nll, n, hits = score(weights, config, ids, dtype)
            total[0] += nll; total[1] += n; total[2] += hits
        print(f'{name:8} SCORE {total[0] / total[1]:.12f} {total[1]} {total[2]}')

if __name__ == '__main__':
    main()
