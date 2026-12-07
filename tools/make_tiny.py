#!/usr/bin/env python3
"""Tiny random checkpoints in Hugging Face layout, to test the compiler on model families we have not downloaded.
qwen3: q/k norms, no biases, 128-dimension heads, attention width 512 != model width 256, tied embeddings.
llama: no biases, separate head, Llama 3 RoPE scaling.
qwen2: the Qwen2.5-1.5B attention shape: q/k/v biases, 128-dimension heads, 6 query heads per KV head, attention
width = model width = 1536 (wider than SME_WIDE, so every SME input is split in spans).
qwen3moe: the qwen3_moe config keys and tensor names of Qwen3-30B-A3B (router mlp.gate, mlp.experts.N.*), 8 experts of
width 128, top-2, norm_topk_prob, q/k norms, untied. Router weights are wider than the rest, so routing is decisive.
All reuse the Qwen2.5 tokenizer (vocab 151936). Needs numpy only.
Usage: make_tiny.py QWEN_DIR OUT_DIR [NAME ...]   (writes OUT_DIR/NAME, default every family)"""
import json
import shutil
import struct
import sys
from pathlib import Path

import numpy as np

COMMON = dict(hidden_size=256, intermediate_size=768, num_hidden_layers=2, num_attention_heads=4,
              num_key_value_heads=2, vocab_size=151936, rms_norm_eps=1e-6, max_position_embeddings=32768,
              hidden_act='silu', torch_dtype='bfloat16')
FAMILIES = {
    'tiny-qwen3': dict(COMMON, model_type='qwen3', architectures=['Qwen3ForCausalLM'], head_dim=128,
                       rope_theta=1000000.0, tie_word_embeddings=True, rope_scaling=None),
    'tiny-llama': dict(COMMON, model_type='llama', architectures=['LlamaForCausalLM'], head_dim=64,
                       rope_theta=500000.0, tie_word_embeddings=False,
                       rope_scaling=dict(rope_type='llama3', factor=32.0, low_freq_factor=1.0, high_freq_factor=4.0,
                                         original_max_position_embeddings=8192)),
    'tiny-qwen2': dict(COMMON, model_type='qwen2', architectures=['Qwen2ForCausalLM'], hidden_size=1536,
                       intermediate_size=2304, num_attention_heads=12, num_key_value_heads=2, head_dim=128,
                       rope_theta=1000000.0, tie_word_embeddings=True, rope_scaling=None),
    'tiny-qwen3moe': dict(COMMON, model_type='qwen3_moe', architectures=['Qwen3MoeForCausalLM'], head_dim=128,
                          rope_theta=1000000.0, tie_word_embeddings=False, rope_scaling=None, attention_bias=False,
                          decoder_sparse_step=1, mlp_only_layers=[], moe_intermediate_size=128, norm_topk_prob=True,
                          num_experts=8, num_experts_per_tok=2, output_router_logits=False, router_aux_loss_coef=0.001,
                          sliding_window=None, use_sliding_window=False),
}


def bf16(a):
    """float32 -> bfloat16 bits, round to nearest even."""
    bits = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)
    return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def write_safetensors(path, tensors):
    header, offset, blobs = {}, 0, []
    for name, a in tensors.items():
        data = bf16(a).tobytes()
        header[name] = dict(dtype='BF16', shape=list(a.shape), data_offsets=[offset, offset + len(data)])
        offset += len(data)
        blobs.append(data)
    text = json.dumps(header).encode()
    text += b' ' * (-len(text) % 8)
    with open(path, 'wb') as f:
        f.write(struct.pack('<Q', len(text)) + text)
        for b in blobs: f.write(b)


def weights(c, rng):
    W, F, D, H, KV = c['hidden_size'], c['intermediate_size'], c['head_dim'], c['num_attention_heads'], c['num_key_value_heads']
    normal = lambda *shape, std=0.02: rng.normal(0, std, shape).astype(np.float32)
    norm = lambda n: (1 + 0.1 * rng.standard_normal(n)).astype(np.float32)
    t = {'model.embed_tokens.weight': normal(c['vocab_size'], W, std=0.05), 'model.norm.weight': norm(W)}
    if not c['tie_word_embeddings']: t['lm_head.weight'] = normal(c['vocab_size'], W, std=0.05)
    for l in range(c['num_hidden_layers']):
        p = f'model.layers.{l}.'
        t |= {p + 'input_layernorm.weight': norm(W), p + 'post_attention_layernorm.weight': norm(W),
              p + 'self_attn.q_proj.weight': normal(H * D, W), p + 'self_attn.k_proj.weight': normal(KV * D, W),
              p + 'self_attn.v_proj.weight': normal(KV * D, W), p + 'self_attn.o_proj.weight': normal(W, H * D)}
        if c['model_type'] == 'qwen3_moe':
            E = c['moe_intermediate_size']
            t[p + 'mlp.gate.weight'] = normal(c['num_experts'], W, std=0.2)
            for e in range(c['num_experts']):
                q = f'{p}mlp.experts.{e}.'
                t |= {q + 'gate_proj.weight': normal(E, W), q + 'up_proj.weight': normal(E, W),
                      q + 'down_proj.weight': normal(W, E)}
        else:
            t |= {p + 'mlp.gate_proj.weight': normal(F, W), p + 'mlp.up_proj.weight': normal(F, W),
                  p + 'mlp.down_proj.weight': normal(W, F)}
        if c['model_type'] == 'qwen2':
            t |= {p + 'self_attn.q_proj.bias': normal(H * D, std=0.5), p + 'self_attn.k_proj.bias': normal(KV * D, std=0.5),
                  p + 'self_attn.v_proj.bias': normal(KV * D, std=0.05)}
        if c['model_type'] in ('qwen3', 'qwen3_moe'):
            t |= {p + 'self_attn.q_norm.weight': norm(D), p + 'self_attn.k_norm.weight': norm(D)}
    return t


def main():
    if len(sys.argv) < 3: sys.exit(__doc__)
    source, out, names = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:] or list(FAMILIES)
    for i, (name, config) in enumerate(FAMILIES.items()):
        if name not in names: continue
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        (d / 'config.json').write_text(json.dumps(config, indent=2))
        for f in ('tokenizer.json', 'tokenizer_config.json', 'generation_config.json'): shutil.copy(source / f, d / f)
        write_safetensors(d / 'model.safetensors', weights(config, np.random.default_rng(i)))
        print(d)


if __name__ == '__main__':
    main()
