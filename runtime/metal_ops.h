#pragma once

// Host/shader ABI for the FP32 ops. Reduction kernels use one threadgroup per token (and query for residual reads).
enum { METAL_OP_THREADS = 128, METAL_OP_SIMD_WIDTH = 32, METAL_OP_SIMDGROUPS = METAL_OP_THREADS / METAL_OP_SIMD_WIDTH,
       METAL_RESIDUAL_SOURCES = 8 };
struct metal_norm_args { unsigned width, weighted; float eps; };
struct metal_residual_args { unsigned width, tokens, sources; float eps; };
struct metal_bf16_args { unsigned cols, rows, tokens; };
struct metal_bf16_ordered_args { unsigned cols, rows, tokens, sme; };
struct metal_hyper_args { unsigned width, streams, injections; float eps; };
struct metal_conv_args { unsigned channels, tokens, taps, history, head_width; float divisor; };
struct metal_attention_args {
    unsigned tokens, position, first_key, window, heads, kv_heads, head_width, rank, extent, sinks;
    float scale;
};
struct metal_qk_args { unsigned tokens, keys, heads, kv_heads, head_width; float scale; unsigned mask_stride; };
