// Packed affine expert products on the CPU's quantized activation representation.
#pragma once

struct metal_expert_args {
    unsigned rows, cols, tokens, bits, residual, centered;
};
struct metal_expert_stats { float scale, sum, rest; };

#ifndef __METAL_VERSION__
#include <stdbool.h>
#include <stdint.h>

struct gpu_expert_input {
    const int8_t *q, *r;
    const float *scale, *sum, *rest;
    const unsigned *select;  // null: consecutive source rows
    unsigned rows, tokens, cols, stride, stat_stride;
    bool residual, centered;
};
struct gpu_expert_matrix {
    const unsigned char *packed;
    float *out;
    unsigned rows, bits;
};
// The largest activation slice that fits the allocated buffers. Zero selects the CPU path.
unsigned gpu_hybrid_expert_capacity(void);
// Up to two independent groups share a command, with count matrices per group.
bool gpu_hybrid_expert_groups(const struct gpu_expert_input *inputs, const struct gpu_expert_matrix *matrices,
                              unsigned count, unsigned groups);
bool gpu_hybrid_expert_batching(void);
// One or two matrices, one activation block. All outputs are written only after the GPU command succeeds.
bool gpu_hybrid_expert_project(const struct gpu_expert_input *input, const struct gpu_expert_matrix *matrix, unsigned count);
#endif
