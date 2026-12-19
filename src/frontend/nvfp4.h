// A config nested in text_config, tensors by checkpoint name, and stacked experts in 4- and 8-bit float formats
// (NVFP4, MXFP8) widened to FP32 (source: transformers' Inkling2LoopDequantizeExperts).
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "../common/json.h"
#include "../ir/model.h"

// float8_e4m3fn: sign, 4 exponent bits (bias 7), 3 mantissa bits, no infinities, NaN at 0x7f and 0xff.
#include "../common/minifloat.h"
// NVFP4 rows: two E2M1 codes per byte (even column in the low nibble), one float8_e4m3fn scale per 16 columns, and the
// tensor's factor (amax / outer_scale_denominator): value = (E2M1 x scale) x factor, rounded as FP32 does each step.
void nvfp4_widen(const uint8_t *codes, const uint8_t *scales, float factor, size_t rows, size_t columns, float *out);
// MXFP8 rows: float8_e4m3fn values, one E8M0 scale s per 32 columns: value x 2^(s - 127).
void mxfp8_widen(const uint8_t *values, const uint8_t *scales, size_t rows, size_t columns, float *out);

// model.c's hook for a config nested in text_config: the dimensions of config's text_config into m (no role tags: the looped reference
// reads tensors by name).
void text_config(struct model *m, const struct json *config);
// The tensor with this checkpoint name, or NULL. Linear scan.
const struct tensor *model_tensor(const struct model *m, const char *name);
// Expert e of a layer's stacked experts in FP32 from its stacked NVFP4 or MXFP8 tensors: gate_up (2F x W, the F gate rows
// first, then the F up rows; the checkpoint interleaves them) and down (W x F).
void stacked_expert(const struct model *m, unsigned layer, unsigned e, float *gate_up, float *down);
// Same widening, with complete pages from the selected source value/scale slabs unmapped afterwards.
void stacked_expert_reclaim(const struct model *m, unsigned layer, unsigned e, float *gate_up, float *down);
