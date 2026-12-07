#pragma once

// Each bit names the packed format tag passed to the NEON projection. T1 experts use tag 2 after expansion.
#define NEON_TABLE_FLAG 16
#define NEON_AFFINE_TAGS ((1u << 2) | (1u << 3) | (1u << 4) | (1u << 5) | (1u << 6) | (1u << 8))
#define NEON_TABLE_TAGS ((1u << (NEON_TABLE_FLAG | 3)) | (1u << (NEON_TABLE_FLAG | 4)))
#define NEON_ALL_QUANT_TAGS (NEON_AFFINE_TAGS | NEON_TABLE_TAGS)

#if defined(MODEL_NEON_QUANT_TAGS) && MODEL_NEON_QUANT_TAGS && !(MODEL_NEON_QUANT_TAGS & ~NEON_ALL_QUANT_TAGS)
#define NEON_QUANT_TAGS MODEL_NEON_QUANT_TAGS
#else
#define NEON_QUANT_TAGS NEON_ALL_QUANT_TAGS
#endif
