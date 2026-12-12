#pragma once

// Stable MODEL_HYBRID_OPS bits. All operations retain their CPU implementation.
enum {
    HYBRID_RESIDUAL = 1, HYBRID_MESSAGE = 2, HYBRID_BF16 = 4, HYBRID_CONV = 8, HYBRID_EXPERT = 16, HYBRID_ATTENTION = 32,
    HYBRID_MESSAGE_FULL = 64, HYBRID_ATTENTION_FULL = 128
};
