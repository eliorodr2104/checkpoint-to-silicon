#pragma once

// Stable MODEL_HYBRID_OPS bits. All operations retain their CPU implementation.
enum {
    HYBRID_RESIDUAL = 1, HYBRID_MESSAGE = 2, HYBRID_BF16 = 4, HYBRID_CONV = 8, HYBRID_EXPERT = 16, HYBRID_ATTENTION = 32,
    HYBRID_MESSAGE_FULL = 64, HYBRID_ATTENTION_FULL = 128,
    // Above the legacy 8-bit mask, selected only by explicit per-operation switches.
    HYBRID_SHARED = 256, HYBRID_HYPER = 512
};
