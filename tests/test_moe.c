// MoE reference on the tiny random qwen3_moe checkpoint (tools/make_tiny.py): the NLL of a short sequence equals
// mlx-lm's qwen3_moe in FP32 within rounding. Without the top-k renormalization it moves by 2e-3.
// Usage: test_moe TINY_QWEN3MOE_DIR
#include <assert.h>
#include <math.h>
#include <stdio.h>

#include "../src/reference/reference.h"

int main(int argc, char **argv)
{
    if (argc != 2) { fputs("usage: test_moe TINY_QWEN3MOE_DIR\n", stderr); return 2; }
    static const uint32_t ids[] = {9707, 1879, 0,   356, 22516, 11,  68662, 11422, 624,    220, 220, 16,  17, 18,
                                   220,  19,   20,  21,  22,    220, 856,   271,   151644, 872, 198, 2132, 594, 5394};
    struct model m;
    model_open(&m, argv[1]);
    assert(m.experts == 8 && m.experts_per_token == 2 && m.norm_topk_prob);
    struct reference r;
    reference_open(&r, &m);
    struct score s = reference_score(&r, ids, sizeof(ids) / sizeof(*ids));
    assert(s.tokens == 27 && s.hits == 0);
    assert(fabs(s.nll / s.tokens - 12.222137588786) < 1e-6);  // mlx-lm FP32
    reference_close(&r);
    model_close(&m);
    printf("test_moe: ok (%.9f)\n", s.nll / s.tokens);
    return 0;
}
