// The Metal capability rule's size limits, on both sides of each. No Makefile target (it includes lower.c):
//   make build/modelc && xcrun clang -std=c17 -O2 -Isrc -DRUNTIME_DIR='"runtime"' tests/test_gpu_rule.c \
//     $(fd -e o . build/obj -E lower.o) \
//     -framework CoreFoundation -framework Accelerate -framework IOKit -lIOReport -o build/test_gpu_rule && build/test_gpu_rule
#include "../src/lower/lower.c"

#include <assert.h>

int main(void)
{
    struct op ops[] = {
        {.tech = TECH_NORM}, {.tech = TECH_ATTENTION}, {.tech = TECH_WRITE}, {.tech = TECH_NORM}, {.tech = TECH_FFN}, {.tech = TECH_WRITE}
    };
    static struct binding none[32];
    struct binding *layers[] = {none};
    struct block block = {.ops = ops, .count = 6, .name = "dense"};
    struct composition c = {.layers = 1, .width = 1536, .prologue_count = 1, .epilogue_count = 2, .blocks = &block,
                            .block_count = 1, .bindings = layers, .residual.kind = RESIDUAL_SUM};
    ops[1].p.attention = (struct attention_p){.heads = 12, .kv_heads = 2, .head_dim = 128, .inputs = 1};
    ops[4].p.ffn.hidden = 16320;
    payload_bytes = UINT32_MAX;
    assert(!metal_lacks(&c, NULL, 0));
    payload_bytes = (size_t)UINT32_MAX + 1;
    assert(!strcmp(metal_lacks(&c, NULL, 0), "weights over 4 GiB"));
    payload_bytes = 0;
    ops[4].p.ffn.hidden = 16384;
    assert(strstr(metal_lacks(&c, NULL, 0), "16384 values"));
    ops[4].p.ffn.hidden = 8960, c.width = 16384, ops[1].p.attention.heads = 128;
    assert(strstr(metal_lacks(&c, NULL, 0), "16384 values"));
    puts("GPU rule: weights over 4 GiB and vectors over 16,320 values use the CPU");
}
