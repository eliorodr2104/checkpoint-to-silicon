// Synthetic BF16 golden vectors from a scalar implementation of vLLM's draft formulas.
#include <assert.h>
#include <stdio.h>
#include <string.h>

#include "../src/common/util.h"
#include "../src/frontend/dspark.h"
#include "../src/reference/dspark_block.h"

enum { W = 4, F = 5, D = 4, HEADS = 4, KV = 2, Q = HEADS * D, K = KV * D, B = 3, TAPS = 2, HISTORY = 3 };

struct fixture {
    uint16_t fuse[TAPS], dflare[W], input[W], post[W], q_norm[D], k_norm[D], k_ctx_norm[D];
    uint16_t q[Q * W], k[K * W], v[K * W], o[W * Q], k_ctx[K * W], v_ctx[K * W];
    uint16_t gate[F * W], up[F * W], down[W * F];
};

static void fill(uint16_t *x, size_t count, unsigned seed, float base)
{
    for (size_t i = 0; i < count; ++i) x[i] = bfloat16_bits(base + ((int)((i * 7 + seed * 3) % 23) - 11) / 32.0f);
}

static struct dspark_layer layer(struct fixture *f, unsigned s, unsigned window)
{
    fill(f->fuse, TAPS, s, 0);
    fill(f->dflare, W, s + 1, 1);
    fill(f->input, W, s + 2, 1);
    fill(f->post, W, s + 3, 1);
    fill(f->q_norm, D, s + 4, 1);
    fill(f->k_norm, D, s + 5, 1);
    fill(f->k_ctx_norm, D, s + 6, 1);
    fill(f->q, Q * W, s + 7, 0);
    fill(f->k, K * W, s + 8, 0);
    fill(f->v, K * W, s + 9, 0);
    fill(f->o, W * Q, s + 10, 0);
    fill(f->k_ctx, K * W, s + 11, 0);
    fill(f->v_ctx, K * W, s + 12, 0);
    fill(f->gate, F * W, s + 13, 0);
    fill(f->up, F * W, s + 14, 0);
    fill(f->down, W * F, s + 15, 0);
    return (struct dspark_layer){.context_window = window, .fuse = f->fuse, .dflare_norm = f->dflare,
                                 .input_norm = f->input, .post_norm = f->post, .q_norm = f->q_norm,
                                 .k_norm = f->k_norm, .k_ctx_norm = f->k_ctx_norm, .q = f->q, .k = f->k, .v = f->v,
                                 .o = f->o, .k_ctx = f->k_ctx, .v_ctx = f->v_ctx, .gate = f->gate, .up = f->up, .down = f->down};
}

int main(void)
{
    struct fixture one, two;
    struct dspark_layer layers[] = {layer(&one, 20, 1), layer(&two, 47, 0)};
    uint16_t anchor[W], mask[W], norm[W], features[HISTORY * TAPS * W];
    fill(features, HISTORY * TAPS * W, 3, 0);
    fill(anchor, W, 9, 0);
    fill(mask, W, 10, 0);
    fill(norm, W, 12, 1);
    const struct dspark_checkpoint model = {.width = W, .layers = 2, .heads = HEADS, .kv_heads = KV, .head_dim = D,
                                           .hidden = F, .context = 64, .block = B, .taps = TAPS, .eps = 1e-6f,
                                           .theta = 64, .layer = layers, .mask = mask, .norm = norm};
    uint16_t keys[2][HISTORY][K], values[2][HISTORY][K];
    struct dspark_context_kv context[] = {{keys[0][0], values[0][0], HISTORY}, {keys[1][0], values[1][0], HISTORY}};
    const uint16_t context_keys[2][K] = {
        {0xbe41, 0x3fad, 0xbf73, 0xbf4f, 0x3e5b, 0x3f87, 0xbfb8, 0x3f41},
        {0x3e04, 0xbfab, 0x3fc0, 0x3efb, 0x3f3c, 0x3ef3, 0x3fe1, 0x3f7b},
    };
    const uint16_t context_values[2][K] = {
        {0x3f01, 0x3eed, 0x3e6f, 0xbf30, 0xbeb8, 0x3ed3, 0x3ebe, 0xbf0c},
        {0xbf24, 0xbf34, 0x3ea6, 0x3e86, 0x3eed, 0xbf2b, 0xbeab, 0x3e99},
    };
    for (unsigned l = 0; l < 2; ++l) {
        dspark_build_context_kv(&model, l, features, HISTORY, 0, keys[l][0], values[l][0]);
        assert(!memcmp(context_keys[l], keys[l][HISTORY - 1], sizeof(context_keys[l])));
        assert(!memcmp(context_values[l], values[l][HISTORY - 1], sizeof(context_values[l])));
    }

    uint16_t hidden[B][W], trimmed[B][W], local_key[K], local_value[K];
    const uint16_t expected[B][W] = {
        {0xbff4, 0xbe7b, 0x3f28, 0xbe2b},
        {0xbf12, 0x3f85, 0x3fac, 0x3e94},
        {0xbb8e, 0x3f98, 0x3faf, 0xbea1},
    };
    dspark_block_forward(&model, anchor, HISTORY, context, hidden[0]);
    assert(!memcmp(hidden, expected, sizeof(expected)));
    dspark_build_context_kv(&model, 0, features + (HISTORY - 1) * TAPS * W, 1, HISTORY - 1, local_key, local_value);
    context[0] = (struct dspark_context_kv){local_key, local_value, 1};
    dspark_block_forward(&model, anchor, HISTORY, context, trimmed[0]);
    assert(!memcmp(trimmed, hidden, sizeof(hidden)));
    puts("test_dspark_block: mixed local/full draft and absolute-position context K/V match the BF16 fixture");
    return 0;
}
