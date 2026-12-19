// Confirm that a wrap replaces only the oldest token, for both storage widths and both KV heads.
#include <arm_neon.h>
#include <assert.h>
#include <stdbool.h>
#include <string.h>

enum { DF_WINDOW = 3, DF_L = 2, DF_D = 32, DF_KV = 2 * DF_D };
static struct {
    bool half, wrapped;
    unsigned committed, captured;
    struct { char *base; size_t used; } cache, features, scales;
} df;
#include "../runtime/tech/dflash_cache.h"

static float sample(unsigned pos, unsigned layer, unsigned plane, unsigned i)
{
    return (float)(1000 * pos + 200 * layer + 100 * plane + i) / 7;
}

int main(void)
{
    float ring[DF_WINDOW * DF_L * 2 * DF_KV], row[DF_KV], tmp[DF_D];
    df.cache.base = (char *)ring;
    df.features.used = df.scales.used = df.cache.used = 1;
    df.captured = df.committed = 3;
    assert(df_rewind(2) == 2 && df.committed == 2 && df.captured == 2);
    df.committed = 1;
    assert(df_rewind(2) == 2 && df.committed == 1);  // unprojected final row
    assert(!df_rewind(3) && !df.captured && !df.committed);
    df.captured = df.committed = 2;
    df.wrapped = true;
    assert(!df_rewind(1) && !df.wrapped && !df.committed);
    df.captured = df.committed = 2;
    df.cache.used = 0;
    assert(!df_rewind(1) && !df.captured && !df.committed);
    for (unsigned half = 0; half <= 1; ++half) {
        df.half = half;
        for (unsigned t = 0; t <= DF_WINDOW; ++t)
            for (unsigned l = 0; l < DF_L; ++l)
                for (unsigned p = 0; p < 2; ++p) {
                    for (unsigned i = 0; i < DF_KV; ++i) row[i] = sample(t, l, p, i);
                    df_store(df_plane(t, l, p), row);
                }
        for (unsigned t = 1; t <= DF_WINDOW; ++t)
            for (unsigned l = 0; l < DF_L; ++l)
                for (unsigned p = 0; p < 2; ++p)
                    for (unsigned k = 0; k < DF_KV; k += DF_D) {
                        const float *head = df_head(t, l, p, k, tmp);
                        for (unsigned i = 0; i < DF_D; ++i) {
                            const float x = sample(t, l, p, i + k);
                            assert(head[i] == (half ? (float)(__fp16)x : x));
                        }
                    }
    }
}
