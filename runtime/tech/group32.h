#include "group32_kernel.h"

static void g32_packed_product(size_t offset, unsigned bits, unsigned rows, unsigned cols,
                               const int8_t *input, const float *scale, float *y, unsigned tokens)
{
    check(tokens && tokens <= 8 && cols && !(cols % 32), "invalid packed group32 batch");
    struct g32_job job = {weight_start + offset, input, scale, y, rows, cols, tokens, bits};
    span_run(g32_rows, &job, rows, 128);
}

static void g32_product(size_t offset, unsigned bits, unsigned rows, unsigned cols, const float *x, float *y, unsigned tokens)
{
    static struct scratch workspace;
    const unsigned groups = cols / 32;
    check(cols && !(cols % 32) && cols <= 131072 && (bits == 2 || bits == 3 || bits == 4 || bits == 8), "invalid group32 product");
    const unsigned batch = tokens < 8 ? tokens : 8;
    const size_t bytes = batch * (cols + groups * sizeof(float));
    float *scale = scratch_workspace(&workspace, bytes, 8 * (size_t)131072 * 9 / 8);
    int8_t *input = (int8_t *)(scale + batch * groups);
    for (unsigned first = 0; first < tokens; first += batch) {
        unsigned n = tokens - first < batch ? tokens - first : batch;
        g32_pack(x + (size_t)first * cols, n * groups, input, scale);
        g32_packed_product(offset, bits, rows, cols, input, scale, y + (size_t)first * rows, n);
    }
}
