#define ACCELERATE_NEW_LAPACK
#include "mtp_accept.h"

#include <Accelerate/Accelerate.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../common/util.h"
#include "../ir/model.h"
#include "../reference/bound_mtp.h"
#include "../reference/bound_text.h"
#include "../reference/reference.h"

enum { VOCAB_CHUNK = 4096 };

// Greedy token of each row of x (rows x width) against the head (FP32, vocab x width); the first on ties.
static void greedy(const struct matrix *head, const float *x, size_t rows, uint32_t *out)
{
    float *scores = checked_malloc(rows * VOCAB_CHUNK * sizeof(float)), *peak = checked_malloc(rows * sizeof(float));
    for (size_t i = 0; i < rows; ++i) peak[i] = -INFINITY, out[i] = 0;
    for (size_t v = 0; v < head->rows; v += VOCAB_CHUNK) {
        const size_t n = head->rows - v < VOCAB_CHUNK ? head->rows - v : VOCAB_CHUNK;
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)rows, (int)n, (int)head->columns, 1, x, (int)head->columns,
                    head->data + v * head->columns, (int)head->columns, 0, scores, (int)n);
        for (size_t i = 0; i < rows; ++i)
            for (size_t j = 0; j < n; ++j)
                if (scores[i * n + j] > peak[i]) peak[i] = scores[i * n + j], out[i] = (uint32_t)(v + j);
    }
    free(scores), free(peak);
}

void mtp_accept(const char *directory, const unsigned *variants, unsigned variant_count)
{
    struct model m;
    model_open(&m, directory);
    struct reference r;
    reference_open(&r, &m);
    struct bound_mtp *mtp[8];
    check(variant_count && variant_count <= 8, "mtp-accept: 1 to 8 variants");
    for (unsigned v = 0; v < variant_count; ++v) mtp[v] = bound_mtp_open(&r, variants[v]);
    const size_t W = m.width, N = W * m.composition->residual.streams;
    char label[64];
    unsigned prompt, count;
    while (scanf("%63s %u %u", label, &prompt, &count) == 3) {
        check(count >= 3 && prompt >= 1 && prompt < count, "mtp-accept: bad row %s", label);
        uint32_t *ids = checked_malloc(count * sizeof(*ids)), *out = checked_malloc((2 * count) * sizeof(*out));
        for (unsigned i = 0; i < count; ++i) check(scanf("%u", ids + i) == 1, "mtp-accept: expected %u ids", count);
        float *carry = checked_malloc((size_t)count * N * sizeof(float)), *x = checked_malloc((2 * (size_t)count) * W * sizeof(float));
        bound_text_reference_carry(&r, ids, count, carry, x, NULL);
        for (unsigned v = 0; v < variant_count; ++v) {
            bound_mtp_forward(mtp[v], ids + 1, count - 1, carry, NULL, x + (size_t)count * W);
            greedy(&r.head, x, 2 * (size_t)count - 1, out);
            printf("{\"label\":\"%s", label);
            if (variant_count > 1) printf(":%u", variants[v]);
            printf("\",\"prompt\":%u,\"ids\":[", prompt);
            for (unsigned i = 0; i < count; ++i) printf(i ? ",%u" : "%u", ids[i]);
            printf("],\"target\":[");
            for (unsigned i = 0; i < count; ++i) printf(i ? ",%u" : "%u", out[i]);
            printf("],\"draft\":[");
            for (unsigned i = 0; i + 1 < count; ++i) printf(i ? ",%u" : "%u", out[count + i]);
            printf("]}\n");
            fflush(stdout);
        }
        free(ids), free(out), free(carry), free(x);
    }
    for (unsigned v = 0; v < variant_count; ++v) bound_mtp_close(mtp[v]);
    reference_close(&r);
    model_close(&m);
}
