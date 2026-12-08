#include "sequential.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "../common/util.h"
#include "quant.h"

const enum role layer_roles[LAYER_MATRICES] = {ROLE_Q, ROLE_K, ROLE_V, ROLE_O, ROLE_GATE, ROLE_UP, ROLE_DOWN};

size_t matrix_count(const struct model *m) { return m->composition->matrix_count; }

void matrix_label(const struct model *m, size_t i, char label[16])
{
    snprintf(label, 16, "%s", m->composition->matrices[i].label);
}

// Row blocks of quantize_rows (ordered_for): per worker a block to quantize and, when the values are dropped, their place.
struct rows_job {
    const float *data;
    const struct tensor *source;
    size_t rows, columns, block;
    const struct prepared *p;
    unsigned bits;
    float *values, **work, **scratch;
    uint8_t *packed;
};

static void quantize_block(void *context, unsigned worker, size_t item)
{
    const struct rows_job *j = context;
    const size_t W = j->columns, r0 = item * j->block, n = j->rows - r0 < j->block ? j->rows - r0 : j->block;
    float *work = j->work[worker];
    if (j->data) memcpy(work, j->data + r0 * W, n * W * sizeof(float));
    else reference_widen(j->source, r0 * W, n * W, work);
    quantize_prepared(work, n, j->p, j->bits, j->values ? j->values + r0 * W : j->scratch[worker],
                      j->packed ? j->packed + pack_bytes(r0, W, j->bits) - pack_prefix(j->bits) : NULL);  // table: one block
}

void quantize_rows(const float *data, const struct tensor *source, size_t rows, size_t columns, const struct prepared *p,
                   unsigned bits, float *values, uint8_t *packed, unsigned workers)
{
    // The table format fits one table to the whole matrix, so it uses one block (a vocabulary matrix whole in
    // memory); per-block tables would bound it.
    const size_t B = rows < QUANT_ROWS || bits & QUANT_TABLE ? rows : QUANT_ROWS, blocks = (rows + B - 1) / B;
    if (!workers)
        workers = memory_workers(0, B * columns * sizeof(float) * (values ? 1 : 2) + quantize_prepared_bytes(B, columns), (unsigned)blocks);
    struct rows_job job = {data, source, rows, columns, B, p, bits, values, checked_malloc(workers * sizeof(float *)),
                           checked_malloc(workers * sizeof(float *)), packed};
    for (unsigned i = 0; i < workers; ++i)
        job.work[i] = checked_malloc(B * columns * sizeof(float)), job.scratch[i] = values ? NULL : checked_malloc(B * columns * sizeof(float));
    ordered_for(blocks, workers, &job, quantize_block, NULL);
    for (unsigned i = 0; i < workers; ++i) free(job.work[i]), free(job.scratch[i]);
    free(job.work), free(job.scratch);
}

void quantized_release(const struct quantized_model *q, size_t i)
{
    if (q->packed_source) {
        if (!q->packed_bytes[i]) return;
        const struct mapped file = q->packed_source[i];
        drop_range(file, (size_t)(q->packed[i] - file.data), q->packed_bytes[i]);
        return;
    }
    if (!q->codes || !q->packed_bytes[i]) return;
    const size_t page = (size_t)getpagesize(), bytes = (q->packed_bytes[i] + page - 1) / page * page;
    uint8_t *at = q->codes + q->codes_offset[i];  // the file keeps the written pages: this only maps them anew
    check(mmap(at, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, q->codes_fd, (off_t)q->codes_offset[i]) == at,
          "quantize: cannot map the codes file again");
}

void word_cache_free(struct word_cache *c)
{
    if (c->values) quant_prepared_free(&c->h);
    free(c->packed), free(c->values);
    memset(c, 0, sizeof(*c));
}

void quantized_model_free(struct quantized_model *q)
{
    if (q->codes) munmap(q->codes, q->codes_bytes), close(q->codes_fd), free(q->codes_offset);
    else if (!q->packed_source) for (size_t i = 0; i < q->count; ++i) free(q->packed[i]);
    free(q->packed), free(q->packed_bytes), free(q->bits), free(q->expert_uses), free(q->expert_bits);
    for (unsigned l = 0; q->routers && l < q->values.model->layers; ++l) free(q->routers[l]);
    free(q->routers);
    reference_close(&q->values);
    memset(q, 0, sizeof(*q));
}
