// The packed C oracle for the vendor-tiny CLI regression. Run it on the same recipe and verify the lowered bytes.
#include "../src/common/util.h"
#include "../src/compile.h"
#include "../src/lower/lower.h"
#include "../src/quant/quant.h"
#include "../src/reference/bound_text.h"

#include <stdlib.h>
#include <string.h>

static void check_tiny(const struct model *m)
{
    const struct composition *c = m->composition;
    check(c->checkpoint_layout == CHECKPOINT_BOUND_TEXT_V1 && c->width == 128 && c->vocab == 320
              && c->layers == 4 && c->readout == c->vocab && !c->tied,
          "this regression requires the synthetic four-layer vendor fixture");
    size_t bytes = 0;
    for (size_t i = 0; i < m->file_count; ++i) {
        check(m->files[i].size <= 2500000 - bytes, "vendor fixture exceeds 2.5 MB");
        bytes += m->files[i].size;
    }
}

static void plan(const struct model *m)
{
    const struct composition *c = m->composition;
    unsigned *widths = checked_malloc(widths_count(m) * sizeof(*widths));
    for (size_t i = 0; i < widths_count(m); ++i) widths[i] = 4;
    unsigned seen[5] = {0};
    const enum slot slots[] = {SLOT_DELTA_QKV, SLOT_DELTA_Z, SLOT_DELTA_A, SLOT_DELTA_B, SLOT_DELTA_OUT};
    const unsigned counts[] = {4, 3, 2, 3, 4};
    for (unsigned l = 0; l < c->layers; ++l) {
        const struct block *k = c->blocks + c->block_of[l];
        for (unsigned j = 0; j < k->count; ++j) {
            const struct op *o = k->ops + j;
            if (o->tech != TECH_DELTANET) continue;
            for (unsigned s = 0; s < sizeof(slots) / sizeof(*slots); ++s) {
                const struct binding *b = op_binding(c, o, l, slots[s]);
                for (size_t i = 0; i < c->matrix_count; ++i)
                    if (c->matrices[i].binding == b) widths[i] = counts[s], ++seen[s];
            }
        }
    }
    for (unsigned s = 0; s < sizeof(slots) / sizeof(*slots); ++s)
        check(seen[s] == 3, "missing or duplicated packed fixture matrix for %s", slot_label(slots[s]));
    putchar('{'), widths_json(stdout, m, widths, NULL), puts("}");
    free(widths);
}

static void dump_logits(const struct reference *r, const struct quantized_model *q, FILE *in, FILE *out)
{
    const struct model *m = r->model;
    const struct composition *c = m->composition;
    const struct binding *head = op_binding(c, c->epilogue + c->epilogue_count - 1, -1, SLOT_UNEMBED_WEIGHT);
    const unsigned W = c->width, V = c->readout;
    float *weights = checked_malloc((size_t)V * W * sizeof(float));
    if (q) {
        size_t i = 0;
        while (i < q->count && c->matrices[i].binding != head) ++i;
        check(i < q->count && q->packed[i], "fixture has no packed readout");
        struct rotation rotation = rotation_make(W);
        unpack_rows(q->packed[i], 0, V, W, q->bits[i], &rotation, weights);
        rotation_free(&rotation);
    } else reference_widen(head->tensor, 0, (size_t)V * W, weights);
    const struct matrix matrix = {weights, V, W};
    enum { MAX_INPUT = 512 };
    unsigned n, rows = 0;
    uint32_t ids[MAX_INPUT];
    int status;
    while ((status = fscanf(in, "%u", &n)) == 1) {
        check(n >= 2 && n <= MAX_INPUT && n <= m->context, "fixture row exceeds its dense context");
        for (unsigned i = 0; i < n; ++i)
            check(fscanf(in, "%u", ids + i) == 1 && ids[i] < V, "bad fixture token");
        float *hidden = checked_malloc((size_t)n * W * sizeof(float));
        float *logits = checked_malloc((size_t)n * V * sizeof(float));
        if (q) bound_text_reference_forward(r, ids, n, hidden, NULL);
        else bound_text_forward(m, ids, n, hidden, NULL);
        reference_linear(hidden, n, &matrix, logits);
        check(fwrite(logits, sizeof(*logits), (size_t)n * V, out) == (size_t)n * V, "cannot write fixture logits");
        free(logits), free(hidden);
        ++rows;
    }
    check(status == EOF && rows, "invalid fixture rows");
    free(weights);
}

int main(int argc, char **argv)
{
    check((argc == 3 && !strcmp(argv[1], "plan")) || (argc == 8 && !strcmp(argv[1], "peer")),
          "usage: test_qwen4_native plan MODEL | peer MODEL BITS CORPORA CACHE_OR_- IDS OUTPUT_DIR");
    struct model m;
    model_open(&m, argv[2]);
    check_tiny(&m);
    if (argc == 3) {
        plan(&m);
    } else {
        memory_budget = (size_t)1 << 30;
        struct reference r;
        open_reference(&r, &m, false);
        FILE *ids = fopen(argv[6], "rb");
        char *teacher = path_join(argv[7], "teacher.f32"), *effective = path_join(argv[7], "packed.f32");
        FILE *out = fopen(teacher, "wb");
        check(ids && out, "cannot open fixture reference streams");
        dump_logits(&r, NULL, ids, out);
        check(!fclose(out) && !fseek(ids, 0, SEEK_SET), "cannot close or rewind fixture reference streams");
        if (strcmp(argv[5], "-")) calibrate_cache = argv[5], calibrate_cache_only = true;
        unsigned *widths = read_widths(&m, argv[3]);
        struct moe_setup moe;
        moe_setup_open(&moe, &m, argv[4], -1);
        check(!moe.refit && moe.calibration.count == 5 && moe.calibration.length <= m.context,
              "run fixture with MODELC_MOE_ROWS=1 and MODELC_MOE_REFIT=0");
        struct quantized_model q;
        quantize_model(&r, moe.calibration, widths, &q, NULL, moe_options(&moe, &m, widths));
        out = fopen(effective, "wb");
        check(out, "cannot open packed fixture reference stream");
        dump_logits(&q.values, &q, ids, out);
        check(!fclose(out) && !fclose(ids), "cannot close packed fixture reference streams");
        char *schedule = path_join(argv[7], "schedule.h"), *weights = path_join(argv[7], "weights.bin");
        lower(&q, schedule, weights, NULL);
        quantized_model_free(&q);
        reference_close(&r);
        free((void *)moe.calibration.ids), moe_setup_close(&moe);
        free(schedule), free(weights), free(widths), free(teacher), free(effective);
    }
    model_close(&m);
    return 0;
}
