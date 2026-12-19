// The packed C peer of check_hybrid_native.py: on a params.json hybrid fixture, the FP32 reference's logits, the same
// reference's logits on the quantized codes, and the lowering of those codes (the native binary's payload).
#include "../src/common/util.h"
#include "../src/compile.h"
#include "../src/eval/eval.h"
#include "../src/lower/lower.h"
#include "../src/quant/quant.h"
#include "../src/reference/bound_text.h"

#include <stdlib.h>
#include <string.h>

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
    const struct matrix matrix = {weights, V, W, false};
    unsigned n, rows = 0;
    int status;
    while ((status = fscanf(in, "%u", &n)) == 1) {
        check(n && n <= m->context, "fixture row exceeds the context");
        uint32_t *ids = checked_malloc(n * sizeof(*ids));
        for (unsigned i = 0; i < n; ++i) check(fscanf(in, "%u", ids + i) == 1 && ids[i] < V, "bad fixture token");
        float *hidden = checked_malloc((size_t)n * W * sizeof(float)), *logits = checked_malloc((size_t)n * V * sizeof(float));
        if (q) bound_text_reference_forward(r, ids, n, hidden, NULL);
        else bound_text_forward(m, ids, n, hidden, NULL);
        reference_linear(hidden, n, &matrix, logits);
        check(fwrite(logits, sizeof(*logits), (size_t)n * V, out) == (size_t)n * V, "cannot write fixture logits");
        free(logits), free(hidden), free(ids);
        ++rows;
    }
    check(status == EOF && rows, "invalid fixture rows");
    free(weights);
}

int main(int argc, char **argv)
{
    check(argc == 6, "usage: test_hybrid_native MODEL BITS CORPORA IDS OUTPUT_DIR");
    struct model m;
    model_open(&m, argv[1]);
    memory_budget = (size_t)1 << 30;
    struct reference r;
    open_reference(&r, &m, false);
    FILE *ids = fopen(argv[4], "rb");
    char *teacher = path_join(argv[5], "teacher.f32"), *effective = path_join(argv[5], "packed.f32");
    FILE *out = fopen(teacher, "wb");
    check(ids && out, "cannot open fixture streams");
    dump_logits(&r, NULL, ids, out);
    check(!fclose(out) && !fseek(ids, 0, SEEK_SET), "cannot close or rewind fixture streams");
    unsigned *widths = read_widths(&m, argv[2]);
    struct moe_setup moe;
    moe_setup_open(&moe, &m, argv[3], -1);
    struct quantized_model q;
    quantize_model(&r, moe.calibration, widths, &q, NULL, moe_options(&moe, &m, widths));
    out = fopen(effective, "wb");
    check(out, "cannot open packed fixture stream");
    dump_logits(&q.values, &q, ids, out);
    check(!fclose(out) && !fclose(ids), "cannot close packed fixture streams");
    char *schedule = path_join(argv[5], "schedule.h"), *weights = path_join(argv[5], "weights.bin");
    lower(&q, schedule, weights, NULL);
    quantized_model_free(&q);
    reference_close(&r);
    free((void *)moe.calibration.ids), moe_setup_close(&moe);
    free(schedule), free(weights), free(widths), free(teacher), free(effective);
    model_close(&m);
    return 0;
}
