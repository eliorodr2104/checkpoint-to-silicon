#include <assert.h>
#include <math.h>
#include <stdlib.h>
#include "../src/compile.h"
#include "../src/common/json.h"

int main(void)
{
    enum { N = 1 + LAYER_MATRICES };
    struct matrix_entry matrices[N] = {0};
    struct composition c = {.matrix_count = N, .matrices = matrices};
    struct model m = {.layers = 1, .composition = &c};
    unsigned widths[N];
    uint64_t elements[N];
    char labels[N][16];
    double kl[N * QUANT_WIDTHS] = {0}, absent[N], structure[] = {NAN, NAN};
    for (int i = 0; i < N; ++i) {
        snprintf(matrices[i].label, 16, "m%d", i);
        snprintf(labels[i], 16, "m%d", i);
        elements[i] = 4096;
        widths[i] = 3;
        absent[i] = NAN;
    }
    struct sensitivity s = {.count = N, .elements = elements, .labels = labels, .kl = kl, .heldout = absent,
                            .shared = absent, .low_rank = absent, .delta = absent, .structure = structure};
    unsetenv("MODELC_TABLE");
    for (int partial = 0; partial <= 1; ++partial) {
        if (partial) structure[1] = 1;
        char *text = NULL;
        size_t length;
        FILE *out = open_memstream(&text, &length);
        assert(out);
        fputc('{', out);
        widths_json(out, &m, widths, &s);
        fputc('}', out);
        fclose(out);
        const char *error = NULL;
        struct json *report = json_parse(text, &error);
        assert(report && json_get(report, "heldout_error_ratio"));
        assert(!!json_get(report, "structure") == partial);
        assert(!!json_get(report, "replacements") == partial);
        json_free(report);
        free(text);
    }
}
