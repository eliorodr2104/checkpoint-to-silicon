#include "../src/lower/lower.h"
#include "../runtime/metal_plan.h"
#include "../src/emit/metal_selection.h"
#include <assert.h>
#include <stdlib.h>
#include <string.h>

static void check_plan(const struct composition *c, unsigned mask)
{
    char *text[2] = {0};
    for (unsigned i = 0; i < 2; ++i) {
        size_t bytes;
        FILE *f = open_memstream(&text[i], &bytes);
        emit_gpu_rule(f, c, NULL, 0);
        fclose(f);
    }
    assert(!strcmp(text[0], text[1]));
    char expected[80];
    snprintf(expected, sizeof expected, "#define MODEL_METAL_OP_MASK %u\n", mask);
    assert(strstr(text[0], expected));
    assert(metal_selection(text[0], true).hybrid == (mask != 0));
    assert(!metal_selection(text[0], false).hybrid);
    assert(strstr(text[0], "#define MODEL_METAL_CPU_FALLBACK 1\n"));
    assert(strstr(text[0], "#define MODEL_METAL_HAS_FULL_DRIVER 0\n"));
    free(text[0]);
    free(text[1]);
}

int main(void)
{
    struct op ops[] = {{.tech=TECH_DELTANET}, {.tech=TECH_MOE}, {.tech=TECH_ATTENTION}};
    struct block block = {.ops=ops, .count=1};
    struct application visit = {0};
    struct composition c = {.run=&visit, .run_count=1, .blocks=&block, .block_count=1, .residual.kind=RESIDUAL_HYPER};
    check_plan(&c, 0);
    block.count = 2;
    check_plan(&c, HYBRID_EXPERT);
    ops[1].p.moe.shared_hidden = 32;
    check_plan(&c, HYBRID_EXPERT | HYBRID_SHARED);
    ops[0].tech = TECH_HYPER_READ;
    check_plan(&c, HYBRID_EXPERT | HYBRID_SHARED | HYBRID_HYPER);
    ops[0].tech = TECH_DELTANET;
    ops[1].p.moe.shared_hidden = 0;
    block.count = 3;
    check_plan(&c, HYBRID_EXPERT | HYBRID_BF16 | HYBRID_ATTENTION | HYBRID_ATTENTION_FULL);
    char *text = NULL;
    size_t bytes;
    FILE *f = open_memstream(&text, &bytes);
    fputs("#define MODEL_GPU 1\n#define MODEL_GPU_HYBRID 1\n#undef MODEL_GPU\n#undef MODEL_GPU_HYBRID\n"
          "#define MODEL_QSA 1\n", f);
    emit_indexed_gpu_rule(f, &c);
    fclose(f);
    assert(strstr(text, "#define MODEL_METAL_OP_MASK 20\n"));
    assert(strstr(text, "#define MODEL_GPU_HYBRID_ATTENTION 0\n"));
    assert(!metal_selection(text, false).hybrid && !metal_selection(text, true).dense);
    assert(metal_selection(text, true).hybrid);
    assert(!metal_selection("#define MODEL_GPU_HYBRID 1\n#undef MODEL_GPU_HYBRID\n", true).hybrid);
    assert(!metal_selection("#define MODEL_GPU 10\n", true).dense);
    assert(!metal_selection("#define MODEL_GPU 1\n#define MODEL_QSA 1\n", true).dense);
    free(text);
}
