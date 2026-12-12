#include "../src/lower/lower.h"
#include "../runtime/metal_plan.h"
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
    block.count = 3;
    check_plan(&c, HYBRID_EXPERT | HYBRID_BF16 | HYBRID_ATTENTION | HYBRID_ATTENTION_FULL);
}
