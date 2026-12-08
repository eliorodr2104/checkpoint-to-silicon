#include <assert.h>
#include <stdlib.h>
#include <string.h>

#include "../src/lower/expert_schedule.h"

static unsigned general_phases(const struct op *o)
{
    return o->tech == TECH_ATTENTION ? 3 : o->tech == TECH_DELTANET ? 2 : o->tech == TECH_MOE;
}

static unsigned standard_phases(const struct op *o)
{
    return o->tech == TECH_ATTENTION || o->tech == TECH_FFN ? 2 : o->tech == TECH_MOE;
}

static char *capture(const struct composition *c, unsigned (*phases)(const struct op *))
{
    char *text = NULL;
    size_t size = 0;
    FILE *f = open_memstream(&text, &size);
    assert(f);
    emit_expert_schedule(f, c, phases);
    assert(!fclose(f));
    return text;
}

static int emit_runtime_fixture(void)
{
    // Match TEST_EXPERT_IO's two expert groups. The norm is an application with no matrix phase.
    struct op moe = {.tech = TECH_MOE, .p.moe = {.experts = 2, .hidden = 128, .top_k = 1}};
    struct op norm = {.tech = TECH_NORM};
    struct block blocks[] = {{.ops = &moe, .count = 1}, {.ops = &norm, .count = 1}};
    struct application run[] = {{.block = 0, .layer = 0}, {.block = 1, .layer = 1}, {.block = 0, .layer = 1},
                                {.block = 0, .layer = 0, .pass = 1}};
    struct composition c = {.blocks = blocks, .block_count = 2, .layers = 2, .run = run, .run_count = 4};
    emit_expert_schedule(stdout, &c, general_phases);
    return fflush(stdout) != 0;
}

int main(int argc, char **argv)
{
    if (argc == 2 && !strcmp(argv[1], "--emit-runtime")) return emit_runtime_fixture();
    const struct op moe = {.tech = TECH_MOE, .p.moe = {.experts = 4, .hidden = 128}};
    struct op first[] = {{.tech = TECH_ATTENTION}, {.tech = TECH_NORM}, moe};
    struct op skipped = {.tech = TECH_DELTANET};
    struct op other[] = {moe, {.tech = TECH_ATTENTION}};
    struct block blocks[] = {{.ops = first, .count = 3}, {.ops = &skipped, .count = 1}, {.ops = other, .count = 2}};
    struct application run[] = {{.block = 0, .layer = 0}, {.block = 1, .layer = 1}, {.block = 2, .layer = 2},
                                {.block = 2, .layer = 0, .pass = 1}, {.block = 2, .layer = 1, .pass = 1}};
    struct composition c = {.blocks = blocks, .block_count = 3, .layers = 3, .run = run, .run_count = 5};
    char *text = capture(&c, general_phases);
    assert(strstr(text, "MODEL_EXPERT_COLLECTIONS == 1 && MODEL_EXPERTS == 4 && MODEL_EXPERT_ENTRIES == 12 && MODEL_PLAN == 19"));
    assert(strstr(text, "#define MODEL_EXPERT_VISITS 4\n#define MODEL_EXPERT_RUNS 5\n"));
    assert(strstr(text, "{3, 0, 0, 1, 2, 0},\n"   // same physical layer at a later application
                        "    {6, 2, 2, 2, 1, 8},\n"   // two intervening DeltaNet phases, no route at run 1
                        "    {10, 3, 0, 3, 0, 0},\n"  // next use of layer 0 wraps to token + 1
                        "    {14, 4, 1, 0, 3, 4},\n"));
    assert(strstr(text, "[3] = 1,\n    [6] = 2,\n    [10] = 3,\n    [14] = 4,\n"));
    if (argc == 2 && !strcmp(argv[1], "--emit")) fputs(text, stdout);
    free(text);

    skipped.tech = TECH_FFN;
    text = capture(&c, standard_phases);
    assert(strstr(text, "MODEL_PLAN == 15"));
    assert(strstr(text, "[2] = 1,\n    [5] = 2,\n    [8] = 3,\n    [11] = 4,\n"));
    free(text);

    // The fallback omits the capability instead of binding a second MoE or heterogeneous group to the wrong payload.
    other[0].p.moe.experts = 8;
    text = capture(&c, general_phases);
    assert(!*text);
    free(text);
    other[0] = moe;
    other[0].p.moe.hidden = 192;
    text = capture(&c, general_phases);
    assert(!*text);
    free(text);
    other[0] = moe;
    other[1] = other[0];
    text = capture(&c, general_phases);
    assert(!*text);
    free(text);
    c.run_count = 0;
    text = capture(&c, general_phases);
    assert(!*text);
    free(text);
    return 0;
}
