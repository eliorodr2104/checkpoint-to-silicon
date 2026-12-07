#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "../src/frontend/recipes.h"
#include "../src/lower/lower.h"

// Materialize just the graph operands from each checked-in frontend recipe. Tensor binding and shapes are irrelevant
// to this matcher beyond the attention input arity.
static struct block recipe_graph(const char *type, unsigned kind, struct op ops[RECIPE_OPS])
{
    const struct recipe *recipe = recipe_for_type(type);
    assert(recipe && recipe->blocks[kind].name);
    const struct recipe_block *b = recipe->blocks + kind;
    unsigned count = 0;
    while (count < RECIPE_OPS && b->ops[count].label) {
        const struct recipe_op *source = b->ops + count;
        struct op *o = ops + count++;
        *o = (struct op){.tech = source->tech};
        memcpy(o->in, source->in, sizeof(o->in)), memcpy(o->out, source->out, sizeof(o->out));
        if (o->tech == TECH_ATTENTION) o->p.attention.inputs = source->flags & OP_THREE ? 3 : 1;
    }
    return (struct block){.name = b->name, .ops = ops, .count = count};
}

static void check_mixer_reuse(void)
{
    struct op dense[RECIPE_OPS], sliding[RECIPE_OPS], full[RECIPE_OPS], moe[RECIPE_OPS];
    const struct block qwen = recipe_graph("qwen2", 0, dense);
    const struct block inkling_sliding = recipe_graph("inkling2_loop", 0, sliding);
    const struct block inkling_full = recipe_graph("inkling2_loop", 1, full);
    const struct block qwen_moe = recipe_graph("qwen2_moe", 0, moe);
    assert(dense[1].tech == TECH_ATTENTION && dense[4].tech == TECH_FFN);
    assert(lower_mixer_reuses_norm(&qwen, 1) == 1 && lower_mixer_reuses_norm(&qwen, 4) == 1);
    assert(sliding[2].tech == TECH_ATTENTION && sliding[2].p.attention.inputs == 1);
    assert(lower_mixer_reuses_norm(&inkling_sliding, 2) == 2);
    assert(full[4].tech == TECH_ATTENTION && full[4].p.attention.inputs == 3);
    assert(lower_mixer_reuses_norm(&inkling_full, 4) == 7);
    assert(sliding[7].tech == TECH_MOE && moe[4].tech == TECH_MOE);
    assert(!lower_mixer_reuses_norm(&inkling_sliding, 7) && !lower_mixer_reuses_norm(&qwen_moe, 4));
    dense[2].in[1] = dense[1].in[0];  // the residual write would still consume the old normalized value
    assert(!lower_mixer_reuses_norm(&qwen, 1));
    full[5].in[0] = full[3].out[0];  // the original V is still live in another consumer
    assert(!lower_mixer_reuses_norm(&inkling_full, 4));
}

int main(void)
{
    check_mixer_reuse();
    struct op ops[] = {
        {.tech=TECH_READ, .in={0}, .out={1}, .p.read.queries=1},
        {.tech=TECH_NORM, .in={1}, .out={2}},
        {.tech=TECH_ATTENTION, .in={2}, .out={3}},
        {.tech=TECH_NORM, .in={3}, .out={1}},
        {.tech=TECH_MOE, .in={1}, .out={4}}
    };
    struct block block = {.ops=ops, .count=5};
    struct op rewritten[5];
    uint8_t calls[5];
    ops[2].in[2] = 1;
    lower_plan_block(&block, rewritten, calls, true);
    assert(rewritten[0].out[0] == 1);
    ops[2].in[2] = 0;
    ops[0].in[0] = 2;
    lower_plan_block(&block, rewritten, calls, true);
    assert(rewritten[0].out[0] == 1);
    ops[0].in[0] = 0;
    ops[0].p.read.queries = 3;
    lower_plan_block(&block, rewritten, calls, false);
    assert(rewritten[0].out[0] == 1);
    // A sliding residual block can write its single-use read straight to the normalization destination.
    ops[0].p.read.queries = 1;
    struct block planned = lower_plan_block(&block, rewritten, calls, false);
    assert(planned.ops[0].out[0] == 2 && planned.ops[1].in[0] == 2 && ops[0].out[0] == 1);
    assert(!memcmp(calls, (const uint8_t[]){1,1,1,1,1}, 5));

    // Full attention has distinct query, key and value residual reads followed by RMSNorm.
    ops[0] = (struct op){.tech=TECH_READ, .in={0}, .out={1,2,3}, .p.read.queries=3};
    for (unsigned i = 0; i < 3; ++i)
        ops[i + 1] = (struct op){.tech=TECH_NORM, .in={i + 1}, .out={i + 5}};
    ops[4] = (struct op){.tech=TECH_ATTENTION, .in={5,6,7}, .out={1}};
    lower_plan_block(&block, rewritten, calls, true);
    for (unsigned i = 0; i < 3; ++i) {
        assert(rewritten[0].out[i] == i + 5 && rewritten[i + 1].in[0] == i + 5);
        assert(ops[0].out[i] == i + 1);
    }
    assert(!memcmp(calls, (const uint8_t[]){1,1,1,1,1}, 5));
    lower_plan_block(&block, rewritten, calls, false);
    assert(!memcmp(rewritten, ops, sizeof(ops)));  // a visit with copy-only residual read
    ops[4].in[2] = 3;
    lower_plan_block(&block, rewritten, calls, true);
    assert(!memcmp(rewritten, ops, sizeof(ops)));  // attention consumes the original V
    ops[4].in[2] = 7;
    ops[1].out[0] = 3;
    lower_plan_block(&block, rewritten, calls, true);
    assert(!memcmp(rewritten, ops, sizeof(ops)));  // the first norm overwrites a later input
    ops[1].out[0] = 6;
    lower_plan_block(&block, rewritten, calls, true);
    assert(!memcmp(rewritten, ops, sizeof(ops)));  // two norms write the same destination

    // The full loop block reads three independent controller sources. Group them only when their outputs stay disjoint.
    for (unsigned i = 0; i < 3; ++i)
        ops[i] = (struct op){.tech=TECH_MESSAGE, .in={i + 1}, .out={i + 4}, .p.message={.rank=64, .eps=1e-6f}};
    planned = lower_plan_block(&block, NULL, calls, false);
    assert(planned.ops == ops && !memcmp(calls, (const uint8_t[]){3,0,0,1,1}, 5));
    ops[1].in[0] = ops[0].out[0];
    lower_plan_block(&block, NULL, calls, false);
    assert(!memcmp(calls, (const uint8_t[]){1,1,1,1,1}, 5));
    puts("test_lower_plan: Qwen2 and Inkling mixer reuse, single-use, redefinition, fan-out and alias checks passed");
}
