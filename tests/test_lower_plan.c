#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "../src/lower/lower.h"

int main(void)
{
    struct op ops[] = {
        {.tech=TECH_READ, .in={0}, .out={1}, .p.read.queries=1},
        {.tech=TECH_NORM, .in={1}, .out={2}},
        {.tech=TECH_ATTENTION, .in={2}, .out={3}},
        {.tech=TECH_NORM, .in={3}, .out={1}},
        {.tech=TECH_MOE, .in={1}, .out={4}}
    };
    struct block block = {.ops=ops, .count=5};
    assert(lower_read_into_norm(&block, 0));
    assert(!lower_read_into_norm(&block, 4));
    ops[2].in[2] = 1;
    assert(!lower_read_into_norm(&block, 0));
    ops[2].in[2] = 0;
    ops[0].in[0] = 2;
    assert(!lower_read_into_norm(&block, 0));
    ops[0].in[0] = 0;
    ops[0].p.read.queries = 3;
    assert(!lower_read_into_norm(&block, 0));
    // A sliding residual block can write its single-use read straight to the normalization destination.
    ops[0].p.read.queries = 1;
    struct op rewritten[5];
    uint8_t calls[5];
    struct block planned = lower_plan_block(&block, rewritten, calls);
    assert(planned.ops[0].out[0] == 2 && planned.ops[1].in[0] == 2 && ops[0].out[0] == 1);
    assert(!memcmp(calls, (const uint8_t[]){1,1,1,1,1}, 5));

    // The full loop block reads three independent controller sources. Group them only when their outputs stay disjoint.
    for (unsigned i = 0; i < 3; ++i)
        ops[i] = (struct op){.tech=TECH_MESSAGE, .in={i + 1}, .out={i + 4}, .p.message={.rank=64, .eps=1e-6f}};
    planned = lower_plan_block(&block, NULL, calls);
    assert(planned.ops == ops && !memcmp(calls, (const uint8_t[]){3,0,0,1,1}, 5));
    ops[1].in[0] = ops[0].out[0];
    lower_plan_block(&block, NULL, calls);
    assert(!memcmp(calls, (const uint8_t[]){1,1,1,1,1}, 5));
    puts("test_lower_plan: single-use, redefinition, fan-out and alias checks passed");
}
