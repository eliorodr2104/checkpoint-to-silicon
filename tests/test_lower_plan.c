#include <assert.h>
#include <stdio.h>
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
    puts("test_lower_plan: single-use, redefinition, fan-out and alias checks passed");
}
