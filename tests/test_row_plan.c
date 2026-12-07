// Check the compile-time colouring without a checkpoint or runtime.
#include <assert.h>
#include <stdio.h>

#include "../src/lower/row_plan.h"

#define B(n) (1u << (n))

static void check_sliding(void)
{
    struct row_step steps[] = {
        {.writes = B(1)},                     // residual read
        {.reads = B(1), .writes = B(2)},      // norm
        {.reads = B(2), .writes = B(3)},      // attention
        {.reads = B(3), .writes = B(3)},      // convolution requires its output apart
        {.reads = B(3), .writes = B(4)},      // attention residual
        {.reads = B(4), .writes = B(1)},      // FFN residual read
        {.reads = B(1), .writes = B(2)},      // norm
        {.reads = B(2), .writes = B(3)},      // expert output
        {.reads = B(3), .writes = B(3)},      // convolution
        {.reads = B(3) | B(4)},               // final write into the separate carry
    };
    assert(plan_row_slots(steps, sizeof(steps) / sizeof(*steps)) == 3);
    assert(steps[0].slot[1] == steps[2].slot[3]);    // the first residual read is already dead
    assert(steps[2].slot[3] != steps[3].slot[3]);    // input remains live throughout convolution
    for (unsigned i = 5; i < 9; ++i)
        for (unsigned b = 1; b < BUFFERS; ++b)    // the partial sum is live until the last write
            assert(steps[i].slot[b] != steps[4].slot[4]);
}

static void check_triplet(void)
{
    enum { inputs = B(1) | B(2) | B(3), outputs = B(5) | B(6) | B(7) };
    struct row_step steps[] = {
        {.writes = inputs},
        {.reads = inputs, .writes = outputs},  // one call processes all three message gates
        {.reads = B(5), .writes = B(5), .inplace = B(5)},
        {.reads = B(6), .writes = B(6), .inplace = B(6)},
        {.reads = B(7), .writes = B(7), .inplace = B(7)},
        {.reads = outputs, .writes = B(1)},
        {.reads = B(1)},
    };
    assert(plan_row_slots(steps, sizeof(steps) / sizeof(*steps)) == 6);
    for (unsigned b = 5; b < 8; ++b) {
        for (unsigned input = 1; input < 4; ++input) assert(steps[0].slot[input] != steps[1].slot[b]);
        assert(steps[1].slot[b] == steps[b - 3].slot[b]);
    }
}

static void check_mixer(void)
{
    struct row_step steps[] = {
        {.writes = B(1)},  // norm of the carry
        {.reads = B(1), .writes = B(2), .reuse_input = 1},
        {.reads = B(2)},   // residual sum into the carry
    };
    assert(plan_row_slots(steps, 3) == 1 && steps[0].slot[1] == steps[1].slot[2]);
    steps[2].reads |= B(1);
    assert(plan_row_slots(steps, 3) == 2 && steps[0].slot[1] != steps[1].slot[2]);
}

int main(void)
{
    check_sliding();
    check_triplet();
    check_mixer();
    struct row_step undefined[] = {{.reads = B(1), .writes = B(2)}, {.reads = B(2)}};
    assert(!plan_row_slots(undefined, sizeof(undefined) / sizeof(*undefined)));
    puts("row plan: disjoint lifetimes reuse slots, grouped inputs and convolution stay separate");
}
