#pragma once

#include "../ir/composition.h"

// One synchronous call. The carry is outside the plan. A read and a distinct output may not share a slot.
struct row_step {
    unsigned reads, writes, inplace, after;
    unsigned slot[BUFFERS];
};

static unsigned plan_row_slots(struct row_step *steps, unsigned count)
{
    unsigned live = 0;
    for (unsigned i = count; i; --i) {
        struct row_step *step = steps + i - 1;
        step->after = live;
        live = step->reads | (live & ~step->writes);
    }
    if (live) return 0;  // a temporary would need a definition outside this block

    unsigned current[BUFFERS] = {0}, slots = 0;
    for (unsigned i = 0; i < count; ++i) {
        struct row_step *step = steps + i;
        unsigned busy = 1;  // slot zero denotes an unassigned temporary
        for (unsigned b = 1; b < BUFFERS; ++b) busy |= 1u << current[b];
        for (unsigned b = 1; b < BUFFERS; ++b) {
            const unsigned id = 1u << b;
            if (!(step->writes & id)) continue;
            unsigned slot = current[b];
            if (step->inplace & id) {
                if (!slot) return 0;
            } else {
                for (slot = 1; busy & (1u << slot); ++slot) {}
                if (slot > BUFFERS) return 0;
                busy |= 1u << slot;
                if (slot > slots) slots = slot;
            }
            current[b] = step->slot[b] = slot;
        }
        for (unsigned b = 1; b < BUFFERS; ++b)
            if (!(step->after & (1u << b))) current[b] = 0;
    }
    return slots;
}
