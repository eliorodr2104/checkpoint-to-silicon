#pragma once

#include <stdbool.h>
#include <stddef.h>

enum adaptive_prefill_reason {
    ADAPTIVE_SHAPE, ADAPTIVE_TUNED, ADAPTIVE_PRESSURE, ADAPTIVE_BUDGET, ADAPTIVE_RECOVERY
};

struct adaptive_prefill {
    bool held, observed_room, cached_cpu;
};

struct adaptive_prefill_choice {
    enum adaptive_prefill_reason reason;
    bool cpu;
    unsigned reused;
};

static struct adaptive_prefill_choice adaptive_choose(struct adaptive_prefill *state, size_t needed, size_t room,
                                                       bool pressure, unsigned reused)
{
    struct adaptive_prefill_choice choice = {ADAPTIVE_SHAPE, false, reused};
    if (!needed) {
        state->cached_cpu &= reused != 0;
        return choice;  // no Metal work to reserve, so this request cannot advance recovery
    }

    choice.reason = ADAPTIVE_TUNED;
    if (pressure || needed > room) {
        state->held = true, state->observed_room = false;
        choice.reason = pressure ? ADAPTIVE_PRESSURE : ADAPTIVE_BUDGET;
    } else if (state->held && !state->observed_room) {
        state->observed_room = true;
        choice.reason = ADAPTIVE_RECOVERY;
    } else {
        state->held = state->observed_room = false;
    }
    choice.cpu = choice.reason != ADAPTIVE_TUNED;
    // A cached prefix and its boundary logits were calculated under the previous policy.
    if (state->cached_cpu != choice.cpu) choice.reused = 0;
    state->cached_cpu = choice.cpu;
    return choice;
}
