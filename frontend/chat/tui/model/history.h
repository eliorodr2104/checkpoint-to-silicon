// Prompts sent earlier in this run, recalled with Up and Down.
#pragma once

#include <stdbool.h>
#include <stddef.h>

#include "core/buffer.h"

#define HISTORY_MAX 100

struct history {
    struct wide items[HISTORY_MAX];  // oldest first
    size_t count, at;                // at == count: not browsing
    struct wide draft;               // the prompt that was being typed when browsing began
};

// Remembers a sent prompt. Empty text and a repeat of the latest entry are skipped. Ends any browsing.
bool history_add(struct history *history, const struct wide *text);
// Moves to an older (step < 0) or newer entry and returns its text, or NULL at either end. Stepping newer past the
// last entry returns the draft taken from `current` when browsing began.
const struct wide *history_step(struct history *history, const struct wide *current, int step);
void history_free(struct history *history);
