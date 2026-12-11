#include "core/platform.h"
#include "model/history.h"

#include <stdlib.h>

bool history_add(struct history *history, const struct wide *text)
{
    history->at = history->count;
    if (!text->len) return true;
    const struct wide *last = history->count ? &history->items[history->count - 1] : NULL;
    if (last && last->len == text->len && !wmemcmp(last->data, text->data, text->len)) return true;
    if (history->count == HISTORY_MAX) {
        free(history->items[0].data);
        for (size_t i = 1; i < HISTORY_MAX; i++) history->items[i - 1] = history->items[i];
        history->count--;
        history->items[history->count] = (struct wide){0};
    }
    struct wide *slot = &history->items[history->count];
    if (!wide_append(slot, text->data, text->len)) return false;
    history->at = ++history->count;
    return true;
}

const struct wide *history_step(struct history *history, const struct wide *current, int step)
{
    if (step < 0) {
        if (!history->at) return NULL;
        if (history->at == history->count) {
            wide_clear(&history->draft);
            if (!wide_append(&history->draft, current->data, current->len)) return NULL;
        }
        return &history->items[--history->at];
    }
    if (history->at >= history->count) return NULL;
    return ++history->at == history->count ? &history->draft : &history->items[history->at];
}

void history_free(struct history *history)
{
    for (size_t i = 0; i < history->count; i++) free(history->items[i].data);
    free(history->draft.data);
}
