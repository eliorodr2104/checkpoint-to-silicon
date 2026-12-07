#include "table.h"

#include <stdlib.h>
#include <string.h>

#include "util.h"

static uint64_t hash(const char *key, size_t length)
{
    uint64_t h = 1469598103934665603ULL;  // FNV-1a
    for (size_t i = 0; i < length; ++i) h = (h ^ (uint8_t)key[i]) * 1099511628211ULL;
    return h ^ h >> 29;
}

void table_init(struct table *table)
{
    table->capacity = 64;
    table->count = 0;
    table->slots = checked_malloc(table->capacity * sizeof(*table->slots));
    memset(table->slots, 0, table->capacity * sizeof(*table->slots));
}

void table_free(struct table *table)
{
    for (size_t i = 0; i < table->capacity; ++i) free(table->slots[i].key);
    free(table->slots);
    memset(table, 0, sizeof(*table));
}

static struct table_slot *find(const struct table *table, const char *key, size_t length)
{
    size_t mask = table->capacity - 1, i = hash(key, length) & mask;
    for (;; i = (i + 1) & mask) {
        struct table_slot *slot = table->slots + i;
        if (!slot->key || (slot->length == length && !memcmp(slot->key, key, length))) return slot;
    }
}

void table_put(struct table *table, const char *key, size_t length, int64_t value)
{
    if (2 * (table->count + 1) > table->capacity) {  // keep the load under 1/2
        struct table bigger = {NULL, table->capacity * 2, 0};
        bigger.slots = checked_malloc(bigger.capacity * sizeof(*bigger.slots));
        memset(bigger.slots, 0, bigger.capacity * sizeof(*bigger.slots));
        for (size_t i = 0; i < table->capacity; ++i)
            if (table->slots[i].key) *find(&bigger, table->slots[i].key, table->slots[i].length) = table->slots[i];
        free(table->slots);
        bigger.count = table->count;
        *table = bigger;
    }
    struct table_slot *slot = find(table, key, length);
    if (!slot->key) {
        slot->key = checked_malloc(length + 1);
        memcpy(slot->key, key, length);
        slot->key[length] = '\0';
        slot->length = length;
        ++table->count;
    }
    slot->value = value;
}

bool table_get(const struct table *table, const char *key, size_t length, int64_t *value)
{
    const struct table_slot *slot = find(table, key, length);
    if (!slot->key) return false;
    *value = slot->value;
    return true;
}
