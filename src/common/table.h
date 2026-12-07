// A hash table from byte strings to integers (open addressing, keys copied in).
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct table {
    struct table_slot { char *key; size_t length; int64_t value; } *slots;
    size_t capacity, count;  // capacity is a power of two
};

void table_init(struct table *table);
void table_free(struct table *table);
// Inserts or replaces.
void table_put(struct table *table, const char *key, size_t length, int64_t value);
// True and *value when present.
bool table_get(const struct table *table, const char *key, size_t length, int64_t *value);
