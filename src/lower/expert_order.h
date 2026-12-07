#pragma once

#include <stddef.h>
#include <stdint.h>

struct expert_priority {
    size_t entry, ordinal, resident_bytes;
    uint32_t uses;
};

static int by_miss_density(const void *a, const void *b)
{
    const struct expert_priority *x = a, *y = b;
    // P0 has no extent and T1 must load and expand in a slot even if its file pages are mapped.
    const int eligible = (y->resident_bytes != 0) - (x->resident_bytes != 0);
    if (eligible) return eligible;
    // 32-bit uses times a size_t extent. Keep exact ties and the former interleaving within a tie.
    const __uint128_t left = (__uint128_t)x->uses * y->resident_bytes;
    const __uint128_t right = (__uint128_t)y->uses * x->resident_bytes;
    if (left != right) return left > right ? -1 : 1;
    return (x->ordinal > y->ordinal) - (x->ordinal < y->ordinal);
}
