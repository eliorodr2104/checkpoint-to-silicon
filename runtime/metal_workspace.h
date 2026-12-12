#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

// No ownership transfer. The arena owner must retain the region through command completion.
struct metal_view {
    uintptr_t base;
    size_t length, offset;
};

static inline bool metal_round(size_t bytes, size_t page, size_t *rounded)
{
    if (!page || (page & (page - 1)) || bytes > SIZE_MAX - (page - 1)) return false;
    *rounded = (bytes + page - 1) & ~(page - 1);
    return true;
}

static inline bool metal_range(size_t length, size_t offset, size_t bytes, size_t alignment)
{
    return alignment && !(offset % alignment) && bytes && offset <= length && bytes <= length - offset;
}

static inline bool metal_view_check(struct metal_view view, size_t bytes, size_t alignment, size_t page,
                                    size_t limit, uintptr_t region, size_t extent)
{
    return page && view.base && !(view.base % page) && !(view.length % page) && view.length <= limit
        && view.length <= UINTPTR_MAX - view.base && region <= view.base && extent <= UINTPTR_MAX - region
        && view.base + view.length <= region + extent && metal_range(view.length, view.offset, bytes, alignment);
}

// Accumulate the charge per allocation. A refused reservation leaves the plan intact.
struct metal_workspace { size_t page, limit, budget, used; bool pressure; };

static inline bool metal_reserve(struct metal_workspace *plan, size_t count, size_t stride, size_t *allocation)
{
    size_t rounded;
    if (plan->pressure || (stride && count > SIZE_MAX / stride)
        || !metal_round(count * stride, plan->page, &rounded) || rounded > plan->limit
        || plan->used > plan->budget || rounded > plan->budget - plan->used) return false;
    plan->used += rounded;
    if (allocation) *allocation = rounded;
    return true;
}
