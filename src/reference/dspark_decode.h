#pragma once

#include <stddef.h>
#include <stdint.h>

struct dspark_checkpoint;
struct inkling;

// One reference proposal from the full BF16 sidecar, followed by verification against the FP32 target.
// drafts has space for block - 1 IDs; accepted is their consecutive greedy prefix, excluding anchor.
struct dspark_verification { uint32_t anchor, next; size_t accepted; };
struct dspark_verification inkling_dspark_verify(const struct inkling *target, const struct dspark_checkpoint *draft,
                                                 const uint32_t *ids, size_t count, uint32_t *drafts);
