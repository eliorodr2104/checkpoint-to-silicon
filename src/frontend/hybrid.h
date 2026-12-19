#pragma once
#include <stdbool.h>
#include <stddef.h>

enum hybrid_mode { HYBRID_SOURCE, HYBRID_MIXED, HYBRID_Q4=4, HYBRID_Q8=8 };

bool hybrid_source(const char *directory);
// Options in traversal order: two compact encodings and the original projection.
enum { HYBRID_OPTIONS = 3 };
struct hybrid_plan {
    char layout[65], checkpoint[65];
    struct file_hash **versions;
    char **paths;
    size_t files, fits, experts;
    float *moments, **samples;
    size_t count, fixed, minimum, maximum, payload;
    double *cost, *bytes;
    unsigned *choice;
    size_t *expert, routed;  // 1-based expert index per projection, zero for dense
};
void hybrid_fit_costs(struct hybrid_plan *plan);
void hybrid_check_source(const struct hybrid_plan *plan);
void hybrid_close_source(struct hybrid_plan *plan);
// With no output, SOURCE validates metadata and MIXED estimates the standalone payload.
void hybrid_schedule(const char *directory, const char *output, enum hybrid_mode mode, bool standalone, double expert_rms,
                     struct hybrid_plan *plan);
