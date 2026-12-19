#pragma once

#include <stdbool.h>
#include <stddef.h>

struct pinned_layer_options {
    bool scored_prefix, calibrate, published_ple, packed;
    unsigned ple_bits;
    double ple_mixed;                // lower-stages --ple-bits mixed:BUDGET[:GROUP_ROWS]
    unsigned ple_mixed_group, ple_mixed_min;  // rows per group (0: default), lowest offered row format (0: INT4)
    const char *ple_ids;             // --ple-ids SHA256:/PATH calibration rows for the touch counts
    unsigned gate_languages;
    const char *gate_rows;
    const char *calibration_domains;
    const char *previous_receipt;
    const char *ple_bundle, *ple_receipt, *ple_receipt_pin;
    const char *ple_preview_plan;
    const char *packed_widths, *packed_receipt, *search_receipt;
};

struct json;
struct model;
struct rows;
struct reference_carry_identity {
    const struct model *model;
    const struct rows *rows;
    const char *manifest, *producer, *settings, *ids, *carry;
    size_t bytes;
    unsigned next_layer;
    bool scored_prefix, packed_search;
};
void require_reference_carry(const struct json *record, const struct reference_carry_identity *expected);

// Missing carry paths select dependency discovery. Stage "embed" builds carry from the original embedding.
// A scored prefix visits COUNT-1 positions. Calibration visits all COUNT positions. Both bind all COUNT IDs.
void run_pinned_layer(const char *layout, const char *pin, const char *layer, const char *input, const char *output,
                      char *const *fragments, size_t count, struct pinned_layer_options options);

void run_quantize_layer(const char *layout, const char *pin, const char *layer, const char *plan, const char *previous,
                        const char *output, char *const *fragments, size_t count, struct pinned_layer_options options);
void run_lower_stages(const char *layout, const char *pin, const char *widths, const char *output,
                      char *const *fragments, size_t count, struct pinned_layer_options options);
void run_staged_width_plan(const char *layout, const char *pin, unsigned width);
void run_staged_reuse_plan(const char *layout, const char *pin, const char *old_plan, const char *new_plan);

void run_link_stages(const char *layout, const char *pin, const char *lower, const char *output,
                     const char *cpu, unsigned domains, const char *qsa_weights, const char *dflash, bool mixed_hyper, unsigned compact,
                     const char *draft_routes, const char *expert_order);
