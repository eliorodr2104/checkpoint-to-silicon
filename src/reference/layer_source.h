#pragma once

#include <stdbool.h>
#include <stddef.h>

struct pinned_layer_options {
    bool scored_prefix, published_ple;
    unsigned gate_languages;
    const char *gate_rows;
    const char *previous_receipt;
    const char *ple_bundle, *ple_receipt, *ple_receipt_pin;
};

// Missing carry paths select dependency discovery. Stage "embed" builds carry from the original embedding.
// A scored prefix visits COUNT-1 positions and binds all COUNT IDs, including the final target, in its receipt.
void run_pinned_layer(const char *layout, const char *pin, const char *layer, const char *input, const char *output,
                      char *const *fragments, size_t count, struct pinned_layer_options options);

void run_quantize_layer(const char *layout, const char *pin, const char *layer, const char *plan, const char *previous,
                        const char *output, char *const *fragments, size_t count, struct pinned_layer_options options);
