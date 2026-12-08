#pragma once

#include <stdbool.h>
#include <stddef.h>

// Missing carry paths select dependency discovery. Stage "embed" builds carry from the original embedding.
// A scored prefix visits COUNT-1 positions and binds all COUNT IDs, including the final target, in its receipt.
void run_pinned_layer(const char *layout, const char *pin, const char *layer, const char *input, const char *output,
                      char *const *fragments, size_t count, bool scored_prefix);
