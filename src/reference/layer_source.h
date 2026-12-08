#pragma once

#include <stddef.h>

// Missing carry paths select dependency discovery. Otherwise stdin supplies one COUNT ID... row.
void run_pinned_layer(const char *layout, const char *pin, const char *layer, const char *input, const char *output,
                     char *const *fragments, size_t count);
