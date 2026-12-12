#pragma once
#include <stdbool.h>
#include <string.h>

// The generator emits literal decimal capability fields. Evaluate the final value
// after staged addenda, rejecting malformed or future records conservatively.
struct metal_selection { bool dense, hybrid; };

static inline struct metal_selection metal_selection(const char *text, bool opt_in)
{
    enum { QSA, GPU, HYBRID, VERSION, FULL, OPS, MASK, FIELDS };
    static const char *const fields[] = {"MODEL_QSA", "MODEL_GPU", "MODEL_GPU_HYBRID", "MODEL_METAL_PLAN_VERSION",
                                         "MODEL_METAL_HAS_FULL_DRIVER", "MODEL_METAL_HAS_OPS", "MODEL_METAL_OP_MASK"};
    unsigned value[FIELDS] = {0};
    for (const char *line = text; *line;) {
        const char *end = line + strcspn(line, "\n");
        bool undef = !strncmp(line, "#undef ", 7);
        if (undef || !strncmp(line, "#define ", 8)) {
            const char *key = line + (undef ? 7 : 8);
            size_t length = strcspn(key, " \t\r\n");
            for (unsigned i = 0; i < FIELDS; ++i) {
                if (strlen(fields[i]) != length || strncmp(key, fields[i], length)) continue;
                const char *p = key + length;
                p += strspn(p, " \t");
                unsigned n = 0;
                if (!undef) {
                    if (*p < '0' || *p > '9') return (struct metal_selection){0};
                    while (*p >= '0' && *p <= '9') {
                        n = n * 10 + (*p++ - '0');
                        if (n > (i == MASK ? 1023u : 1u)) return (struct metal_selection){0};
                    }
                }
                if (p + strspn(p, " \t\r") != end) return (struct metal_selection){0};
                value[i] = n;
            }
        }
        line = end + (*end != 0);
    }
    const bool dense = !value[QSA] && value[GPU] && (!value[VERSION] || value[FULL]);
    const bool allowed = value[VERSION] ? value[OPS] && value[MASK] : !value[QSA];
    return (struct metal_selection){dense, !dense && opt_in && allowed && value[HYBRID]};
}
