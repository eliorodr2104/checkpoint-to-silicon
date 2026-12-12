#pragma once
#include "../lower/moe_visit.h"
#include <string.h>

// Recognize only the adjacent pair emitted by the legacy general driver.
// Require identical operands, distinct input/output and the exact generated spelling.
// Current drivers already arm every shared visit. Leave their source untouched.
static inline bool copy_shared_driver(FILE *out, const char *driver, size_t size)
{
    if (strstr(driver, "moe_shared_arm(") || !strstr(driver, "moe_add_shared("))
        return fwrite(driver, 1, size, out) == size;
    const char *end = driver + size;
    for (const char *line = driver; line < end;) {
        const char *next = memchr(line, '\n', end - line);
        next = next ? next + 1 : end;
        if (!strncmp(line, "    moe_block(&", 15)) {
            char op[128], field[128], expected[768];
            unsigned input, output, plan;
            if (sscanf(line, "    moe_block(&%127[A-Za-z0-9_], &w->%127[A-Za-z0-9_], r->next, r->next_layer, r->layer, "
                       "b[%u], T, b[%u], moe_hidden, moe_up, r->plan + %u", op, field, &input, &output, &plan) == 5
                && input != output) {
                int n = snprintf(expected, sizeof expected,
                    "    moe_block(&%s, &w->%s, r->next, r->next_layer, r->layer, b[%u], T, b[%u], moe_hidden, moe_up, r->plan + %u);\n"
                    "    moe_add_shared(&%s, &w->%s_shared, b[%u], T, b[%u]);\n",
                    op, field, input, output, plan, op, field, input, output);
                if (n > 0 && (size_t)n < sizeof expected && n <= end - line && !memcmp(line, expected, n))
                    emit_moe_arm(out, op, field, input);
            }
        }
        size_t bytes = (size_t)(next - line);
        if (fwrite(line, 1, bytes, out) != bytes) return false;
        line = next;
    }
    return !ferror(out);
}
