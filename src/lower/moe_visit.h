#pragma once
#include <stdbool.h>
#include <stdio.h>

static inline void emit_moe_arm(FILE *out, const char *op, const char *field, unsigned input)
{
    fprintf(out, "    moe_shared_arm(&%s, &w->%s_shared, b[%u], T);\n", op, field, input);
}

static inline void emit_moe_visit(FILE *out, const char *op, const char *field, unsigned input, unsigned output,
                                  unsigned plan, bool shared)
{
    if (shared) emit_moe_arm(out, op, field, input);
    fprintf(out, "    moe_block(&%s, &w->%s, r->next, r->next_layer, r->layer, b[%u], T, b[%u], moe_hidden, moe_up, r->plan + %u);\n",
            op, field, input, output, plan);
    if (shared) fprintf(out, "    moe_add_shared(&%s, &w->%s_shared, b[%u], T, b[%u]);\n", op, field, input, output);
}
