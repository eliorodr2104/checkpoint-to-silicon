#pragma once

#include "../ir/composition.h"

unsigned general_plan_entries(const struct op *o);

// After emitting the operand and expert tables, describe the cyclic decode order for the v1 (single collection) layout.
void emit_expert_schedule(FILE *out, const struct composition *c, unsigned (*phase_count)(const struct op *));
