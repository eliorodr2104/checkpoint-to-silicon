#include "expert_schedule.h"

#include <limits.h>
#include <stdlib.h>

#include "../common/util.h"

// One route visit per application is enough for the current one-MoE-per-layer expert payload. The plan index is
// independent of layer identity: the same layer can route differently on different applications of a loop.
struct visit { unsigned plan, run, layer, next_same; };

void emit_expert_schedule(FILE *out, const struct composition *c, unsigned (*phase_count)(const struct op *))
{
    if (!c->run_count || !c->layers) return;
    struct visit *visits = checked_malloc(c->run_count * sizeof(*visits));
    unsigned count = 0, experts = 0, hidden = 0, plan = 0;
    for (unsigned run = 0; run < c->run_count; ++run) {
        const struct application *a = c->run + run;
        const struct block *b = c->blocks + a->block;
        bool routed = false;
        for (unsigned i = 0; i < b->count; ++i) {
            const struct op *o = b->ops + i;
            const unsigned steps = phase_count(o);
            if (steps >= UINT_MAX - plan) goto done;  // leave a phase for readout
            if (o->tech == TECH_MOE) {
                if (!count) experts = o->p.moe.experts, hidden = o->p.moe.hidden;
                if (routed || steps != 1 || !experts || !hidden || a->layer >= c->layers ||
                    o->p.moe.experts != experts || o->p.moe.hidden != hidden) goto done;
                visits[count++] = (struct visit){.plan = plan, .run = run, .layer = a->layer};
                routed = true;
            }
            plan += steps;
        }
    }
    if (!count || experts > SIZE_MAX / c->layers) goto done;

    unsigned *next = checked_malloc(c->layers * sizeof(*next));
    for (unsigned i = count; i--;) next[visits[i].layer] = i;
    for (unsigned i = count; i--;) {
        struct visit *v = visits + i;
        v->next_same = next[v->layer];
        next[v->layer] = i;
    }
    free(next);

    // The streamed service uses distinct entry ranges even if checkpoint tensors happen to be equal. A repeated
    // application of one stored layer uses the same range. Bind the metadata to the actual emitted table geometry.
    fprintf(out, "\n#if MODEL_EXPERT_COLLECTIONS == 1 && MODEL_EXPERTS == %u && MODEL_EXPERT_ENTRIES == %zu && MODEL_PLAN == %u\n"
                 "#define MODEL_EXPERT_SCHEDULE_V1 1\n#define MODEL_EXPERT_VISITS %u\n#define MODEL_EXPERT_RUNS %u\n"
                 "struct expert_visit { unsigned plan, run, layer, next, next_same; size_t entry_base; };\n"
                 "static const struct expert_visit model_expert_visits[MODEL_EXPERT_VISITS] = {\n",
            experts, (size_t)c->layers * experts, plan + 1, count, c->run_count);
    for (unsigned i = 0; i < count; ++i) {
        const struct visit *v = visits + i;
        fprintf(out, "    {%u, %u, %u, %u, %u, %zu},\n", v->plan, v->run, v->layer, i + 1 == count ? 0 : i + 1,
                v->next_same, (size_t)v->layer * experts);
    }
    fputs("};\nstatic const unsigned model_expert_visit_at_plan[MODEL_PLAN] = {\n", out);
    for (unsigned i = 0; i < count; ++i) fprintf(out, "    [%u] = %u,\n", visits[i].plan, i + 1);
    fputs("};\n#endif\n", out);
done:
    free(visits);
}
