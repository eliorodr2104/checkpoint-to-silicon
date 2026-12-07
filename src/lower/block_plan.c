// Local graph transformations run before row liveness and C emission.
#include <string.h>
#include "lower.h"

bool lower_read_into_norm(const struct block *block, unsigned first)
{
    if (first >= block->count || block->count - first < 2) return false;
    const struct op *read = block->ops + first, *norm = read + 1;
    const unsigned tmp = read->out[0], dest = norm->out[0];
    if (read->tech != TECH_READ || read->p.read.queries != 1 || norm->tech != TECH_NORM || norm->in[0] != tmp
        || !tmp || !dest || dest == tmp || dest == read->in[0]) return false;
    // A later consumer of the unnormalized value needs its original buffer. A new definition ends that lifetime.
    for (unsigned i = first + 2; i < block->count; ++i) {
        const struct op *o = block->ops + i;
        for (unsigned j = 0; j < 3; ++j) if (o->in[j] == tmp) return false;
        if (o->out[0] == tmp) break;
    }
    return true;
}

static bool message_triplet(const struct block *block, unsigned first)
{
    if (block->count - first < 3) return false;
    const struct op *ops = block->ops + first;
    for (unsigned i = 0; i < 3; ++i) {
        if (ops[i].tech != TECH_MESSAGE || ops[i].p.message.rank != ops[0].p.message.rank
            || ops[i].p.message.eps != ops[0].p.message.eps)
            return false;
        for (unsigned j = 0; j < i; ++j)
            if (ops[i].out[0] == ops[j].out[0] || ops[i].in[0] == ops[j].out[0] || ops[i].out[0] == ops[j].in[0])
                return false;
    }
    return true;
}

// A zero extent marks an operation consumed by the preceding call.
struct block lower_plan_block(const struct block *source, struct op *rewritten, uint8_t *call_size)
{
    struct block result = *source;
    if (rewritten && source->count) {
        memcpy(rewritten, source->ops, source->count * sizeof(*rewritten));
        result.ops = rewritten;
        for (unsigned i = 0; i < result.count; ++i)
            if (lower_read_into_norm(&result, i)) {
                rewritten[i].out[0] = rewritten[i + 1].in[0] = rewritten[i + 1].out[0];
                ++i;
            }
    }
    for (unsigned i = 0; i < result.count;) {
        const unsigned n = message_triplet(&result, i) ? 3 : 1;
        call_size[i] = n;
        for (unsigned j = 1; j < n; ++j) call_size[i + j] = 0;
        i += n;
    }
    return result;
}
