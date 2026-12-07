// Local graph transformations run before row liveness and C emission.
#include <string.h>
#include "lower.h"

static bool read_value_dead(const struct block *block, unsigned first, unsigned value)
{
    for (unsigned i = first; i < block->count; ++i) {
        const struct op *o = block->ops + i;
        // A later consumer needs the original value up to the next unconditional definition.
        for (unsigned j = 0; j < 3; ++j) if (o->in[j] == value) return false;
        if (o->out[0] == value) break;
    }
    return true;
}

unsigned lower_mixer_reuses_norm(const struct block *block, unsigned mixer)
{
    if (!mixer || mixer >= block->count) return 0;
    const struct op *o = block->ops + mixer, *norm = o - 1;
    const unsigned source = norm->out[0], dest = o->out[0];
    if (norm->tech != TECH_NORM || !source || source >= BUFFERS || !dest || dest >= BUFFERS || source == dest)
        return 0;
    // Both attention drivers finish their input projections before output. Dense FFN finishes gate/up before down.
    // MoE keeps reading its input after clearing and writing the output.
    const unsigned inputs = o->tech == TECH_ATTENTION ? o->p.attention.inputs : o->tech == TECH_FFN ? 1 : 0;
    if (inputs != 1 && inputs != 3) return 0;
    for (unsigned j = 0; j < inputs; ++j)
        if (o->in[j] == source && read_value_dead(block, mixer + 1, source)) return source;
    return 0;
}

static unsigned read_into_norm(const struct block *block, unsigned first, bool bound_multi_reads)
{
    const struct op *read = block->ops + first;
    if (read->tech != TECH_READ) return 0;
    const unsigned queries = read->p.read.queries;
    if (!queries || queries > 3 || (queries > 1 && !bound_multi_reads) || block->count - first <= queries) return 0;
    for (unsigned q = 0; q < queries; ++q) {
        const struct op *norm = read + 1 + q;
        const unsigned tmp = read->out[q], dest = norm->out[0];
        if (norm->tech != TECH_NORM || norm->in[0] != tmp || !tmp || !dest || dest == read->in[0] ||
            !read_value_dead(block, first + queries + 1, tmp))
            return 0;
        // Earlier writes must not affect any normalizer input or another query's destination.
        for (unsigned j = 0; j < queries; ++j) if (dest == read->out[j]) return 0;
        for (unsigned j = 0; j < q; ++j)
            if (dest == read[j + 1].out[0] || tmp == read->out[j]) return 0;
    }
    return queries;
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
struct block lower_plan_block(const struct block *source, struct op *rewritten, uint8_t *call_size, bool bound_multi_reads)
{
    struct block result = *source;
    if (rewritten && source->count) {
        memcpy(rewritten, source->ops, source->count * sizeof(*rewritten));
        result.ops = rewritten;
        for (unsigned i = 0; i < result.count; ++i) {
            const unsigned queries = read_into_norm(&result, i, bound_multi_reads);
            for (unsigned q = 0; q < queries; ++q) {
                struct op *norm = rewritten + i + 1 + q;
                rewritten[i].out[q] = norm->in[0] = norm->out[0];
            }
            i += queries;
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
