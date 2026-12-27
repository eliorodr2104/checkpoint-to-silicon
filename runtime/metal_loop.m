#include "metal_loop.h"
#include "metal_ops.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

size_t metal_loop_scratch_bytes(struct metal_loop_shape p)
{
    if (!p.width || !p.tokens || !p.rank || p.rank > p.width || !p.sources || p.sources > METAL_RESIDUAL_SOURCES
        || p.width > UINT_MAX / 2 || p.tokens > UINT_MAX / p.width || !(p.eps > 0) || !isfinite(p.eps))
        return 0;
    // Five width-sized rows per token: message, normalized pair, forget, gain. The down projection has rank columns.
    return ((size_t)5 * p.width + p.rank) * p.tokens * sizeof(float);
}

static bool fits(id<MTLBuffer> buffer, size_t offset, size_t bytes)
{
    return buffer && offset % sizeof(float) == 0 && offset <= buffer.length && bytes <= buffer.length - offset;
}

static bool supports_group(id<MTLComputePipelineState> state)
{
    return state && state.threadExecutionWidth == METAL_OP_SIMD_WIDTH && state.maxTotalThreadsPerThreadgroup >= METAL_OP_THREADS;
}

static void project(id<MTLComputeCommandEncoder> e, id<MTLBuffer> weights, size_t at, id<MTLBuffer> scratch,
                    size_t input, size_t output, struct metal_bf16_args p)
{
    [e setBuffer:weights offset:at atIndex:0];
    [e setBuffer:scratch offset:input atIndex:1];
    [e setBuffer:scratch offset:output atIndex:2];
    [e setBytes:&p length:sizeof(p) atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(((size_t)p.rows + METAL_OP_SIMDGROUPS - 1) / METAL_OP_SIMDGROUPS,
                                       ((size_t)p.tokens + 1) / 2, 1)
          threadsPerThreadgroup:MTLSizeMake(METAL_OP_THREADS, 1, 1)];
}

bool metal_loop_encode(id<MTLComputeCommandEncoder> e, const struct metal_loop_pipelines *kernels,
                        struct metal_loop_shape p, const struct metal_loop_buffers *b)
{
    const size_t bytes = metal_loop_scratch_bytes(p);
    if (!bytes || !e || !kernels || !b || !supports_group(kernels->residual) || !supports_group(kernels->norm_pair)
        || !supports_group(kernels->project) || !supports_group(kernels->mix))
        return false;
    const size_t row = (size_t)p.width * p.tokens * sizeof(float), down_bytes = (size_t)p.rank * p.tokens * sizeof(float);
    const size_t gate_bytes = (size_t)p.rank * p.width * sizeof(uint16_t);
    id<MTLBuffer> scratch = b->scratch;
    if (!fits(b->hidden.buffer, b->hidden.offset, row) || !fits(b->previous.buffer, b->previous.offset, row * p.sources)
        || !fits(b->output.buffer, b->output.offset, row) || !fits(b->weights, b->query, (size_t)p.width * sizeof(float))
        || !fits(b->weights, b->down, 2 * gate_bytes) || !fits(b->weights, b->forget, gate_bytes)
        || !fits(b->weights, b->gain, gate_bytes) || !fits(scratch, 0, bytes)
        || scratch == b->hidden.buffer || scratch == b->previous.buffer || scratch == b->output.buffer || scratch == b->weights
        || b->output.buffer == b->previous.buffer || b->output.buffer == b->weights
        || (b->output.buffer == b->hidden.buffer && b->output.offset != b->hidden.offset))
        return false;
    const size_t pair = row, down = 3 * row, forget = down + down_bytes, gain = forget + row;
    const MTLSize group = MTLSizeMake(METAL_OP_THREADS, 1, 1);
    const struct metal_residual_args residual = {p.width, p.tokens, p.sources, 1e-6f};
    [e setComputePipelineState:kernels->residual];
    [e setBuffer:b->previous.buffer offset:b->previous.offset atIndex:0];
    [e setBuffer:b->weights offset:b->query atIndex:1];
    [e setBuffer:scratch offset:0 atIndex:2];
    [e setBytes:&residual length:sizeof(residual) atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(p.tokens, 1, 1) threadsPerThreadgroup:group];
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

    const struct metal_norm_args norm = {p.width, 0, p.eps};
    [e setComputePipelineState:kernels->norm_pair];
    [e setBuffer:b->hidden.buffer offset:b->hidden.offset atIndex:0];
    [e setBuffer:scratch offset:0 atIndex:1];
    [e setBuffer:scratch offset:pair atIndex:2];
    [e setBytes:&norm length:sizeof(norm) atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(p.tokens, 2, 1) threadsPerThreadgroup:group];
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [e setComputePipelineState:kernels->project];
    project(e, b->weights, b->down, scratch, pair, down, (struct metal_bf16_args){2 * p.width, p.rank, p.tokens});
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    const struct metal_bf16_args expand = {p.rank, p.width, p.tokens};
    project(e, b->weights, b->forget, scratch, down, forget, expand);
    project(e, b->weights, b->gain, scratch, down, gain, expand);
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [e setComputePipelineState:kernels->mix];
    [e setBuffer:b->hidden.buffer offset:b->hidden.offset atIndex:0];
    [e setBuffer:scratch offset:0 atIndex:1];
    [e setBuffer:scratch offset:forget atIndex:2];
    [e setBuffer:scratch offset:gain atIndex:3];
    [e setBuffer:b->output.buffer offset:b->output.offset atIndex:4];
    [e dispatchThreads:MTLSizeMake((size_t)p.tokens * p.width, 1, 1) threadsPerThreadgroup:group];
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    return true;
}

static const unsigned batch_sizes[] = {1, 2, 3, 4, 8};
static unsigned batch_slot(unsigned tokens) { return tokens > 4 ? 4 : tokens - 1; }

static id<MTLComputePipelineState> batch_load(id<MTLComputePipelineState> (^load)(NSString *), NSString *name, unsigned threads, bool *ok)
{
    id<MTLComputePipelineState> state = *ok ? load(name) : nil;
    *ok = state && state.threadExecutionWidth == METAL_OP_SIMD_WIDTH && state.maxTotalThreadsPerThreadgroup >= threads;
    return state;
}

bool metal_batch_open(struct metal_batch_kernels *k, id<MTLComputePipelineState> (^load)(NSString *name))
{
    __block bool ok = true;
    id<MTLComputePipelineState> (^get)(NSString *) = ^(NSString *name) { return batch_load(load, name, METAL_OP_SIMD_WIDTH, &ok); };
    for (unsigned t = 0; t < 5; ++t) {
        for (unsigned b = 0; b < 3; ++b)
            k->affine[b][t] = get([NSString stringWithFormat:@"affine_batch%u_%u", b + 2, batch_sizes[t]]);
        k->bf16[t] = get([NSString stringWithFormat:@"bf16_batch_%u", batch_sizes[t]]);
    }
    k->quantize = get(@"expert_quantize_f32"), k->swiglu = get(@"batch_swiglu_f32"), k->mix = get(@"expert_mix_f32");
    return ok;
}

static bool holds(struct metal_loop_view v, size_t bytes) { return fits(v.buffer, v.offset, bytes) && v.offset % 16 == 0; }

static bool apart(struct metal_loop_view a, size_t size, struct metal_loop_view b, size_t bytes)
{
    return a.buffer != b.buffer || a.offset + size <= b.offset || b.offset + bytes <= a.offset;
}

static struct metal_loop_view view_at(struct metal_loop_view v, size_t offset)
{
    return (struct metal_loop_view){v.buffer, v.offset + offset};
}

static void bind_view(id<MTLComputeCommandEncoder> e, struct metal_loop_view v, NSUInteger index)
{
    [e setBuffer:v.buffer offset:v.offset atIndex:index];
}

static bool batch_shape(const struct metal_batch_args *a, unsigned row_unit, unsigned col_unit, unsigned *inputs)
{
    if (!a || !a->rows || a->rows % row_unit || !a->cols || a->cols % col_unit || !a->tokens || a->tokens > METAL_BATCH_TOKENS)
        return false;
    *inputs = 0;
    for (unsigned t = 0; t < a->tokens; ++t) {
        if (a->row[t] == UINT_MAX) return false;
        if (a->row[t] >= *inputs) *inputs = a->row[t] + 1;
    }
    return true;
}

static size_t affine_bytes(unsigned rows, unsigned cols, unsigned bits)
{
    return (size_t)rows * (2 + (size_t)(cols / 64) * (2 + 8 * bits));
}

static size_t stat_bytes(unsigned cols, size_t rows)
{
    return (rows * (cols / 64) * sizeof(struct metal_expert_stats) + 15) & ~(size_t)15;
}

bool metal_batch_affine(id<MTLComputeCommandEncoder> e, const struct metal_batch_kernels *k, unsigned bits,
                        struct metal_loop_view weights, struct metal_loop_view q, struct metal_loop_view stats,
                        struct metal_loop_view out, const struct metal_batch_args *a)
{
    unsigned inputs;
    if (!batch_shape(a, 8, 64, &inputs) || a->cols > METAL_BATCH_COLS || bits < 2 || bits > 4
        || !fits(weights.buffer, weights.offset, affine_bytes(a->rows, a->cols, bits))
        || !holds(q, (size_t)inputs * a->cols * sizeof(uint16_t))
        || !fits(stats.buffer, stats.offset, (size_t)inputs * (a->cols / 64) * sizeof(struct metal_expert_stats))
        || !holds(out, (size_t)a->tokens * a->rows * sizeof(float)))
        return false;
    const unsigned slot = batch_slot(a->tokens), rows = 4 * METAL_BATCH_TILES(a->tokens);
    [e setComputePipelineState:k->affine[bits - 2][slot]];
    bind_view(e, weights, 0), bind_view(e, q, 1), bind_view(e, stats, 2), bind_view(e, out, 3);
    [e setBytes:a length:sizeof(*a) atIndex:4];
    [e setThreadgroupMemoryLength:(NSUInteger)rows * batch_sizes[slot] * (a->cols / 64) * sizeof(float) atIndex:0];
    [e dispatchThreadgroups:MTLSizeMake(a->rows / rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(METAL_OP_SIMD_WIDTH, 1, 1)];
    return true;
}

bool metal_batch_bf16(id<MTLComputeCommandEncoder> e, const struct metal_batch_kernels *k, struct metal_loop_view weights,
                      struct metal_loop_view input, struct metal_loop_view out, const struct metal_batch_args *a)
{
    unsigned inputs;
    size_t weight_bytes = 0, input_bytes = 0, out_bytes = 0;
    if (!batch_shape(a, 1, 8, &inputs) || a->rows > UINT_MAX - METAL_BATCH_BF16_ROWS
        || __builtin_mul_overflow((size_t)a->rows, a->cols, &weight_bytes)
        || __builtin_mul_overflow(weight_bytes, sizeof(uint16_t), &weight_bytes)
        || __builtin_mul_overflow((size_t)inputs, a->cols, &input_bytes)
        || __builtin_mul_overflow(input_bytes, sizeof(float), &input_bytes)
        || __builtin_mul_overflow((size_t)a->tokens, a->rows, &out_bytes)
        || __builtin_mul_overflow(out_bytes, sizeof(float), &out_bytes)
        || !fits(weights.buffer, weights.offset, weight_bytes)
        || !fits(input.buffer, input.offset, input_bytes)
        || !fits(out.buffer, out.offset, out_bytes))
        return false;
    [e setComputePipelineState:k->bf16[batch_slot(a->tokens)]];
    bind_view(e, weights, 0), bind_view(e, input, 1), bind_view(e, out, 2);
    [e setBytes:a length:sizeof(*a) atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake((a->rows + METAL_BATCH_BF16_ROWS - 1) / METAL_BATCH_BF16_ROWS, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(METAL_OP_SIMD_WIDTH, 1, 1)];
    return true;
}

bool metal_batch_quantize(id<MTLComputeCommandEncoder> e, const struct metal_batch_kernels *k, struct metal_loop_view input,
                          struct metal_loop_view up, struct metal_loop_view signs, struct metal_loop_view q,
                          struct metal_loop_view stats, const struct metal_quant_args *a, unsigned rows)
{
    // The rotation blocks of runtime rotation_of: the largest power of two dividing cols, up to 128.
    if (!a || !rows || !a->cols || a->cols % 64 || a->cols > METAL_BATCH_COLS || a->block != (a->cols % 128 ? 64 : 128)
        || !(a->gate_cap >= 0 && a->up_cap >= 0) || (a->gate_cap > 0) != (a->up_cap > 0))
        return false;
    const size_t plane = (size_t)rows * a->cols * sizeof(float);
    if (!holds(input, plane) || (a->gated && !holds(up, plane)) || !holds(signs, a->cols) || !holds(q, plane / 2)
        || !fits(stats.buffer, stats.offset, (size_t)rows * (a->cols / 64) * sizeof(struct metal_expert_stats)))
        return false;
    [e setComputePipelineState:k->quantize];
    bind_view(e, input, 0), bind_view(e, a->gated ? up : input, 1), bind_view(e, q, 2), bind_view(e, stats, 3), bind_view(e, signs, 4);
    [e setBytes:a length:sizeof(*a) atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake((a->cols + 127) / 128, rows, 1)
          threadsPerThreadgroup:MTLSizeMake(METAL_OP_SIMD_WIDTH, 1, 1)];
    return true;
}

size_t metal_batch_ffn_scratch(unsigned hidden, unsigned tokens)
{
    return tokens && tokens <= METAL_BATCH_TOKENS && hidden && hidden % 8 == 0 ? (size_t)2 * tokens * hidden * sizeof(float) : 0;
}

bool metal_batch_ffn(id<MTLComputeCommandEncoder> e, const struct metal_batch_kernels *k, const struct metal_batch_ffn *p)
{
    const size_t scratch = metal_batch_ffn_scratch(p->hidden, p->tokens), row = (size_t)p->tokens * p->width * sizeof(float);
    const size_t matrix = (size_t)p->width * p->hidden * sizeof(uint16_t);
    const struct metal_loop_view parts[] = {p->gate, p->up, p->down};
    if (!e || !k || !scratch || !p->width || p->width % 8 || !holds(p->scratch, scratch) || !holds(p->input, row)
        || !holds(p->output, row) || !apart(p->scratch, scratch, p->input, row) || !apart(p->scratch, scratch, p->output, row)
        || !apart(p->output, row, p->input, row))
        return false;
    for (unsigned i = 0; i < 3; ++i)
        if (!fits(parts[i].buffer, parts[i].offset, matrix) || !apart(p->scratch, scratch, parts[i], matrix)
            || !apart(p->output, row, parts[i], matrix)) return false;
    const struct metal_loop_view up = view_at(p->scratch, scratch / 2);
    const struct metal_batch_args in = {p->hidden, p->width, p->tokens, {0, 1, 2, 3, 4, 5, 6, 7}};
    const struct metal_batch_args out = {p->width, p->hidden, p->tokens, {0, 1, 2, 3, 4, 5, 6, 7}};
    metal_batch_bf16(e, k, p->gate, p->input, p->scratch, &in);
    metal_batch_bf16(e, k, p->up, p->input, up, &in);
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [e setComputePipelineState:k->swiglu];
    bind_view(e, p->scratch, 0), bind_view(e, up, 1);
    [e dispatchThreads:MTLSizeMake((size_t)p->tokens * p->hidden / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(METAL_OP_SIMD_WIDTH, 1, 1)];
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    metal_batch_bf16(e, k, p->down, p->scratch, p->output, &out);
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    return true;
}

// Scratch of a routed visit: the shared gate/up input, then one row per (expert, token) route of each intermediate.
struct batch_layout { size_t stats, gate, up, q, down_stats, down, bytes; };
static struct batch_layout batch_layout(unsigned width, unsigned hidden, unsigned tokens, unsigned routed)
{
    struct batch_layout l;
    l.stats = (size_t)tokens * width * sizeof(uint16_t);
    l.gate = l.stats + stat_bytes(width, tokens);
    l.up = l.gate + (size_t)routed * hidden * sizeof(float);
    l.q = l.up + (size_t)routed * hidden * sizeof(float);
    l.down_stats = l.q + (size_t)routed * hidden * sizeof(uint16_t);
    l.down = l.down_stats + stat_bytes(hidden, routed);
    l.bytes = l.down + (size_t)routed * width * sizeof(float);
    return l;
}

size_t metal_batch_experts_scratch(unsigned width, unsigned hidden, unsigned tokens, unsigned routed)
{
    if (!width || width % 64 || width > METAL_BATCH_COLS || !hidden || hidden % 64 || hidden > METAL_BATCH_COLS
        || !tokens || tokens > METAL_BATCH_TOKENS || !routed || routed > METAL_BATCH_TOKENS * METAL_BATCH_ROUTES)
        return 0;
    return batch_layout(width, hidden, tokens, routed).bytes;
}

bool metal_batch_experts(id<MTLComputeCommandEncoder> e, const struct metal_batch_kernels *k, const struct metal_batch_layer *p)
{
    struct metal_mix_args mix = {.width = p->width};
    unsigned routed = 0;
    for (unsigned i = 0; i < p->count; ++i) {
        const struct gpu_batch_expert *r = p->experts[i].route;
        if (!r->tokens || r->tokens > p->tokens || p->tokens > METAL_BATCH_TOKENS) return false;
        for (unsigned j = 0; j < r->tokens; ++j) {
            const unsigned t = r->token[j];
            if (t >= p->tokens || mix.count[t] == METAL_BATCH_ROUTES) return false;
            mix.route[t][mix.count[t]++] = (struct metal_route){routed++, r->weight[j]};
        }
    }
    const size_t bytes = metal_batch_experts_scratch(p->width, p->hidden, p->tokens, routed);
    const size_t row = (size_t)p->tokens * p->width * sizeof(float);
    if (!e || !k || !bytes || !holds(p->scratch, bytes) || !holds(p->input, row) || !holds(p->output, row)
        || !holds(p->width_signs, p->width) || !holds(p->hidden_signs, p->hidden)
        || !(p->gate_cap >= 0 && p->up_cap >= 0) || (p->gate_cap > 0) != (p->up_cap > 0)
        || !apart(p->scratch, bytes, p->input, row) || !apart(p->scratch, bytes, p->output, row) || !apart(p->output, row, p->input, row)
        || !apart(p->scratch, bytes, p->width_signs, p->width) || !apart(p->scratch, bytes, p->hidden_signs, p->hidden)
        || !apart(p->output, row, p->width_signs, p->width) || !apart(p->output, row, p->hidden_signs, p->hidden))
        return false;
    for (unsigned i = 0; i < p->count; ++i) {
        const struct metal_batch_expert *x = p->experts + i;
        const struct metal_loop_view parts[] = {x->gate, x->up, x->down};
        const unsigned bits[] = {x->route->gate_bits, x->route->up_bits, x->route->down_bits};
        for (unsigned j = 0; j < 3; ++j) {
            const size_t size = bits[j] < 2 || bits[j] > 4 ? 0 : j < 2 ? affine_bytes(p->hidden, p->width, bits[j])
                                                                    : affine_bytes(p->width, p->hidden, bits[j]);
            if (!size || !fits(parts[j].buffer, parts[j].offset, size) || !apart(p->scratch, bytes, parts[j], size)
                || !apart(p->output, row, parts[j], size)) return false;
        }
    }

    const struct batch_layout l = batch_layout(p->width, p->hidden, p->tokens, routed);
    const struct metal_loop_view s = p->scratch;
    const size_t F = p->hidden, W = p->width, groups = (F / 64) * sizeof(struct metal_expert_stats);
    const struct metal_quant_args in = {p->width, p->width % 128 ? 64 : 128, 0, 0, 0};
    const struct metal_quant_args act = {p->hidden, p->hidden % 128 ? 64 : 128, 1, p->gate_cap, p->up_cap};
    metal_batch_quantize(e, k, p->input, p->input, p->width_signs, s, view_at(s, l.stats), &in, p->tokens);
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    for (unsigned i = 0, first = 0; i < p->count; first += p->experts[i++].route->tokens) {
        const struct metal_batch_expert *x = p->experts + i;
        struct metal_batch_args a = {p->hidden, p->width, x->route->tokens, {0}};
        memcpy(a.row, x->route->token, a.tokens * sizeof(*a.row));
        metal_batch_affine(e, k, x->route->gate_bits, x->gate, s, view_at(s, l.stats), view_at(s, l.gate + first * F * sizeof(float)), &a);
        metal_batch_affine(e, k, x->route->up_bits, x->up, s, view_at(s, l.stats), view_at(s, l.up + first * F * sizeof(float)), &a);
    }
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    metal_batch_quantize(e, k, view_at(s, l.gate), view_at(s, l.up), p->hidden_signs, view_at(s, l.q), view_at(s, l.down_stats), &act, routed);
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    for (unsigned i = 0, first = 0; i < p->count; first += p->experts[i++].route->tokens) {
        const struct metal_batch_expert *x = p->experts + i;
        const struct metal_batch_args a = {p->width, p->hidden, x->route->tokens, {0, 1, 2, 3, 4, 5, 6, 7}};
        metal_batch_affine(e, k, x->route->down_bits, x->down, view_at(s, l.q + first * F * sizeof(uint16_t)),
                           view_at(s, l.down_stats + first * groups), view_at(s, l.down + first * W * sizeof(float)), &a);
    }
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [e setComputePipelineState:k->mix];
    bind_view(e, view_at(s, l.down), 0), bind_view(e, p->output, 1);
    [e setBytes:&mix length:sizeof(mix) atIndex:2];
    [e dispatchThreads:MTLSizeMake(W / 4, p->tokens, 1) threadsPerThreadgroup:MTLSizeMake(METAL_OP_SIMD_WIDTH, 1, 1)];
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    return true;
}

bool metal_route_open(struct metal_route_kernels *k, id<MTLComputePipelineState> (^load)(NSString *name))
{
    bool ok = true;
    for (unsigned t = 0; t < 5; ++t)
        for (unsigned b = 0; b < 3; ++b)
            k->affine[b][t] = batch_load(load, [NSString stringWithFormat:@"affine_route%u_%u", b + 2, batch_sizes[t]], METAL_OP_SIMD_WIDTH, &ok);
    k->route = batch_load(load, @"batch_route", METAL_OP_SIMD_WIDTH * METAL_BATCH_TOKENS, &ok);
    return ok;
}

// The plan, a job list per bucket (gate and up of every route), the logits, then the scratch of metal_batch_experts.
struct route_layout { size_t jobs, bucket, logits, visit, bytes; };
static struct route_layout route_layout(unsigned width, unsigned hidden, unsigned tokens, unsigned experts, unsigned top_k)
{
    struct route_layout l;
    l.jobs = (sizeof(struct metal_route_plan) + 15) & ~(size_t)15;
    l.bucket = (size_t)2 * tokens * top_k * sizeof(struct metal_route_job);
    l.logits = (l.jobs + METAL_ROUTE_BUCKETS * l.bucket + 15) & ~(size_t)15;
    l.visit = (l.logits + (size_t)tokens * experts * sizeof(float) + 15) & ~(size_t)15;
    l.bytes = l.visit + batch_layout(width, hidden, tokens, tokens * top_k).bytes;
    return l;
}

size_t metal_batch_routed_scratch(unsigned width, unsigned hidden, unsigned tokens, unsigned experts, unsigned top_k)
{
    if (!top_k || top_k > METAL_BATCH_ROUTES || top_k > experts || experts > METAL_ROUTE_EXPERTS || tokens > METAL_BATCH_TOKENS
        || !metal_batch_experts_scratch(width, hidden, tokens, tokens * top_k)) return 0;
    return route_layout(width, hidden, tokens, experts, top_k).bytes;
}

// One indirect dispatch per width in use and kernel size up to the visit's rows. Empty buckets have no threadgroups.
static void route_buckets(id<MTLComputeCommandEncoder> e, const struct metal_route_kernels *k, const struct metal_batch_routed *p,
                          const struct route_layout *l, bool down)
{
    const unsigned groups = (down ? p->hidden : p->width) / 64;
    for (unsigned b = 0; b < 3; ++b)
        for (unsigned slot = 0; p->widths >> (b + 2) & 1 && slot <= batch_slot(p->tokens); ++slot) {
            const unsigned bucket = ((down ? 3 : 0) + b) * METAL_ROUTE_SLOTS + slot;
            [e setComputePipelineState:k->affine[b][slot]];
            bind_view(e, view_at(p->scratch, l->jobs + bucket * l->bucket), 4);
            [e setThreadgroupMemoryLength:(NSUInteger)4 * METAL_BATCH_TILES(batch_sizes[slot]) * batch_sizes[slot] * groups * sizeof(float) atIndex:0];
            [e dispatchThreadgroupsWithIndirectBuffer:p->scratch.buffer
                                 indirectBufferOffset:p->scratch.offset + offsetof(struct metal_route_plan, groups[bucket])
                                threadsPerThreadgroup:MTLSizeMake(METAL_OP_SIMD_WIDTH, 1, 1)];
        }
}

bool metal_batch_routed(id<MTLComputeCommandEncoder> e, const struct metal_batch_kernels *k, const struct metal_route_kernels *r,
                        const struct metal_batch_routed *p)
{
    const size_t bytes = metal_batch_routed_scratch(p->width, p->hidden, p->tokens, p->experts, p->top_k);
    const size_t row = (size_t)p->tokens * p->width * sizeof(float);
    if (!e || !k || !r || !bytes || !holds(p->scratch, bytes) || !holds(p->input, row) || !holds(p->output, row)
        || !apart(p->output, row, p->scratch, bytes) || p->table.offset % 8 || p->layer == UINT_MAX || !p->widths || p->widths & ~0x1cu
        || !holds(p->width_signs, p->width) || !holds(p->hidden_signs, p->hidden)
        || !(p->gate_cap >= 0 && p->up_cap >= 0) || (p->gate_cap > 0) != (p->up_cap > 0)) return false;
    const struct { struct metal_loop_view view; size_t bytes; } parts[] = {
        {p->router, (size_t)p->experts * p->width * sizeof(uint16_t)}, {p->table, p->experts * sizeof(struct metal_route_expert)},
        {p->width_signs, p->width}, {p->hidden_signs, p->hidden}, {p->choice, sizeof(struct metal_route_choice)},
        {p->halted, sizeof(unsigned)}, {p->input, row}, {p->bias, p->experts * sizeof(float)}};  // the bias last: sigmoid only
    const unsigned part_count = (unsigned)(sizeof(parts) / sizeof(*parts)) - !p->sigmoid;
    for (unsigned i = 0; i < part_count; ++i)
        if (!fits(parts[i].view.buffer, parts[i].view.offset, parts[i].bytes) || !apart(p->scratch, bytes, parts[i].view, parts[i].bytes)
            || !apart(p->output, row, parts[i].view, parts[i].bytes)) return false;
    // Writable router outputs (`choice` at index 4, `halted` at index 5) must not alias any other view.
    for (unsigned w = 4; w <= 5; ++w)
        for (unsigned i = 0; i < part_count; ++i)
            if (i != w && !apart(parts[w].view, parts[w].bytes, parts[i].view, parts[i].bytes)) return false;

    const unsigned routed = p->tokens * p->top_k;
    const struct route_layout l = route_layout(p->width, p->hidden, p->tokens, p->experts, p->top_k);
    const struct batch_layout v = batch_layout(p->width, p->hidden, p->tokens, routed);
    const struct metal_loop_view s = p->scratch, visit = view_at(s, l.visit), logits = view_at(s, l.logits);
    const struct metal_batch_args score = {p->experts, p->width, p->tokens, {0, 1, 2, 3, 4, 5, 6, 7}};
    const struct metal_quant_args in = {p->width, p->width % 128 ? 64 : 128, 0, 0, 0};
    const struct metal_quant_args act = {p->hidden, p->hidden % 128 ? 64 : 128, 1, p->gate_cap, p->up_cap};
    const struct metal_route_args args = {p->experts, p->top_k, p->tokens, p->width, p->hidden, p->layer, p->widths, p->sigmoid,
                                          p->renormalize, p->scale};
    metal_batch_bf16(e, k, p->router, p->input, logits, &score);
    metal_batch_quantize(e, k, p->input, p->input, p->width_signs, visit, view_at(visit, v.stats), &in, p->tokens);
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [e setComputePipelineState:r->route];
    bind_view(e, logits, 0), bind_view(e, p->sigmoid ? p->bias : logits, 1), bind_view(e, p->table, 2), bind_view(e, s, 3);
    bind_view(e, view_at(s, l.jobs), 4), bind_view(e, p->choice, 5), bind_view(e, p->halted, 6);
    [e setBytes:&args length:sizeof(args) atIndex:7];
    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(METAL_OP_SIMD_WIDTH * p->tokens, 1, 1)];
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    // Gate rows, then as many up rows: an up job starts at output row `routed` + its first route.
    bind_view(e, p->table, 0), bind_view(e, visit, 1), bind_view(e, view_at(visit, v.stats), 2), bind_view(e, view_at(visit, v.gate), 3);
    route_buckets(e, r, p, &l, false);
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    metal_batch_quantize(e, k, view_at(visit, v.gate), view_at(visit, v.up), p->hidden_signs, view_at(visit, v.q),
                         view_at(visit, v.down_stats), &act, routed);
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    bind_view(e, p->table, 0), bind_view(e, view_at(visit, v.q), 1), bind_view(e, view_at(visit, v.down_stats), 2), bind_view(e, view_at(visit, v.down), 3);
    route_buckets(e, r, p, &l, true);
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [e setComputePipelineState:k->mix];
    bind_view(e, view_at(visit, v.down), 0), bind_view(e, p->output, 1), bind_view(e, s, 2);
    [e dispatchThreadgroupsWithIndirectBuffer:s.buffer indirectBufferOffset:s.offset + offsetof(struct metal_route_plan, groups[METAL_ROUTE_BUCKETS])
                        threadsPerThreadgroup:MTLSizeMake(METAL_OP_SIMD_WIDTH, 1, 1)];
    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    return true;
}
