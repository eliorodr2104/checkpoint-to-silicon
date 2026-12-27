// Included by metal.m after the shared device, pipeline and command wait declarations.
#include "metal_experts.h"

static id<MTLComputePipelineState> expert_project, expert_project_pair;
static id<MTLBuffer> expert_packed, expert_activation, expert_output;
static unsigned expert_capacity;
static bool expert_batching;

static size_t expert_matrix_size(unsigned rows, unsigned cols, unsigned bits)
{
    return (size_t)rows * (2 + (size_t)(cols / 64) * (2 + 8 * bits));
}

static size_t gpu_hybrid_experts_open(id<MTLLibrary> library, unsigned width, unsigned hidden,
                                     unsigned capacity, size_t budget)
{
    if (!width || !hidden || width % 64 || hidden % 64 || capacity < 2) return 0;
    const unsigned dim = width > hidden ? width : hidden;
    const size_t page = vm_page_size, limit = device.maxBufferLength & ~(page - 1);
    const size_t packed_row = expert_matrix_size(hidden, width, 4), packed_down = expert_matrix_size(width, hidden, 4);
    if (packed_row > limit / 2 || packed_down > limit) return 0;
    const size_t gate_up = 2 * ((packed_row + 15) & ~(size_t)15);
    const size_t down = (packed_down + 15) & ~(size_t)15;
    struct metal_workspace plan = {page, limit, budget, 0, false};
    size_t packed, activation, output;
    if (!metal_reserve(&plan, 1, gate_up > down ? gate_up : down, &packed)) return 0;
    const size_t activation_row = 2 * (size_t)dim + (size_t)(dim / 64) * sizeof(struct metal_expert_stats);
    const size_t gate_up_columns = 2 * (size_t)hidden;
    const size_t output_row = (gate_up_columns > width ? gate_up_columns : width) * sizeof(float);
    size_t lo = 0, hi = capacity;
    if (hi > limit / activation_row) hi = limit / activation_row;
    if (hi > limit / output_row) hi = limit / output_row;
    // Both buffers are charged in whole pages. Find the largest slice without reserving more than the block needs.
    while (lo < hi) {
        const size_t rows = lo + (hi - lo + 1) / 2;
        struct metal_workspace attempt = plan;
        if (metal_reserve(&attempt, rows, activation_row, NULL) && metal_reserve(&attempt, rows, output_row, NULL)) lo = rows;
        else hi = rows - 1;
    }
    if (lo < 2 || !metal_reserve(&plan, lo, activation_row, &activation)
        || !metal_reserve(&plan, lo, output_row, &output)) return 0;
    id<MTLComputePipelineState> project = pipeline(library, @"affine_expert_project");
    if (!project || !project.threadExecutionWidth || project.maxTotalThreadsPerThreadgroup < project.threadExecutionWidth)
        return 0;
    const char *batch = getenv("MODEL_METAL_BATCH");
    expert_batching = (!batch || strcmp(batch, "0")) && packed <= limit / 2 && packed <= budget - plan.used;
    id<MTLBuffer> weights = [device newBufferWithLength:expert_batching ? 2 * packed : packed options:MTLResourceStorageModeShared];
    if (!weights && expert_batching) {
        expert_batching = false;
        weights = [device newBufferWithLength:packed options:MTLResourceStorageModeShared];
    }
    id<MTLBuffer> input = [device newBufferWithLength:activation options:MTLResourceStorageModeShared];
    id<MTLBuffer> result = [device newBufferWithLength:output options:MTLResourceStorageModeShared];
    if (!weights || !input || !result) return 0;
    expert_project = project, expert_packed = weights, expert_activation = input, expert_output = result, expert_capacity = (unsigned)lo;
    expert_project_pair = nil;
    if ([library.functionNames containsObject:@"affine_expert_project_pair"]) {
        id<MTLComputePipelineState> pair = pipeline(library, @"affine_expert_project_pair");
        if (pair.threadExecutionWidth && pair.maxTotalThreadsPerThreadgroup >= pair.threadExecutionWidth) expert_project_pair = pair;
    }
    return weights.length + activation + output;
}

unsigned gpu_hybrid_expert_capacity(void)
{
    return hybrid_failed ? 0 : expert_capacity;
}

bool gpu_hybrid_expert_batching(void) { return expert_batching; }

struct expert_staging {
    size_t input, packed, output, activation_bytes;
    size_t offset[4], bytes[4];
    unsigned results;
};

static bool metal_encode_expert(id<MTLComputeCommandEncoder> encoder, struct expert_staging *stage,
                                const struct gpu_expert_input *input, const struct gpu_expert_matrix *matrix, unsigned count)
{
    const unsigned T = input->tokens, cols = input->cols, groups = cols / 64;
    if (!count || count > 2 || !T || T > gpu_hybrid_expert_capacity() || !cols || cols % 64
        || cols > input->stride || groups > input->stat_stride || !input->q || !input->scale || !input->sum || !input->rest
        || (input->residual && !input->r))
        return false;
    const size_t plane = (size_t)T * cols, meta = 2 * plane;
    const size_t bytes = meta + (size_t)T * groups * sizeof(struct metal_expert_stats);
    if (bytes > expert_activation.length - stage->input) return false;
    size_t wi[2], yi[2], wb[2], yb[2], packed = stage->packed, output = stage->output;
    for (unsigned i = 0; i < count; ++i) {
        const unsigned rows = matrix[i].rows, bits = matrix[i].bits;
        if (!matrix[i].packed || !matrix[i].out || !rows || rows % 4 || bits < 2 || bits > 4) return false;
        wi[i] = packed, yi[i] = output;
        wb[i] = expert_matrix_size(rows, cols, bits), yb[i] = (size_t)T * rows * sizeof(float);
        const size_t aligned = (wb[i] + 15) & ~(size_t)15;
        if (aligned > expert_packed.length - packed || yb[i] > expert_output.length - output) return false;
        packed += aligned, output += yb[i];
    }

    unsigned char *target = (unsigned char *)expert_activation.contents + stage->input;
    struct metal_expert_stats *stats = (void *)(target + meta);
    for (unsigned t = 0; t < T; ++t) {
        const unsigned from = input->select ? input->select[t] : t;
        if (from >= input->rows) return false;
        const size_t row = (size_t)from * input->stride, group = (size_t)from * input->stat_stride;
        memcpy(target + (size_t)t * cols, input->q + row, cols);
        if (input->residual) memcpy(target + plane + (size_t)t * cols, input->r + row, cols);
        for (unsigned g = 0; g < groups; ++g)
            stats[(size_t)t * groups + g] = (struct metal_expert_stats){input->scale[group + g], input->sum[group + g],
                                                                      input->rest[group + g]};
    }
    unsigned char *weights = expert_packed.contents;
    for (unsigned i = 0; i < count; ++i) memcpy(weights + wi[i], matrix[i].packed, wb[i]);

    const bool paired = T > 1 && expert_project_pair;
    id<MTLComputePipelineState> project = paired ? expert_project_pair : expert_project;
    [encoder setComputePipelineState:project];
    [encoder setBuffer:expert_activation offset:stage->input atIndex:1];
    [encoder setBuffer:expert_activation offset:stage->input + (input->residual ? plane : 0) atIndex:2];
    [encoder setBuffer:expert_activation offset:stage->input + meta atIndex:3];
    const NSUInteger threads = project.threadExecutionWidth;
    for (unsigned i = 0; i < count; ++i) {
        const struct metal_expert_args args = {matrix[i].rows, cols, T, matrix[i].bits, input->residual, input->centered};
        [encoder setBuffer:expert_packed offset:wi[i] atIndex:0];
        [encoder setBuffer:expert_output offset:yi[i] atIndex:4];
        [encoder setBytes:&args length:sizeof(args) atIndex:5];
        [encoder dispatchThreadgroups:MTLSizeMake((args.rows + threads - 1) / threads, paired ? (T + 1) / 2 : T, 1)
                threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    }
    for (unsigned i = 0; i < count; ++i) {
        stage->offset[stage->results] = yi[i];
        stage->bytes[stage->results++] = yb[i];
    }
    stage->input += bytes;
    stage->packed = packed;
    stage->output = output;
    stage->activation_bytes += plane * (1 + input->residual) + (size_t)T * groups * sizeof(*stats);
    return true;
}

bool gpu_hybrid_expert_groups(const struct gpu_expert_input *inputs, const struct gpu_expert_matrix *matrices,
                              unsigned count, unsigned groups)
{
    ++hybrid_metrics.rejected[M_EXPERT];
    if (!groups || groups > 2 || !inputs || !matrices) return false;
    @autoreleasepool {
        struct metal_pass pass = {0};
        struct expert_staging stage = {0};
        id<MTLComputeCommandEncoder> encoder = metal_pass_begin(&pass, queue);
        if (!encoder) return false;
        for (unsigned g = 0; g < groups; ++g)
            if (!metal_encode_expert(encoder, &stage, inputs + g, matrices + count * g, count)) {
                metal_pass_cancel(&pass);
                return false;
            }
        if (!hybrid_finish(&pass, M_EXPERT, stage.results)) return false;
        hybrid_metrics.weight_stage += stage.packed;
        hybrid_metrics.activation_stage += stage.activation_bytes;
        if (count == 2)
            for (unsigned g = 0; g < groups; ++g) hybrid_metrics.expert_rows += inputs[g].tokens;
        const unsigned char *rows = expert_output.contents;
        for (unsigned i = 0; i < stage.results; ++i) memcpy(matrices[i].out, rows + stage.offset[i], stage.bytes[i]);
        return true;
    }
}

bool gpu_hybrid_expert_project(const struct gpu_expert_input *input, const struct gpu_expert_matrix *matrix, unsigned count)
{
    return gpu_hybrid_expert_groups(input, matrix, count, 1);
}

enum { BATCH_REGIONS = 8 };
static struct metal_batch_kernels batch_kernels;
static struct gpu_batch_config batch_config;
static id<MTLBuffer> batch_stage, batch_scratch;
static struct { id<MTLBuffer> buffer; uintptr_t start, end; } batch_region[BATCH_REGIONS];

size_t gpu_batch_open(const struct gpu_batch_config *c, size_t budget)
{
    const size_t scratch = c->routes > METAL_BATCH_ROUTES ? 0
                         : metal_batch_experts_scratch(c->width, c->hidden, METAL_BATCH_TOKENS, METAL_BATCH_TOKENS * c->routes);
    if (!scratch || hybrid_failed || !c->width_signs || !c->hidden_signs || !(c->gate_cap >= 0 && c->up_cap >= 0)
        || (c->gate_cap > 0) != (c->up_cap > 0)) return 0;
    @autoreleasepool {
        id<MTLLibrary> library = open_library();
        if (!library) return 0;
        // Shared stage: input, output, then the signs.
        const size_t rows = (size_t)2 * METAL_BATCH_TOKENS * c->width * sizeof(float);
        struct metal_workspace plan = {vm_page_size, device.maxBufferLength, budget, 0, false};
        size_t stage_bytes, scratch_bytes;
        struct metal_batch_kernels kernels = {0};
        if (!metal_reserve(&plan, 1, rows + c->width + c->hidden, &stage_bytes) || !metal_reserve(&plan, 1, scratch, &scratch_bytes)
            || !metal_batch_open(&kernels, ^(NSString *name) { return pipeline(library, name); })) return 0;
        id<MTLBuffer> staging = [device newBufferWithLength:stage_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> workspace = private_buffer(scratch_bytes);
        if (!queue) queue = [device newCommandQueue];
        if (!staging || !workspace || !queue) return 0;
        memcpy((unsigned char *)staging.contents + rows, c->width_signs, c->width);
        memcpy((unsigned char *)staging.contents + rows + c->width, c->hidden_signs, c->hidden);
        batch_kernels = kernels, batch_stage = staging, batch_scratch = workspace, batch_config = *c;
        return plan.used;
    }
}

void gpu_batch_softcap(float gate_cap, float up_cap) { batch_config.gate_cap = gate_cap, batch_config.up_cap = up_cap; }

// A contiguous readable range. Unlike borrow() it may cross VM entries: the kernel splits a large anonymous arena.
static bool batch_readable(uintptr_t base, size_t length)
{
    for (mach_vm_address_t next = base; next < base + length;) {
        mach_vm_address_t region = next;
        mach_vm_size_t extent = 0;
        vm_region_basic_info_data_64_t info;
        mach_msg_type_number_t count = VM_REGION_BASIC_INFO_COUNT_64;
        mach_port_t object = MACH_PORT_NULL;
        const kern_return_t result = mach_vm_region(mach_task_self(), &region, &extent, VM_REGION_BASIC_INFO_64,
                                                     (vm_region_info_t)&info, &count, &object);
        if (object != MACH_PORT_NULL) mach_port_deallocate(mach_task_self(), object);
        if (result != KERN_SUCCESS || region > next || !(info.protection & VM_PROT_READ)) return false;
        next = region + extent;
    }
    return true;
}

bool gpu_batch_bind(const void *bytes, size_t length)
{
    if (!bytes) {
        for (unsigned i = 0; i < BATCH_REGIONS; ++i) batch_region[i].buffer = nil, batch_region[i].start = batch_region[i].end = 0;
        return true;
    }
    const uintptr_t start = (uintptr_t)bytes;
    const uintptr_t base = start & ~(uintptr_t)(vm_page_size - 1), offset = start - base;
    size_t rounded;
    if (!batch_stage || !length || length > SIZE_MAX - offset || !metal_round(length + offset, vm_page_size, &rounded)
        || rounded > device.maxBufferLength || rounded > UINTPTR_MAX - base || !batch_readable(base, rounded)) return false;
    for (unsigned i = 0; i < BATCH_REGIONS; ++i)
        if (!batch_region[i].buffer) {
            id<MTLBuffer> buffer = [device newBufferWithBytesNoCopy:(void *)base length:rounded
                                                          options:MTLResourceStorageModeShared deallocator:nil];
            if (!buffer) return false;
            batch_region[i].buffer = buffer;
            batch_region[i].start = start;
            batch_region[i].end = start + length;
            return true;
        }
    return false;
}

static struct metal_loop_view batch_view(const unsigned char *p, size_t size)
{
    const uintptr_t addr = (uintptr_t)p;
    if (!p || !size || addr > UINTPTR_MAX - size) return (struct metal_loop_view){nil, 0};
    for (unsigned i = 0; i < BATCH_REGIONS && batch_region[i].buffer; ++i) {
        if (addr >= batch_region[i].start && addr + size <= batch_region[i].end)
            return (struct metal_loop_view){batch_region[i].buffer, addr - (uintptr_t)batch_region[i].buffer.contents};
    }
    return (struct metal_loop_view){nil, 0};
}

static size_t batch_expert_bytes(unsigned rows, unsigned cols, unsigned bits)
{
    return bits < 2 || bits > 4 || !rows || !cols || cols % 64 ? 0 : expert_matrix_size(rows, cols, bits);
}

bool gpu_batch_experts(const struct gpu_batch_expert *experts, unsigned count, unsigned tokens, const float *x, float *out)
{
    ++hybrid_metrics.rejected[M_EXPERT];
    const struct gpu_batch_config *c = &batch_config;
    if (hybrid_failed || !batch_stage || !tokens || tokens > METAL_BATCH_TOKENS || !count || count > tokens * c->routes) return false;
    @autoreleasepool {
        struct metal_batch_expert list[METAL_BATCH_TOKENS * METAL_BATCH_ROUTES];
        unsigned routed = 0;
        for (unsigned i = 0; i < count; ++i) {
            const struct gpu_batch_expert *r = experts + i;
            if (!r) return false;
            list[i] = (struct metal_batch_expert){
                batch_view(r->gate, batch_expert_bytes(c->hidden, c->width, r->gate_bits)),
                batch_view(r->up, batch_expert_bytes(c->hidden, c->width, r->up_bits)),
                batch_view(r->down, batch_expert_bytes(c->width, c->hidden, r->down_bits)),
                r};
            routed += r->tokens;
        }
        const size_t plane = (size_t)METAL_BATCH_TOKENS * c->width * sizeof(float), row = (size_t)tokens * c->width * sizeof(float);
        const struct metal_batch_layer layer = {
            c->width, c->hidden, tokens, count, c->gate_cap, c->up_cap, {batch_stage, 0}, {batch_stage, plane},
            {batch_stage, 2 * plane}, {batch_stage, 2 * plane + c->width}, {batch_scratch, 0}, list};
        memcpy(batch_stage.contents, x, row);
        struct metal_pass pass = {0};
        id<MTLComputeCommandEncoder> encoder = metal_pass_begin(&pass, queue);
        if (!encoder) return false;
        if (!metal_batch_experts(encoder, &batch_kernels, &layer)) {
            metal_pass_cancel(&pass);
            return false;
        }
        if (!hybrid_finish(&pass, M_EXPERT, 3 * count + 3)) return false;
        hybrid_metrics.activation_stage += row;
        hybrid_metrics.expert_rows += routed;
        memcpy(out, (unsigned char *)batch_stage.contents + plane, row);
        return true;
    }
}
