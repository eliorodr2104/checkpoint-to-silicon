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
    const size_t packed = ((gate_up > down ? gate_up : down) + page - 1) & ~(page - 1);
    if (packed > limit || packed > budget) return 0;
    const size_t activation_row = 2 * (size_t)dim + (size_t)(dim / 64) * sizeof(struct metal_expert_stats);
    const size_t gate_up_columns = 2 * (size_t)hidden;
    const size_t output_row = (gate_up_columns > width ? gate_up_columns : width) * sizeof(float);
    size_t lo = 0, hi = capacity;
    if (hi > limit / activation_row) hi = limit / activation_row;
    if (hi > limit / output_row) hi = limit / output_row;
    // Both buffers are charged in whole pages. Find the largest slice without reserving more than the block needs.
    while (lo < hi) {
        const size_t rows = lo + (hi - lo + 1) / 2;
        const size_t activation = (rows * activation_row + page - 1) & ~(page - 1);
        const size_t output = (rows * output_row + page - 1) & ~(page - 1);
        if (activation <= budget - packed && output <= budget - packed - activation) lo = rows;
        else hi = rows - 1;
    }
    if (lo < 2) return 0;
    const size_t activation = (lo * activation_row + page - 1) & ~(page - 1);
    const size_t output = (lo * output_row + page - 1) & ~(page - 1);
    id<MTLComputePipelineState> project = pipeline(library, @"affine_expert_project");
    if (!project || !project.threadExecutionWidth || project.maxTotalThreadsPerThreadgroup < project.threadExecutionWidth)
        return 0;
    const char *batch = getenv("MODEL_METAL_BATCH");
    expert_batching = (!batch || strcmp(batch, "0")) && packed <= limit / 2 && packed <= (budget - activation - output) / 2;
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
