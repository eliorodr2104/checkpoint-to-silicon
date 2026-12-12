// Host side of the GPU prefill: one command buffer runs every layer on up to CAPACITY tokens.
#import <Metal/Metal.h>
#include <mach/mach.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "metal.h"
#include "metal_loop.m"
#include "metal_pipeline.h"

extern const unsigned char metallib_start[] __asm("section$start$__TEXT$__metallib");
extern const unsigned char metallib_end[] __asm("section$end$__TEXT$__metallib");

#define CAPACITY 512u
#define SPLITS 4u          // split-K partitions
#define SPLIT_TOKENS 128u  // longest padded pass that may split
#define NO_BIAS 0xffffffffu

struct matmul_args { uint32_t offset, rows, cols, split; };
struct prepare_args { uint32_t n, mode, gains, block, add; };
struct rope_args { uint32_t bias_q, bias_k, bias_v, position; float gain; };
static float rope_gain = 1;
struct attend_args { uint32_t position, tokens; };

static struct gpu_model model;
static struct gpu_hybrid_metrics hybrid_metrics;
static const char *open_failure;
const char *gpu_open_failure(void) { return open_failure; }

static bool complete(id<MTLCommandBuffer> command)
{
    uint64_t start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    [command waitUntilCompleted];
    hybrid_metrics.wait_ms += (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start) * 1e-6;
    if (command.status != MTLCommandBufferStatusCompleted) {
        hybrid_metrics.failure = "command";
        return false;
    }
    ++hybrid_metrics.commands;
    if (command.GPUStartTime > 0 && command.GPUEndTime >= command.GPUStartTime)
        hybrid_metrics.device_ms += 1e3 * (command.GPUEndTime - command.GPUStartTime);
    return true;
}
static size_t delta;  // the weights buffer starts at the page below the section
static id<MTLDevice> device;
static id<MTLBinaryArchive> archive;
static id<MTLCommandQueue> queue;
// matmul tiles, rows x tokens per threadgroup
#define TILES 5
static const unsigned tile_rows[TILES] = {64, 64, 64, 32, 32}, tile_tokens[TILES] = {64, 32, 16, 32, 16};
static id<MTLComputePipelineState> matmul[9][TILES], matvec[9], prepare, rope, attend, reduce, add;
static int forced_tile = -1;  // MODEL_GPU_TILE=RxT: one tile for every product, to measure it
static id<MTLBuffer> parts, weights, signs_width, signs_hidden, frequency, x, xh, qf, kf, vf, q, mixed, y, gate, up;
static id<MTLCommandBuffer> buffer;  // the pass being encoded
static id<MTLComputeCommandEncoder> e;

// MODEL_PROFILE=1: every dispatch runs in its own serial encoder with GPU timestamps at its start and end (Apple GPUs
// sample only at encoder boundaries), and gpu_forward prints the GPU time per kernel on stderr. Serial encoders lose the
// overlap of q/k/v and of gate/up, so the sum is a little above a normal pass.
enum kind { Q, K, V, O, GATE, UP, DOWN, PREPARE, ROPE, ATTEND, ADD, KINDS };
static const char *const kind_name[KINDS] = {"matmul q", "matmul k", "matmul v", "matmul o", "matmul gate", "matmul up",
                                             "matmul down", "prepare", "rope", "attend", "add"};
static id<MTLCounterSampleBuffer> samples;
static unsigned char *stage_kind;  // kind of each dispatch of the current command buffer
static unsigned stages;
static double kind_ms[KINDS], span_ms;
static unsigned kind_count[KINDS];

static void profile_open(unsigned layers)
{
    const char *wanted = getenv("MODEL_PROFILE") ? getenv("MODEL_PROFILE") : getenv("QWEN_PROFILE");
    if (!wanted || ![device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) return;
    for (id<MTLCounterSet> set in device.counterSets)
        if ([set.name isEqualToString:MTLCommonCounterSetTimestamp]) {
            MTLCounterSampleBufferDescriptor *d = [MTLCounterSampleBufferDescriptor new];
            d.counterSet = set;
            d.storageMode = MTLStorageModeShared;
            d.sampleCount = 2 * (14 * layers + 1);  // 13 dispatches per layer, + reduce of a split down
            NSError *error = nil;
            samples = [device newCounterSampleBufferWithDescriptor:d error:&error];
            if (!samples) fprintf(stderr, "metal: no counter samples: %s\n", error.localizedDescription.UTF8String);
            stage_kind = malloc(14 * layers + 1);
        }
}

// The encoder for the next dispatch: the pass's concurrent one, or a new timed one when profiling.
static void stage(enum kind kind)
{
    ++hybrid_metrics.dispatch[M_Q + kind];
    if (!samples) return;
    [e endEncoding];
    MTLComputePassDescriptor *d = [MTLComputePassDescriptor computePassDescriptor];
    d.sampleBufferAttachments[0].sampleBuffer = samples;
    d.sampleBufferAttachments[0].startOfEncoderSampleIndex = 2 * stages;
    d.sampleBufferAttachments[0].endOfEncoderSampleIndex = 2 * stages + 1;
    stage_kind[stages++] = kind;
    e = [buffer computeCommandEncoderWithDescriptor:d];
}

// Adds the timestamps of a finished command buffer; GPU ticks to ns from two CPU (ns) / GPU timestamp pairs around it.
static void profile_collect(MTLTimestamp cpu0, MTLTimestamp gpu0)
{
    MTLTimestamp cpu1, gpu1;
    [device sampleTimestamps:&cpu1 gpuTimestamp:&gpu1];
    const double ms = (double)(cpu1 - cpu0) / (double)(gpu1 - gpu0) * 1e-6;
    NSData *data = [samples resolveCounterRange:NSMakeRange(0, 2 * stages)];
    const MTLCounterResultTimestamp *t = data.bytes;
    uint64_t first = UINT64_MAX, last = 0;
    for (unsigned i = 0; i < stages; ++i) {
        const uint64_t start = t[2 * i].timestamp, end = t[2 * i + 1].timestamp;
        if (start == MTLCounterErrorValue || end == MTLCounterErrorValue || end < start) continue;
        kind_ms[stage_kind[i]] += (double)(end - start) * ms, kind_count[stage_kind[i]] += 1;
        first = start < first ? start : first, last = end > last ? end : last;
    }
    if (last > first) span_ms += (double)(last - first) * ms;
    stages = 0;
}

static void profile_report(unsigned tokens)
{
    double total = 0;
    for (unsigned k = 0; k < KINDS; ++k) total += kind_ms[k];
    fprintf(stderr, "gpu profile, %u tokens: %.2f ms in kernels, %.2f ms from first start to last end\n", tokens, total, span_ms);
    for (unsigned k = 0; k < KINDS; ++k)
        if (kind_count[k])
            fprintf(stderr, "  %-12s %4u  %8.3f ms  %5.1f%%\n", kind_name[k], kind_count[k], kind_ms[k], 100 * kind_ms[k] / total);
    memset(kind_ms, 0, sizeof(kind_ms)), memset(kind_count, 0, sizeof(kind_count)), span_ms = 0;
}

static id<MTLComputePipelineState> pipeline(id<MTLLibrary> library, NSString *name)
{
    NSError *error = nil;
    id<MTLFunction> function = [library newFunctionWithName:name];
#if MODELC_METAL_ARCHIVE
    const MTLPipelineOption options = MTLPipelineOptionFailOnBinaryArchiveMiss;
#else
    const MTLPipelineOption options = MTLPipelineOptionNone;
#endif
    id<MTLComputePipelineState> state = function ? metal_pipeline(device, function, archive, options, &error) : nil;
    if (!state) open_failure = "pipeline";
    if (!state) fprintf(stderr, "metal: no pipeline for %s: %s\n", name.UTF8String, error ? error.localizedDescription.UTF8String : "no such function");
    return state;
}

static id<MTLBuffer> private_buffer(size_t bytes, void (*reserve)(size_t))
{
    reserve(bytes);
    return [device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
}

static id<MTLLibrary> open_library(void)
{
    device = MTLCreateSystemDefaultDevice();
    if (!device) { open_failure = "device"; return nil; }
    open_failure = "pipeline";
    NSError *error = nil;
    const size_t size = (size_t)(metallib_end - metallib_start);
    dispatch_data_t data = dispatch_data_create(metallib_start, size, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    id<MTLLibrary> library = [device newLibraryWithData:data error:&error];
    if (!library) fprintf(stderr, "metal library: %s\n", error.localizedDescription.UTF8String);
#if MODELC_METAL_ARCHIVE
    if (library && !(archive = metal_open_archive(device, metallib_start, size))) {
        open_failure = "archive";
        return nil;
    }
#endif
    return library;
}

static size_t metal_pages(size_t bytes)
{
    return (bytes + vm_page_size - 1) & ~((size_t)vm_page_size - 1);
}

bool gpu_open(const struct gpu_model *m, void (*reserve)(size_t), size_t budget)
{
    @autoreleasepool {
        const unsigned largest = m->hidden > m->width ? m->hidden : m->width, head_width = m->width / m->heads;
        const size_t rope_bytes = head_width / 2 * sizeof(float), half_rows = CAPACITY * largest * 2;
        const size_t width_rows = CAPACITY * m->width * sizeof(float), kv_rows = CAPACITY * m->kv * sizeof(float);
        const size_t hidden_rows = CAPACITY * m->hidden * sizeof(float), split_rows = SPLITS * SPLIT_TOKENS * largest * sizeof(float);
        if (budget != SIZE_MAX) {
            const size_t allocations[] = {m->width, m->hidden, rope_bytes, width_rows, half_rows, width_rows, kv_rows, kv_rows,
                                          width_rows, width_rows, width_rows, hidden_rows, hidden_rows, split_rows};
            for (unsigned i = 0; i < sizeof(allocations) / sizeof(*allocations); ++i) {
                const size_t bytes = metal_pages(allocations[i]);
                if (bytes > budget) {
                    fputs("adaptive prefill: Metal buffers exceed the available memory budget\n", stderr);
                    return false;
                }
                budget -= bytes;
            }
        }
        model = *m;
        id<MTLLibrary> library = open_library();
        if (!library) return false;
        // MODEL_GPU_GROUPS, MODEL_GPU_SHORT, MODEL_GPU_SPLIT and MODEL_GPU_STAGING override the tile thresholds and
        // variants of schedule.h, for the tuner.
        if (getenv("MODEL_GPU_GROUPS")) model.groups = (unsigned)atoi(getenv("MODEL_GPU_GROUPS"));
        if (getenv("MODEL_GPU_SHORT")) model.short_tokens = (unsigned)atoi(getenv("MODEL_GPU_SHORT"));
        if (getenv("MODEL_GPU_SPLIT")) model.split = (unsigned)atoi(getenv("MODEL_GPU_SPLIT"));
        if (getenv("MODEL_GPU_STAGING")) model.staging = (unsigned)atoi(getenv("MODEL_GPU_STAGING"));
        static const char *const staging[3] = {"", "_s", "_sd"};  // prefill.metal: matmul staging variants
        if (model.staging > 2) model.staging = 0;
        static const unsigned widths[] = {2, 3, 4, 5, 6, 8};
        for (unsigned i = 0; i < 6; ++i) {
            if (!(matvec[widths[i]] = pipeline(library, [NSString stringWithFormat:@"matvec%u", widths[i]]))) return false;
            for (unsigned j = 0; j < TILES; ++j)
                if (!(matmul[widths[i]][j] = pipeline(library, [NSString stringWithFormat:@"matmul%u_%ux%u%s", widths[i], tile_rows[j],
                                                                                          tile_tokens[j], staging[model.staging]])))
                    return false;
        }
        const char *forced = getenv("MODEL_GPU_TILE");
        for (unsigned j = 0; forced && j < TILES; ++j)
            if (!strcmp(forced, [NSString stringWithFormat:@"%ux%u", tile_rows[j], tile_tokens[j]].UTF8String)) forced_tile = j;
        if (!(prepare = pipeline(library, @"prepare")) || !(rope = pipeline(library, @"rope")) ||
            !(attend = pipeline(library, @"attend")) || !(reduce = pipeline(library, @"reduce")) || !(add = pipeline(library, @"add")))
            return false;
        queue = [device newCommandQueue];
        const uintptr_t start = (uintptr_t)m->weights, base = start & ~(uintptr_t)(vm_page_size - 1);
        delta = start - base;
        weights = [device newBufferWithBytesNoCopy:(void *)base length:(delta + m->bytes + vm_page_size - 1) & ~(vm_page_size - 1)
                                           options:MTLResourceStorageModeShared deallocator:nil];
        if (!weights) {  // not mappable: one copy
            if (metal_pages(m->bytes) > budget) {
                fputs("adaptive prefill: a Metal weight copy would exceed the available memory budget\n", stderr);
                return false;
            }
            reserve(m->bytes);
            delta = 0;
            weights = [device newBufferWithBytes:m->weights length:m->bytes options:MTLResourceStorageModeShared];
        }
        reserve(m->width), reserve(m->hidden), reserve(rope_bytes);
        signs_width = [device newBufferWithBytes:m->signs_width length:m->width options:MTLResourceStorageModeShared];
        signs_hidden = [device newBufferWithBytes:m->signs_hidden length:m->hidden options:MTLResourceStorageModeShared];
        frequency = [device newBufferWithBytes:m->frequency length:rope_bytes
                                       options:MTLResourceStorageModeShared];
        reserve(width_rows);
        x = [device newBufferWithLength:width_rows options:MTLResourceStorageModeShared];
        xh = private_buffer(half_rows, reserve);
        qf = private_buffer(width_rows, reserve);
        kf = private_buffer(kv_rows, reserve);
        vf = private_buffer(kv_rows, reserve);
        q = private_buffer(width_rows, reserve);
        mixed = private_buffer(width_rows, reserve);
        y = private_buffer(width_rows, reserve);
        gate = private_buffer(hidden_rows, reserve);
        up = private_buffer(hidden_rows, reserve);
        parts = private_buffer(split_rows, reserve);
        if (!(parts && weights && x && xh && qf && kf && vf && q && mixed && y && gate && up)) return false;
        profile_open(m->layers);
        // Mapping the weights for the GPU takes ~30 ms: start it now, without waiting, ahead of the first prefill.
        id<MTLCommandBuffer> buffer = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [buffer computeCommandEncoder];
        [e useResource:weights usage:MTLResourceUsageRead];
        [e setComputePipelineState:add];
        [e setBuffer:y offset:0 atIndex:0];
        [e setBuffer:y offset:0 atIndex:1];
        [e dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [e endEncoding];
        [buffer commit];
        return true;
    }
}

// Staging lives in shared buffers so the CPU uses the same carry and state as it does without Metal.
// The message's output replaces its staged hidden row only after the command completes successfully.
enum { HYBRID_QUERIES = 3 };
static unsigned hybrid_width, hybrid_capacity;
static size_t hybrid_weight_bytes;
static bool hybrid_failed;

static id<MTLBuffer> hybrid_sources, hybrid_rows, hybrid_scratch;
static id<MTLComputePipelineState> hybrid_residual, hybrid_norm, hybrid_project, hybrid_mix, hybrid_conv, hybrid_attention;
static id<MTLComputePipelineState> hybrid_ordered_project, hybrid_qk;

static bool hybrid_wait(id<MTLCommandBuffer> command, enum metal_op op, unsigned dispatches);
#include "metal_experts.m"

size_t gpu_hybrid_open(const struct gpu_hybrid_config *config)
{
    const size_t page = vm_page_size, row = (size_t)config->width * config->capacity * sizeof(float);
    const bool stage_sources = config->residual || config->message || config->message_full || config->convolution
                             || config->attention || config->attention_full;
    const bool shared = stage_sources || config->bf16;
    const size_t sources = stage_sources ? (METAL_RESIDUAL_SOURCES * row + page - 1) & ~(page - 1) : 0;
    const size_t rows = shared ? (HYBRID_QUERIES * row + page - 1) & ~(page - 1) : 0;
    const size_t scratch = config->message_full ? (6 * row + page - 1) & ~(page - 1) : 0;
    const size_t reserved = sources + rows + scratch;
    open_failure = "budget";
    if (!row || reserved > config->budget) return 0;
    @autoreleasepool {
        id<MTLLibrary> library = open_library();
        if (!library) return 0;
        id<MTLComputePipelineState> residual = config->message_full || config->residual ? pipeline(library, @"block_residual_read") : nil;
        id<MTLComputePipelineState> norm = config->message_full ? pipeline(library, @"rms_norm_pair_f32") : nil;
        id<MTLComputePipelineState> proj = config->message_full ? pipeline(library, @"bf16_project_f32") : nil;
        id<MTLComputePipelineState> ordered = config->bf16 || config->message ? pipeline(library, @"bf16_project_ordered_f32") : nil;
        id<MTLComputePipelineState> mix = config->message_full ? pipeline(library, @"message_mix_f32") : nil;
        id<MTLComputePipelineState> conv = config->convolution ? pipeline(library, @"depthwise_conv_f32") : nil;
        id<MTLComputePipelineState> attention = config->attention_full ? pipeline(library, @"attention_fp16") : nil;
        id<MTLComputePipelineState> qk = config->attention ? pipeline(library, @"attention_qk_ordered") : nil;
        if ((config->residual && !supports_group(residual)) || ((config->bf16 || config->message) && !supports_group(ordered))
            || (config->message_full && (!supports_group(residual) || !supports_group(norm) || !supports_group(proj) || !supports_group(mix)))
            || (config->convolution && !supports_group(conv)) || (config->attention && !supports_group(qk))
            || (config->attention_full && !supports_group(attention))) return 0;

        open_failure = "allocation";
        const uintptr_t start = (uintptr_t)config->weights, base = start & ~(uintptr_t)(page - 1);
        const size_t offset = start - base;
        id<MTLBuffer> payload = shared ? [device newBufferWithBytesNoCopy:(void *)base
                                              length:(config->weight_bytes + offset + page - 1) & ~(page - 1)
                                              options:MTLResourceStorageModeShared deallocator:nil] : nil;
        if (shared && !payload) return 0;
        id<MTLCommandQueue> command_queue = [device newCommandQueue];
        id<MTLBuffer> input = sources ? [device newBufferWithLength:sources options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> output = rows ? [device newBufferWithLength:rows options:MTLResourceStorageModeShared] : nil;
        id<MTLBuffer> workspace = scratch ? [device newBufferWithLength:scratch options:MTLResourceStorageModePrivate] : nil;
        if (!command_queue || (sources && !input) || (rows && !output) || (scratch && !workspace)) return 0;
        const size_t expert_budget = config->budget - reserved;
        const size_t experts = config->experts && expert_budget > config->expert_headroom
                             ? gpu_hybrid_experts_open(library, config->width, config->hidden, config->expert_capacity,
                                                       expert_budget - config->expert_headroom) : 0;
        if (!reserved && !experts) return 0;
        queue = command_queue, weights = payload, delta = offset;
        hybrid_sources = input, hybrid_rows = output, hybrid_scratch = workspace;
        hybrid_residual = residual, hybrid_norm = norm, hybrid_project = proj, hybrid_mix = mix, hybrid_conv = conv;
        hybrid_attention = attention;
        hybrid_qk = qk;
        hybrid_ordered_project = ordered;
        hybrid_width = config->width, hybrid_capacity = config->capacity, hybrid_weight_bytes = config->weight_bytes;
        return reserved + experts;
    }
}

static bool hybrid_weight_fits(size_t at, size_t size)
{
    return at % sizeof(float) == 0 && at <= hybrid_weight_bytes && size <= hybrid_weight_bytes - at;
}

static size_t hybrid_stage(const float *const *sources, unsigned count, unsigned T)
{
    if (hybrid_failed || T < 2 || T > hybrid_capacity || !count || count > METAL_RESIDUAL_SOURCES) return 0;
    const size_t row = (size_t)T * hybrid_width * sizeof(float);
    unsigned char *target = hybrid_sources.contents;
    for (unsigned i = 0; i < count; ++i) memcpy(target + i * row, sources[i], row);
    return row;
}

static bool hybrid_wait(id<MTLCommandBuffer> command, enum metal_op op, unsigned dispatches)
{
    [command commit];
    if (complete(command)) {
        // A request counts as rejected until its command completes successfully.
        --hybrid_metrics.rejected[op];
        hybrid_metrics.dispatch[op] += dispatches;
        return true;
    }
    hybrid_failed = true;
    NSError *error = command.error;
    fprintf(stderr, "metal: hybrid command failed, using the CPU: %s\n", error ? error.localizedDescription.UTF8String : "unknown error");
    return false;
}

struct gpu_hybrid_metrics gpu_hybrid_take_metrics(void)
{
    const struct gpu_hybrid_metrics metrics = hybrid_metrics;
    hybrid_metrics = (struct gpu_hybrid_metrics){0};
    return metrics;
}

bool gpu_hybrid_residual(const float *const *sources, unsigned count, size_t queries, unsigned query_count,
                         unsigned T, float *const *out)
{
    ++hybrid_metrics.rejected[M_RESIDUAL];
    if (!query_count || query_count > HYBRID_QUERIES || !hybrid_weight_fits(queries, (size_t)query_count * hybrid_width * sizeof(float))) return false;
    const size_t row = hybrid_stage(sources, count, T);
    if (!row) return false;
    @autoreleasepool {
        id<MTLCommandBuffer> command = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!encoder) return false;
        const struct metal_residual_args args = {hybrid_width, T, count, 1e-6f};
        [encoder setComputePipelineState:hybrid_residual];
        [encoder setBuffer:hybrid_sources offset:0 atIndex:0];
        [encoder setBuffer:weights offset:delta + queries atIndex:1];
        [encoder setBuffer:hybrid_rows offset:0 atIndex:2];
        [encoder setBytes:&args length:sizeof(args) atIndex:3];
        [encoder dispatchThreadgroups:MTLSizeMake(T, query_count, 1) threadsPerThreadgroup:MTLSizeMake(METAL_OP_THREADS, 1, 1)];
        [encoder endEncoding];
        if (!hybrid_wait(command, M_RESIDUAL, 1)) return false;
        const unsigned char *rows = hybrid_rows.contents;
        for (unsigned i = 0; i < query_count; ++i) memcpy(out[i], rows + i * row, row);
        return true;
    }
}

bool gpu_hybrid_messages(const float *const *previous, unsigned sources, const struct gpu_message *message,
                         unsigned count, unsigned rank, float eps, unsigned T)
{
    ++hybrid_metrics.rejected[M_MESSAGE_FULL];
    if (!hybrid_scratch || !rank || rank > hybrid_width || !count || count > HYBRID_QUERIES) return false;
    const size_t projection = (size_t)rank * hybrid_width * sizeof(uint16_t);
    for (unsigned i = 0; i < count; ++i) {
        const struct gpu_message *m = message + i;
        if (!hybrid_weight_fits(m->query, hybrid_width * sizeof(float)) || !hybrid_weight_fits(m->down, 2 * projection)
            || !hybrid_weight_fits(m->forget, projection) || !hybrid_weight_fits(m->gain, projection)) return false;
    }
    const size_t row = hybrid_stage(previous, sources, T);
    if (!row) return false;
    @autoreleasepool {
        id<MTLCommandBuffer> command = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!encoder) return false;
        unsigned char *rows = hybrid_rows.contents;
        for (unsigned i = 0; i < count; ++i) memcpy(rows + i * row, message[i].hidden, row);
        const struct metal_loop_pipelines kernels = {hybrid_residual, hybrid_norm, hybrid_project, hybrid_mix};
        const struct metal_loop_shape shape = {hybrid_width, T, sources, rank, eps};
        bool encoded = true;
        for (unsigned i = 0; encoded && i < count; ++i) {
            const size_t slice = i * row;
            const struct gpu_message *m = message + i;
            const struct metal_loop_buffers buffers = {{hybrid_rows, slice}, {hybrid_sources, 0}, {hybrid_rows, slice}, weights,
                                                       hybrid_scratch, delta + m->query, delta + m->down, delta + m->forget, delta + m->gain};
            encoded = metal_loop_encode(encoder, &kernels, shape, &buffers);
        }
        [encoder endEncoding];
        if (!encoded || !hybrid_wait(command, M_MESSAGE_FULL, 6 * count)) return false;
        for (unsigned i = 0; i < count; ++i) memcpy(message[i].out, rows + i * row, row);
        return true;
    }
}

bool gpu_hybrid_conv(const float *input, const float *ring, unsigned ring_rows, size_t offset, const float *dynamic,
                     unsigned channels, unsigned head_width, unsigned taps, unsigned T, unsigned position, float *out)
{
    ++hybrid_metrics.rejected[M_CONV];
    if (hybrid_failed || !hybrid_conv || T < 2 || T > hybrid_capacity || !channels || !taps || taps > ring_rows
        || (dynamic && (!head_width || channels % head_width))) return false;
    const unsigned history = position < taps - 1 ? position : taps - 1;
    const size_t row = channels * sizeof(float), output_bytes = (size_t)T * row, dynamic_at = (T + history) * row;
    const size_t dynamic_bytes = dynamic ? (size_t)T * (channels / head_width) * taps * sizeof(float) : 0;
    if (!hybrid_weight_fits(offset, taps * row) || dynamic_at + dynamic_bytes > hybrid_sources.length
        || output_bytes > hybrid_rows.length) return false;
    @autoreleasepool {
        unsigned char *staging = hybrid_sources.contents;
        for (unsigned i = 0; i < history; ++i)
            memcpy(staging + i * row, ring + (size_t)((position - history + i) % ring_rows) * channels, row);
        memcpy(staging + history * row, input, output_bytes);
        if (dynamic) memcpy(staging + dynamic_at, dynamic, dynamic_bytes);
        id<MTLCommandBuffer> command = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        if (!encoder) return false;
        const struct metal_conv_args args = {channels, T, taps, history, dynamic ? head_width : 0,
                                             sqrtf((dynamic ? 2.0f : 1.0f) * taps + 1.0f)};
        [encoder setComputePipelineState:hybrid_conv];
        [encoder setBuffer:hybrid_sources offset:0 atIndex:0];
        [encoder setBuffer:weights offset:delta + offset atIndex:1];
        [encoder setBuffer:hybrid_sources offset:dynamic ? dynamic_at : 0 atIndex:2];
        [encoder setBuffer:hybrid_rows offset:0 atIndex:3];
        [encoder setBytes:&args length:sizeof(args) atIndex:4];
        [encoder dispatchThreads:MTLSizeMake((size_t)channels * T, 1, 1) threadsPerThreadgroup:MTLSizeMake(METAL_OP_THREADS, 1, 1)];
        [encoder endEncoding];
        if (!hybrid_wait(command, M_CONV, 1)) return false;
        memcpy(out, hybrid_rows.contents, output_bytes);
        return true;
    }
}

static void project_ordered(id<MTLComputeCommandEncoder> encoder, id<MTLBuffer> staging, size_t weight,
                             size_t input, size_t output, struct metal_bf16_ordered_args args)
{
    [encoder setBuffer:weights offset:delta + weight atIndex:0];
    [encoder setBuffer:staging offset:input atIndex:1];
    [encoder setBuffer:staging offset:output atIndex:2];
    [encoder setBytes:&args length:sizeof(args) atIndex:3];
    [encoder dispatchThreads:MTLSizeMake(args.rows, args.tokens, 1)
        threadsPerThreadgroup:MTLSizeMake(METAL_OP_SIMD_WIDTH, METAL_OP_SIMDGROUPS, 1)];
}

bool gpu_hybrid_message_linear(const float *input, size_t down, size_t forget, size_t gain, unsigned rank,
                               unsigned T, bool sme, float *f, float *g)
{
    ++hybrid_metrics.rejected[M_MESSAGE];
    const unsigned width = hybrid_width;
    if (hybrid_failed || !hybrid_ordered_project || T < 2 || T > hybrid_capacity || !rank || rank > width || rank % 8 || width % 8)
        return false;
    const size_t matrix = (size_t)width * rank * sizeof(uint16_t), row = (size_t)width * T * sizeof(float);
    const size_t middle = 2 * row;
    if (!hybrid_weight_fits(down, 2 * matrix) || !hybrid_weight_fits(forget, matrix) || !hybrid_weight_fits(gain, matrix)
        || middle + (size_t)T * rank * sizeof(float) > hybrid_sources.length)
        return false;
    @autoreleasepool {
        id<MTLCommandBuffer> command = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!encoder) return false;
        unsigned char *stage = hybrid_sources.contents;
        memcpy(stage, input, 2 * row);
        [encoder setComputePipelineState:hybrid_ordered_project];
        project_ordered(encoder, hybrid_sources, down, 0, middle, (struct metal_bf16_ordered_args){2 * width, rank, T, sme});
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        // The down rows are now separate. Forget and gain can replace the original inputs.
        const struct metal_bf16_ordered_args expand = {rank, width, T, sme};
        project_ordered(encoder, hybrid_sources, forget, middle, 0, expand);
        project_ordered(encoder, hybrid_sources, gain, middle, row, expand);
        [encoder endEncoding];
        if (!hybrid_wait(command, M_MESSAGE, 3)) return false;
        memcpy(f, stage, row);
        memcpy(g, stage + row, row);
        return true;
    }
}

bool gpu_hybrid_bf16(const float *input, unsigned cols, unsigned T, unsigned count, const size_t *offset,
                      const unsigned *rows, float *const *out, bool sme)
{
    ++hybrid_metrics.rejected[M_BF16];
    if (hybrid_failed || !hybrid_ordered_project || T < 2 || T > hybrid_capacity || !cols || cols % 8 || !count || count > 4)
        return false;
    const size_t input_bytes = (size_t)cols * T * sizeof(float);
    size_t offsets[4], bytes = input_bytes;
    for (unsigned i = 0; i < count; ++i) {
        if (!rows[i] || !hybrid_weight_fits(offset[i], (size_t)rows[i] * cols * sizeof(uint16_t))) return false;
        offsets[i] = bytes;
        bytes += (size_t)rows[i] * T * sizeof(float);
    }
    if (bytes > hybrid_rows.length) return false;
    @autoreleasepool {
        id<MTLCommandBuffer> command = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!encoder) return false;
        unsigned char *stage = hybrid_rows.contents;
        memcpy(stage, input, input_bytes);
        [encoder setComputePipelineState:hybrid_ordered_project];
        for (unsigned i = 0; i < count; ++i)
            project_ordered(encoder, hybrid_rows, offset[i], 0, offsets[i], (struct metal_bf16_ordered_args){cols, rows[i], T, sme});
        [encoder endEncoding];
        if (!hybrid_wait(command, M_BF16, count)) return false;
        for (unsigned i = 0; i < count; ++i) memcpy(out[i], stage + offsets[i], (size_t)rows[i] * T * sizeof(float));
        return true;
    }
}

static void stage_attention_rows(unsigned char *dst, const void *cache, size_t stride, unsigned first, unsigned count, unsigned slots)
{
    if (!slots) {
        memcpy(dst, (const unsigned char *)cache + first * stride, count * stride);
        return;
    }
    const unsigned row = first % slots, part = count < slots - row ? count : slots - row;
    memcpy(dst, (const unsigned char *)cache + row * stride, part * stride);
    if (part < count) memcpy(dst + part * stride, cache, (count - part) * stride);
}

static void stage_attention_cache(unsigned char *dst, const void *cache, const void *current,
                                   size_t stride, unsigned first, unsigned pos, unsigned T, unsigned slots)
{
    const unsigned count = pos - first;
    stage_attention_rows(dst, cache, stride, first, count + (slots ? 0 : T), slots);
    if (slots) memcpy(dst + count * stride, current, T * stride);
}

bool gpu_hybrid_attention(const struct gpu_attention *a, float *out)
{
    ++hybrid_metrics.rejected[M_ATTENTION];
    if (!a || !out || !a->query || !a->keys || !a->values || (!a->slots && a->window)) return false;
    if (hybrid_failed || !hybrid_attention || a->tokens < 2 || a->tokens > hybrid_capacity || !a->heads || !a->kv_heads
        || a->heads % a->kv_heads || !a->head_width || a->head_width > 128 || a->rank > 64 || !(a->scale > 0)) return false;
    const unsigned first = a->window && a->position + 1 > a->window ? a->position + 1 - a->window : 0;
    const unsigned keys = a->position + a->tokens - first;
    if (keys > 4096 || (a->slots && (!a->window || a->position - first > a->slots || !a->new_keys || !a->new_values))) return false;
    const size_t heads = (size_t)a->tokens * a->heads, output = heads * a->head_width * sizeof(float);
    const size_t stride = (size_t)a->kv_heads * a->head_width * sizeof(uint16_t), cache_bytes = keys * stride;
    const size_t relative = a->rank ? heads * a->rank * sizeof(float) : 0;
    const size_t sinks = a->sinks ? heads * sizeof(float) : 0;
    const size_t k_at = output, v_at = k_at + cache_bytes, r_at = v_at + cache_bytes, s_at = r_at + relative;
    if (s_at + sinks > hybrid_sources.length || output > hybrid_rows.length
        || (relative && (!a->relative || !a->extent || !hybrid_weight_fits(a->projection, (size_t)a->rank * a->extent * sizeof(float)))))
        return false;
    @autoreleasepool {
        unsigned char *stage = hybrid_sources.contents;
        memcpy(stage, a->query, output);
        stage_attention_cache(stage + k_at, a->keys, a->new_keys, stride, first, a->position, a->tokens, a->slots);
        stage_attention_cache(stage + v_at, a->values, a->new_values, stride, first, a->position, a->tokens, a->slots);
        if (relative) memcpy(stage + r_at, a->relative, relative);
        if (sinks) memcpy(stage + s_at, a->sinks, sinks);
        id<MTLCommandBuffer> command = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        if (!encoder) return false;
        const struct metal_attention_args args = {a->tokens, a->position, first, a->window, a->heads, a->kv_heads,
                                                  a->head_width, a->rank, a->extent, sinks != 0, a->scale};
        [encoder setComputePipelineState:hybrid_attention];
        [encoder setBuffer:hybrid_sources offset:0 atIndex:0];
        [encoder setBuffer:hybrid_sources offset:k_at atIndex:1];
        [encoder setBuffer:hybrid_sources offset:v_at atIndex:2];
        [encoder setBuffer:hybrid_sources offset:relative ? r_at : 0 atIndex:3];
        [encoder setBuffer:hybrid_sources offset:sinks ? s_at : 0 atIndex:4];
        [encoder setBuffer:weights offset:relative ? delta + a->projection : 0 atIndex:5];
        [encoder setBuffer:hybrid_rows offset:0 atIndex:6];
        [encoder setBytes:&args length:sizeof(args) atIndex:7];
        [encoder dispatchThreadgroups:MTLSizeMake((a->tokens + METAL_OP_SIMDGROUPS - 1) / METAL_OP_SIMDGROUPS, a->heads, 1)
              threadsPerThreadgroup:MTLSizeMake(METAL_OP_THREADS, 1, 1)];
        [encoder endEncoding];
        if (!hybrid_wait(command, M_ATTENTION, 1)) return false;
        memcpy(out, hybrid_rows.contents, output);
        return true;
    }
}

struct gpu_qk_view gpu_hybrid_qk(const struct gpu_attention *a)
{
    ++hybrid_metrics.rejected[M_QK];
    const struct gpu_qk_view unsupported = {0};
    if (hybrid_failed || !hybrid_qk || a->tokens < 2 || a->tokens > hybrid_capacity || !a->heads || !a->kv_heads
        || a->heads % a->kv_heads || !a->head_width || a->head_width % 8 || a->head_width > 128 || !(a->scale > 0))
        return unsupported;
    const unsigned first = a->window && a->position + 1 > a->window ? a->position + 1 - a->window : 0;
    const unsigned keys = a->position + a->tokens - first;
    if (keys > 4096 || (a->window && (!a->slots || keys > a->slots))) return unsupported;
    const size_t rows = (size_t)a->tokens * a->heads, queries = rows * a->head_width * sizeof(float);
    const size_t stride = (size_t)a->kv_heads * a->head_width * sizeof(uint16_t);
    if (queries + keys * stride > hybrid_sources.length || rows * keys * sizeof(float) > hybrid_rows.length) return unsupported;
    @autoreleasepool {
        unsigned char *stage = hybrid_sources.contents;
        memcpy(stage, a->query, queries);
        stage_attention_rows(stage + queries, a->keys, stride, first, keys, a->slots);
        id<MTLCommandBuffer> command = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        if (!encoder) return unsupported;
        const struct metal_qk_args args = {a->tokens, keys, a->heads, a->kv_heads, a->head_width, a->scale};
        [encoder setComputePipelineState:hybrid_qk];
        [encoder setBuffer:hybrid_sources offset:0 atIndex:0];
        [encoder setBuffer:hybrid_sources offset:queries atIndex:1];
        [encoder setBuffer:hybrid_rows offset:0 atIndex:2];
        [encoder setBytes:&args length:sizeof(args) atIndex:3];
        [encoder dispatchThreads:MTLSizeMake(keys, rows, 1)
            threadsPerThreadgroup:MTLSizeMake(METAL_OP_SIMD_WIDTH, METAL_OP_SIMDGROUPS, 1)];
        [encoder endEncoding];
        if (!hybrid_wait(command, M_QK, 1)) return unsupported;
        return (struct gpu_qk_view){hybrid_rows.contents, first, keys};
    }
}

static uint32_t at(size_t offset) { return offset == SIZE_MAX ? NO_BIAS : (uint32_t)(offset + delta); }

// Dispatches run concurrently: a barrier separates each stage from the next.
static void barrier(void) { [e memoryBarrierWithScope:MTLBarrierScopeBuffers]; }

// The tile of a product. Token tile: up to model.short_tokens, the one that pads the pass least (the larger on a tie), so
// that 9-64 tokens no longer pay for a whole 64-token tile; beyond, 64 (smaller tiles redo the dequantization more often).
// Rows: 64 when that gives at least model.groups threadgroups, else 32 (k and v always; o, q and down on short passes,
// where 64-row tiles leave GPU cores idle). Within 1.5% of the best tile per product over 16-512 tokens on the 0.5B.
static unsigned tile_for(unsigned rows, unsigned tokens)
{
    unsigned t = 64;
    for (unsigned c = 32; c >= 16 && tokens <= model.short_tokens; c /= 2)
        if ((tokens + c - 1) / c * c < (tokens + t - 1) / t * t) t = c;
    const bool wide = rows / 64 * ((tokens + t - 1) / t) >= model.groups;
    if (!wide && t == 64) t = 32;
    for (unsigned j = 0; j < TILES; ++j)
        if (tile_rows[j] == (wide ? 64u : 32u) && tile_tokens[j] == t) return j;
    return 0;
}

static void multiply(enum kind kind, struct gpu_matrix w, id<MTLBuffer> out, unsigned rows, unsigned cols, unsigned tokens)
{
    struct matmul_args a = {at(w.offset), rows, cols, 0};
    stage(kind);
    [e setBuffer:weights offset:0 atIndex:0];
    [e setBuffer:xh offset:0 atIndex:1];
    [e setBuffer:out offset:0 atIndex:2];
    [e setBytes:&a length:sizeof(a) atIndex:3];
    if (tokens <= 8) {  // decode: read the weights once
        const uint32_t count = tokens;
        [e setComputePipelineState:matvec[w.bits]];
        [e setBytes:&count length:sizeof(count) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(rows / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    const unsigned j = forced_tile >= 0 ? (unsigned)forced_tile : tile_for(rows, tokens);
    const unsigned groups = rows / tile_rows[j] * ((tokens + tile_tokens[j] - 1) / tile_tokens[j]);
    const unsigned padded = (tokens + tile_tokens[j] - 1) / tile_tokens[j] * tile_tokens[j];
    // Split-K: down (the long input) with too few threadgroups runs SPLITS of them per tile into `parts`, then adds them
    // up: 5-8% of a 12-32-token pass on the 0.5B, but another summation order (NLL +-2e-4 nat on short passes), so it is
    // a tuner option, off by default. Only down, which runs alone between barriers, since parts is shared.
    const bool down = cols == model.hidden && model.hidden != model.width;
    const unsigned splits = model.split && down && groups < model.groups && padded <= SPLIT_TOKENS ? SPLITS : 1;
    if (splits > 1) {
        a.split = padded * rows;
        [e setBuffer:parts offset:0 atIndex:2];
        [e setBytes:&a length:sizeof(a) atIndex:3];
    }
    [e setComputePipelineState:matmul[w.bits][j]];
    [e dispatchThreadgroups:MTLSizeMake(rows / tile_rows[j], (tokens + tile_tokens[j] - 1) / tile_tokens[j], splits)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    if (splits == 1) return;
    barrier();
    const uint32_t p[2] = {a.split, splits};
    stage(kind);
    [e setComputePipelineState:reduce];
    [e setBuffer:out offset:0 atIndex:0];
    [e setBuffer:parts offset:0 atIndex:1];
    [e setBytes:p length:sizeof(p) atIndex:2];
    [e dispatchThreads:MTLSizeMake(tokens * rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// mode 0 copies a, 1 normalizes it (after a += b if b is given), 2 is silu(a) * b; then rotated into xh.
static void prepare_input(id<MTLBuffer> a, id<MTLBuffer> b, unsigned n, unsigned mode, size_t gains, unsigned tokens)
{
    const bool width = n == model.width;
    struct prepare_args p = {n, mode, mode == 1 ? at(gains) : 0, width ? model.rotation_width : model.rotation_hidden,
                             mode == 1 && b};
    stage(PREPARE);
    [e setComputePipelineState:prepare];
    [e setBuffer:weights offset:0 atIndex:0];
    [e setBuffer:a offset:0 atIndex:1];
    [e setBuffer:b ? b : a offset:0 atIndex:2];
    [e setBuffer:xh offset:0 atIndex:3];
    [e setBuffer:width ? signs_width : signs_hidden offset:0 atIndex:4];
    [e setBytes:&p length:sizeof(p) atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake(tokens, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    barrier();
}

static void add_into_x(unsigned tokens)
{
    stage(ADD);
    [e setComputePipelineState:add];
    [e setBuffer:x offset:0 atIndex:0];
    [e setBuffer:y offset:0 atIndex:1];
    [e dispatchThreads:MTLSizeMake(tokens * model.width, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    barrier();
}

// A split pass (gpu_begin) signals `event` after each layer's keys and values, for the CPU's tokens of that layer.
static id<MTLSharedEvent> event;
static uint64_t signaled;
static bool signaling;
static NSMutableArray<id<MTLBuffer>> *kv_keys, *kv_values;  // per layer, the pass's wrap of the KV cache
static double begun;  // host seconds, the clock of GPUEndTime

// Encodes and commits the layers for n <= CAPACITY tokens of xs from position; finish() waits for them.
static void start(float *xs, unsigned n, unsigned position)
{
    const unsigned W = model.width, H = model.hidden;
    memcpy(x.contents, xs, (size_t)n * W * sizeof(float));
    buffer = [queue commandBuffer];
    e = [buffer computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    for (unsigned layer = 0; layer < model.layers; ++layer) {
        const struct gpu_layer *l = model.layer + layer;
        prepare_input(x, layer ? y : nil, W, 1, l->pre_norm, n);  // with the previous layer's down
        multiply(Q, l->q, qf, W, W, n);
        multiply(K, l->k, kf, model.kv, W, n);
        multiply(V, l->v, vf, model.kv, W, n);
        barrier();
        struct rope_args r = {at(l->bias_q), at(l->bias_k), at(l->bias_v), position, rope_gain};
        stage(ROPE);
        [e setComputePipelineState:rope];
        [e setBuffer:weights offset:0 atIndex:0];
        [e setBuffer:qf offset:0 atIndex:1];
        [e setBuffer:kf offset:0 atIndex:2];
        [e setBuffer:vf offset:0 atIndex:3];
        [e setBuffer:q offset:0 atIndex:4];
        [e setBuffer:kv_keys[layer] offset:0 atIndex:5];
        [e setBuffer:kv_values[layer] offset:0 atIndex:8];
        [e setBuffer:frequency offset:0 atIndex:6];
        [e setBytes:&r length:sizeof(r) atIndex:7];
        [e dispatchThreadgroups:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (signaling) {
            [e endEncoding];
            [buffer encodeSignalEvent:event value:++signaled];
            e = [buffer computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        } else
            barrier();
        struct attend_args a = {position, n};
        stage(ATTEND);
        [e setComputePipelineState:attend];
        [e setBuffer:q offset:0 atIndex:0];
        [e setBuffer:kv_keys[layer] offset:0 atIndex:1];
        [e setBuffer:kv_values[layer] offset:0 atIndex:4];
        [e setBuffer:mixed offset:0 atIndex:2];
        [e setBytes:&a length:sizeof(a) atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((n + 31) / 32, model.heads, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        barrier();
        prepare_input(mixed, nil, W, 0, 0, n);
        multiply(O, l->o, y, W, W, n);
        barrier();
        prepare_input(x, y, W, 1, l->post_norm, n);
        multiply(GATE, l->gate, gate, H, W, n);
        multiply(UP, l->up, up, H, W, n);
        barrier();
        prepare_input(gate, up, H, 2, 0, n);
        multiply(DOWN, l->down, y, W, H, n);
        barrier();
    }
    add_into_x(n);
    [e endEncoding];
    [buffer commit];
}

static MTLTimestamp cpu0, gpu0;  // profile: CPU / GPU timestamps around the pass

static void finish(float *xs, unsigned n)
{
    if (!complete(buffer)) {
        fprintf(stderr, "metal: %s\n", buffer.error.localizedDescription.UTF8String);
        abort();
    }
    if (samples) profile_collect(cpu0, gpu0);
    memcpy(xs, x.contents, (size_t)n * model.width * sizeof(float));
}

static void map_cache(void *const *keys, void *const *values, size_t bytes)
{
    kv_keys = [NSMutableArray arrayWithCapacity:model.layers], kv_values = [NSMutableArray arrayWithCapacity:model.layers];
    for (unsigned l = 0; l < model.layers; ++l) {
        id<MTLBuffer> k = [device newBufferWithBytesNoCopy:keys[l] length:bytes options:MTLResourceStorageModeShared deallocator:nil];
        id<MTLBuffer> v = [device newBufferWithBytesNoCopy:values[l] length:bytes options:MTLResourceStorageModeShared deallocator:nil];
        if (!k || !v) {
            fprintf(stderr, "metal: KV cache not mappable\n");
            abort();
        }
        [kv_keys addObject:k], [kv_values addObject:v];
    }
}

void gpu_rope(const float *f, float gain)
{
    memcpy(frequency.contents, f, model.width / model.heads / 2 * sizeof(float));  // no pass in flight (between passes)
    rope_gain = gain;
}

void gpu_forward(float *xs, unsigned T, unsigned position, void *const *keys, void *const *values, size_t bytes)
{
    @autoreleasepool {
        map_cache(keys, values, bytes);
        const unsigned W = model.width;
        for (unsigned done = 0; done < T;) {
            const unsigned n = T - done < CAPACITY ? T - done : CAPACITY;
            if (samples) [device sampleTimestamps:&cpu0 gpuTimestamp:&gpu0];
            start(xs + (size_t)done * W, n, position + done);
            finish(xs + (size_t)done * W, n);
            done += n;
        }
        if (samples) profile_report(T);
        e = nil, buffer = nil, kv_keys = nil, kv_values = nil;
    }
}

bool gpu_begin(float *xs, unsigned T, unsigned position, void *const *keys, void *const *values, size_t bytes)
{
    if (T > CAPACITY) return false;
    @autoreleasepool {
        if (!event) event = [device newSharedEvent];
        map_cache(keys, values, bytes);
        ++hybrid_metrics.split;
        signaling = true;
        begun = (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) * 1e-9;
        if (samples) [device sampleTimestamps:&cpu0 gpuTimestamp:&gpu0];
        start(xs, T, position);
        signaling = false;
    }
    return true;
}

void gpu_wait_layer(unsigned layer)
{
    const uint64_t wanted = signaled - model.layers + layer + 1;
    while (event.signaledValue < wanted) {
        if (buffer.status == MTLCommandBufferStatusError) {
            fprintf(stderr, "metal: %s\n", buffer.error.localizedDescription.UTF8String);
            abort();
        }
    }
}

double gpu_end(float *xs, unsigned T)
{
    @autoreleasepool {
        finish(xs, T);
        if (samples) profile_report(T);
        const double ms = (buffer.GPUEndTime - begun) * 1e3;
        e = nil, buffer = nil, kv_keys = nil, kv_values = nil;
        return ms;
    }
}
