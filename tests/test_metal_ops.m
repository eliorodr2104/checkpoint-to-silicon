// Standalone Metal parity probe. Argument: a metallib built from runtime/metal_ops.metal.
#import <Metal/Metal.h>

#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../runtime/metal_ops.h"
#include "../runtime/expert_format.h"
#include "../runtime/metal_loop.h"
#include "../runtime/metal_experts.h"
#include "../runtime/metal_pipeline.h"

static id<MTLBinaryArchive> archive;

static id<MTLComputePipelineState> load_pipeline(id<MTLDevice> device, id<MTLLibrary> library, NSString *name)
{
    id<MTLFunction> function = [library newFunctionWithName:name];
    if (!function) {
        fprintf(stderr, "test_metal_ops: missing kernel %s\n", name.UTF8String);
        exit(1);
    }
    NSError *error = nil;
    id<MTLComputePipelineState> state = metal_pipeline(device, function, archive, archive ? MTLPipelineOptionFailOnBinaryArchiveMiss : MTLPipelineOptionNone, &error);
    if (!state) {
        fprintf(stderr, "test_metal_ops: pipeline %s on %s: %s (%ld): %s\n", name.UTF8String, device.name.UTF8String,
                error.domain.UTF8String, (long)error.code, error.localizedDescription.UTF8String);
        exit(1);
    }
    return state;
}

static void dispatch(id<MTLDevice> device, id<MTLCommandQueue> queue, id<MTLLibrary> library, NSString *name,
                     NSArray<id<MTLBuffer>> *buffers, const void *args, size_t bytes, MTLSize grid, bool tile)
{
    id<MTLComputePipelineState> state = load_pipeline(device, library, name);
    id<MTLCommandBuffer> pass = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [pass computeCommandEncoder];
    assert(pass && encoder);
    [encoder setComputePipelineState:state];
    for (NSUInteger i = 0; i < buffers.count; ++i) [encoder setBuffer:buffers[i] offset:0 atIndex:i];
    if (args) [encoder setBytes:args length:bytes atIndex:buffers.count];
    const MTLSize group = MTLSizeMake(METAL_OP_THREADS, 1, 1);
    if (tile) [encoder dispatchThreadgroups:grid threadsPerThreadgroup:group];
    else [encoder dispatchThreads:grid threadsPerThreadgroup:group];
    [encoder endEncoding];
    [pass commit];
    [pass waitUntilCompleted];
    if (pass.error) fprintf(stderr, "%s: %s\n", name.UTF8String, pass.error.localizedDescription.UTF8String);
    assert(pass.status == MTLCommandBufferStatusCompleted);
}

static id<MTLBuffer> data(id<MTLDevice> device, const float *input, size_t bytes)
{
    id<MTLBuffer> buffer = [device newBufferWithBytes:input length:bytes options:MTLResourceStorageModeShared];
    assert(buffer);
    return buffer;
}

static void masked_qk(id<MTLDevice> device, id<MTLCommandQueue> queue, id<MTLLibrary> library)
{
    enum { W = 256, K = 19, H = 2, T = 2 };
    float query[T * H * W], scores[T * H * K] = {0};
    _Float16 keys[K * W];
    const uint16_t mask[] = {0x8001, 2, 0x40, 5};
    for (unsigned i = 0; i < T * H * W; ++i) query[i] = 1 + i / W;
    for (unsigned i = 0; i < K * W; ++i) keys[i] = 1 + i / W;
    id<MTLBuffer> out = data(device, scores, sizeof scores);
    id<MTLBuffer> k = [device newBufferWithBytes:keys length:sizeof keys options:MTLResourceStorageModeShared];
    id<MTLBuffer> m = [device newBufferWithBytes:mask length:sizeof mask options:MTLResourceStorageModeShared];
    for (unsigned stride = 0; stride <= 2; stride += 2) {
        const struct metal_qk_args args = {T, K, H, 1, W, 0.0625f, stride};
        dispatch(device, queue, library, @"attention_qk_ordered", @[data(device, query, sizeof query), k, out, m],
                 &args, sizeof args, MTLSizeMake(K, T * H, 1), false);
        for (unsigned row = 0; row < T * H; ++row)
            for (unsigned j = 0; j < K; ++j) {
                bool keep = !stride || (mask[row / H * stride + j / 16] & (1u << (j % 16)));
                float expected = keep ? 16.0f * (row + 1) * (j + 1) : -INFINITY;
                assert(((float *)out.contents)[row * K + j] == expected);
            }
    }
}

static float inverse_rms(const float *row, unsigned width, float eps)
{
    float square = 0;
    for (unsigned i = 0; i < width; ++i) square = fmaf(row[i], row[i], square);
    return 1.0f / sqrtf(square / width + eps);
}

static void bf16_weights(uint16_t *dst, unsigned rows, unsigned cols, unsigned seed)
{
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned c = 0; c < cols; ++c) {
            const float value = cosf((float)(seed + r * 9 + c * 3)) / sqrtf((float)cols);
            uint32_t bits;
            memcpy(&bits, &value, sizeof(bits));
            dst[r * cols + c] = (uint16_t)(bits >> 16);
        }
}

static void reference_project(const uint16_t *weights, const float *x, float *y, unsigned rows, unsigned cols)
{
    for (unsigned r = 0; r < rows; ++r) {
        float s = 0;
        for (unsigned c = 0; c < cols; ++c) {
            const uint32_t bits = (uint32_t)weights[r * cols + c] << 16;
            float value;
            memcpy(&value, &bits, sizeof(value));
            s = fmaf(value, x[c], s);
        }
        y[r] = s;
    }
}

static void tiled_bf16(id<MTLDevice> d, id<MTLCommandQueue> q, id<MTLLibrary> lib)
{
    enum { C = 37, R = 47, T = 35 };
    float x[C * T], expected[R];
    uint16_t w[C * R];
    for (unsigned i = 0; i < C * T; ++i) x[i] = sinf(i + .25f);
    id<MTLBuffer> input = data(d, x, sizeof x);
    const unsigned rows[] = {1, 4, 32, R};
    for (unsigned j = 0; j < 4; ++j) {
        const unsigned n = rows[j];
        bf16_weights(w, n, C, 5 + j);
        w[0] = 0x4800;  // outside the finite FP16 range
        id<MTLBuffer> weights = [d newBufferWithBytes:w length:n * C * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> output = [d newBufferWithLength:(T * n + 1) * 4 options:MTLResourceStorageModeShared];
        float *y = output.contents;
        y[T * n] = -71;
        struct metal_bf16_args a = {C,n,T};
        dispatch(d, q, lib, @"bf16_project_tiled_f32", @[weights,input,output], &a, sizeof a,
                 MTLSizeMake((n + 31) / 32, (T + 31) / 32, 1), true);
        for (unsigned t = 0; t < T; ++t) {
            reference_project(w, x + t * C, expected, n, C);
            for (unsigned r = 0; r < n; ++r)
                assert(fabsf(y[t * n + r] - expected[r]) <= 1e-5f * (1 + fabsf(expected[r])));
        }
        assert(y[T * n] == -71);
    }
    puts("test_metal_ops: tiled FP32 BF16 projections match CPU including short rows and ragged tiles");
}

static void ordered_bf16(id<MTLDevice> d, id<MTLCommandQueue> q, id<MTLLibrary> lib)
{
    enum { C = 24, R = 7, T = 3 };
    float x[C * T], values[C * R];
    uint16_t w[C * R];
    for (unsigned i = 0; i < C * T; ++i) x[i] = sinf(i + .25f);
    for (unsigned i = 0; i < C * R; ++i) {
        float v = cosf(i);
        uint32_t bits;
        memcpy(&bits, &v, 4);
        w[i] = bits >> 16;
        bits &= 0xffff0000;
        memcpy(values + i, &bits, 4);
    }
    id<MTLBuffer> weights = [d newBufferWithBytes:w length:sizeof w options:MTLResourceStorageModeShared];
    id<MTLBuffer> input = data(d, x, sizeof x), output = [d newBufferWithLength:T * R * 4 options:MTLResourceStorageModeShared];
    for (unsigned sme = 0; sme <= 1; ++sme) {
        struct metal_bf16_ordered_args a = {C,R,T,sme};
        dispatch(d, q, lib, @"bf16_project_ordered_f32", @[weights,input,output], &a, sizeof a, MTLSizeMake(R,T,1), false);
        for (unsigned t = 0; t < T; ++t) for (unsigned r = 0; r < R; ++r) {
            float acc[8] = {0};
            for (unsigned c = 0; c < C; ++c) {
                unsigned lane = sme ? 0 : c % 8;
                acc[lane] = fmaf(values[r * C + c], x[t * C + c], acc[lane]);
            }
            for (unsigned j = 0; j < 4; ++j) acc[j] += acc[j + 4];
            float expected = (acc[0] + acc[1]) + (acc[2] + acc[3]);
            assert(!memcmp(&expected, (float *)output.contents + t * R + r, 4));
        }
    }
}

static void check_experts(id<MTLDevice> device, id<MTLCommandQueue> queue, id<MTLLibrary> library)
{
    enum { ROWS = 12, COLS = 128, TOKENS = 5, GROUPS = COLS / 64 };
    const uint16_t half[] = {0x0013, 0x03ff, 0x0400, 0x2469};  // include FP16 subnormal units
    int8_t q[TOKENS][COLS], residual[TOKENS][COLS];
    struct metal_expert_stats stats[TOKENS][GROUPS];
    for (unsigned t = 0; t < TOKENS; ++t) {
        for (unsigned c = 0; c < COLS; ++c) {
            q[t][c] = (int8_t)((int)((t * 113 + c * 71) % 255) - 127);
            residual[t][c] = (int8_t)((int)((t * 53 + c * 19) % 255) - 127);
        }
        for (unsigned g = 0; g < GROUPS; ++g)
            stats[t][g] = (struct metal_expert_stats){0.0007f * (t + g + 1), -0.003f * (t + 1), 0.00063f * (g + 1)};
    }
    id<MTLBuffer> qbuf = [device newBufferWithBytes:q length:sizeof(q) options:MTLResourceStorageModeShared];
    id<MTLBuffer> rbuf = [device newBufferWithBytes:residual length:sizeof(residual) options:MTLResourceStorageModeShared];
    id<MTLBuffer> sbuf = [device newBufferWithBytes:stats length:sizeof(stats) options:MTLResourceStorageModeShared];
    id<MTLBuffer> out = [device newBufferWithLength:(TOKENS * ROWS + 1) * sizeof(float) options:MTLResourceStorageModeShared];
    assert(qbuf && rbuf && sbuf && out);
    float *result = out.contents;

    const unsigned descriptors[] = {expert_projection_v1(1, 3), expert_projection_v1(4, 1), expert_projection_v1(3, 4)};
    for (unsigned i = 0; i < 6; ++i) {
        const unsigned format = expert_compute_format(descriptors[i / 2]);
        const unsigned bits = i % 2 ? expert_down_width(format) : expert_gate_width(format);
        assert(bits == ((unsigned[]){2,3,4,2,3,4})[i]);
        unsigned char packed[ROWS * (2 + GROUPS * (2 + 8 * 4))] = {0};
        uint8_t codes[ROWS][COLS], scales[ROWS][GROUPS];
        int8_t zeros[ROWS][GROUPS];
        const unsigned group_bytes = 4 * (2 + 8 * bits), stride = 8 + GROUPS * group_bytes;
        uint32_t rng = 12457;
        for (unsigned r = 0; r < ROWS; ++r) {
            unsigned char *tile = packed + r / 4 * stride;
            const unsigned lane = r % 4;
            memcpy(tile + 2 * lane, half + lane, sizeof(half[0]));
            for (unsigned g = 0; g < GROUPS; ++g) {
                unsigned char *row = tile + 8 + g * group_bytes;
                scales[r][g] = row[lane] = (uint8_t)(7 + 11 * r + 53 * g);
                zeros[r][g] = (int8_t)((int)((r + g * 7) % 23) - 11);
                row[4 + lane] = (unsigned char)zeros[r][g];
                for (unsigned c = 0; c < 64; ++c) {
                    rng = rng * 1664525u + 1013904223u;
                    const unsigned code = (rng >> 24) & ((1u << bits) - 1), b = c / 4, byte = 4 * lane + c % 4;
                    codes[r][g * 64 + c] = (uint8_t)code;
                    if (bits == 4) row[8 + 16 * (b % 8) + byte] |= code << (4 * (b / 8));
                    else {
                        row[8 + 16 * (b % 4) + byte] |= (code & 3) << (2 * (b / 4));
                        if (bits == 3) row[8 + 64 + 16 * (b % 2) + byte] |= (code >> 2) << (b / 2);
                    }
                }
            }
        }
        id<MTLBuffer> wbuf = [device newBufferWithBytes:packed length:ROWS / 4 * stride options:MTLResourceStorageModeShared];
        assert(wbuf);
        for (unsigned mode = 0; mode < 3; ++mode) {
            const bool two_planes = mode == 2, centered = mode != 0;
            const struct metal_expert_args args = {ROWS, COLS, TOKENS, bits, two_planes, centered};
            result[TOKENS * ROWS] = -321;
            dispatch(device, queue, library, @"affine_expert_project", @[wbuf, qbuf, rbuf, sbuf, out], &args, sizeof(args),
                     MTLSizeMake((ROWS + METAL_OP_THREADS - 1) / METAL_OP_THREADS, TOKENS, 1), true);
            assert(result[TOKENS * ROWS] == -321);
            float scalar[TOKENS * ROWS];
            memcpy(scalar, result, sizeof(scalar));
            memset(result, 0x5a, sizeof(scalar));
            dispatch(device, queue, library, @"affine_expert_project_pair", @[wbuf, qbuf, rbuf, sbuf, out], &args, sizeof(args),
                     MTLSizeMake((ROWS + METAL_OP_THREADS - 1) / METAL_OP_THREADS, (TOKENS + 1) / 2, 1), true);
            assert(result[TOKENS * ROWS] == -321 && !memcmp(scalar, result, sizeof(scalar)));
            for (unsigned t = 0; t < TOKENS; ++t)
                for (unsigned r = 0; r < ROWS; ++r) {
                    _Float16 raw;
                    memcpy(&raw, half + r % 4, sizeof(raw));
                    float expected = 0;
                    for (unsigned g = 0; g < GROUPS; ++g) {
                        int sum = 0;
                        for (unsigned c = 64 * g; c < 64 * (g + 1); ++c) {
                            const int x = two_planes ? 254 * q[t][c] + residual[t][c] : q[t][c];
                            sum += (int)codes[r][c] * x;
                        }
                        const float scale = (float)raw * scales[r][g], low = -((float)zeros[r][g] * 0.5f) * scale;
                        const float step = stats[t][g].scale * (two_planes ? 1.0f / 254 : 1.0f);
                        expected = fmaf((float)sum, scale * step, expected);
                        expected = fmaf(low, stats[t][g].sum, expected);
                        if (!two_planes && centered)
                            expected = fmaf(scale * ((float)((1u << bits) - 1) / 2), stats[t][g].rest, expected);
                    }
                    const float got = result[t * ROWS + r];
                    if (memcmp(&got, &expected, sizeof(got)))
                        fprintf(stderr, "test_metal_ops: expert %u-bit mode %u [%u,%u] got %a, expected %a\n", bits, mode, t, r, got, expected);
                    assert(!memcmp(&got, &expected, sizeof(got)));
                }
        }
    }
    puts("test_metal_ops: single-token and paired 2/3/4-bit expert projections match the integer-dot and FP32 epilogue bit for bit");
}

static void check_loop(id<MTLDevice> device, id<MTLCommandQueue> queue, id<MTLLibrary> library)
{
    enum { W = 133, T = 3, S = 4, R = 13, PAD = 4 };
    const struct metal_loop_shape shape = {W, T, S, R, 1e-3f};
    const size_t query_at = PAD * sizeof(float), down_at = query_at + W * sizeof(float);
    const size_t gate_bytes = W * R * sizeof(uint16_t), forget_at = down_at + 2 * gate_bytes;
    const size_t gain_at = (forget_at + gate_bytes + 3) & ~(size_t)3, bytes = gain_at + gate_bytes;
    __attribute__((objc_precise_lifetime)) id<MTLBuffer> weights = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    __attribute__((objc_precise_lifetime)) id<MTLBuffer> scratch = [device newBufferWithLength:metal_loop_scratch_bytes(shape)
                                                                                      options:MTLResourceStorageModePrivate];
    float hidden[PAD + T * W] = {0}, previous[PAD + S * T * W] = {0};
    for (unsigned i = 0; i < T * W; ++i) hidden[PAD + i] = sinf((float)(i * 3 + 1)) * 0.6f;
    for (unsigned j = 1; j < S; ++j)
        for (unsigned i = 0; i < T * W; ++i) previous[PAD + j * T * W + i] = cosf((float)(j * 11 + i * 7)) / j;
    __attribute__((objc_precise_lifetime)) id<MTLBuffer> h = data(device, hidden, sizeof(hidden)), prev = data(device, previous, sizeof(previous));
    __attribute__((objc_precise_lifetime)) id<MTLBuffer> output = [device newBufferWithLength:sizeof(hidden) options:MTLResourceStorageModeShared];
    assert(weights && scratch && output);
    unsigned char *stored = weights.contents;
    float *query = (float *)(stored + query_at), *actual = output.contents;
    uint16_t *down = (uint16_t *)(stored + down_at), *forget = (uint16_t *)(stored + forget_at), *gain = (uint16_t *)(stored + gain_at);
    for (unsigned c = 0; c < W; ++c) query[c] = sinf((float)(c * 5 + 2));
    bf16_weights(down, R, 2 * W, 2), bf16_weights(forget, W, R, 7), bf16_weights(gain, W, R, 19);
    for (unsigned i = 0; i < PAD; ++i) actual[i] = -123.0f;

    __attribute__((objc_precise_lifetime)) NSArray<id<MTLComputePipelineState>> *states = @[load_pipeline(device, library, @"block_residual_read"),
        load_pipeline(device, library, @"rms_norm_pair_f32"), load_pipeline(device, library, @"bf16_project_f32"),
        load_pipeline(device, library, @"message_mix_f32")];
    const struct metal_loop_pipelines kernels = {states[0], states[1], states[2], states[3]};
    struct metal_loop_buffers buffers = {{h, query_at}, {prev, query_at}, {output, query_at}, weights, scratch,
                                         query_at, down_at, forget_at, gain_at};
    id<MTLCommandBuffer> pass = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [pass computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    assert(pass && encoder);
    ++buffers.gain;
    assert(!metal_loop_encode(encoder, &kernels, shape, &buffers));
    --buffers.gain;
    assert(metal_loop_encode(encoder, &kernels, shape, &buffers));
    [encoder endEncoding];
    [pass commit];
    [pass waitUntilCompleted];
    if (pass.error) fprintf(stderr, "test_metal_ops: loop controller: %s\n", pass.error.localizedDescription.UTF8String);
    assert(pass.status == MTLCommandBufferStatusCompleted);
    for (unsigned i = 0; i < PAD; ++i) assert(actual[i] == -123.0f);

    for (unsigned t = 0; t < T; ++t) {
        const float *input = hidden + PAD + t * W;
        float inv[S], weight[S], peak = -INFINITY, total = 0;
        for (unsigned j = 0; j < S; ++j) {
            const float *row = previous + PAD + (j * T + t) * W;
            inv[j] = inverse_rms(row, W, 1e-6f);
            float dot = 0;
            for (unsigned c = 0; c < W; ++c) dot = fmaf(query[c], row[c] * inv[j], dot);
            weight[j] = dot / sqrtf((float)W);
            peak = fmaxf(peak, weight[j]);
        }
        for (unsigned j = 0; j < S; ++j) total += weight[j] = expf(weight[j] - peak);
        float message[W] = {0}, pair[2 * W], projected[R], f[W], g[W];
        for (unsigned c = 0; c < W; ++c)
            for (unsigned j = 0; j < S; ++j)
                message[c] = fmaf(weight[j] / total, previous[PAD + (j * T + t) * W + c] * inv[j], message[c]);
        const float h_inv = inverse_rms(input, W, shape.eps), m_inv = inverse_rms(message, W, shape.eps);
        for (unsigned c = 0; c < W; ++c) pair[c] = input[c] * h_inv, pair[W + c] = message[c] * m_inv;
        reference_project(down, pair, projected, R, 2 * W);
        reference_project(forget, projected, f, W, R);
        reference_project(gain, projected, g, W, R);
        for (unsigned c = 0; c < W; ++c) {
            const float expected = (1 - tanhf(f[c])) * input[c] + tanhf(g[c]) * message[c];
            assert(fabsf(actual[PAD + t * W + c] - expected) < 5e-5f);
        }
    }
    puts("test_metal_ops: complete loop controller within 5e-5 of reference in one command buffer");
}

int main(int argc, char **argv)
{
    if (argc != 2 && !(argc == 3 && !strcmp(argv[2], "--archive"))) {
        fputs("usage: test_metal_ops FILE.metallib [--archive]\n", stderr);
        return 2;
    }
    @autoreleasepool {
        NSError *missing = nil;
        assert(!metal_pipeline(nil, nil, nil, MTLPipelineOptionFailOnBinaryArchiveMiss, &missing) && missing);
        if (argc == 2 && !strcmp(argv[1], "--missing-archive")) return 0;
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            fputs("test_metal_ops: no Metal device\n", stderr);
            return 1;
        }
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&error];
        if (!library) {
            fprintf(stderr, "test_metal_ops: loading %s: %s (%ld): %s\n", argv[1], error.domain.UTF8String,
                    (long)error.code, error.localizedDescription.UTF8String);
            return 1;
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (argc == 3) {
            NSData *data = [NSData dataWithContentsOfFile:@(argv[1])];
            archive = metal_open_archive(device, data.bytes, data.length);
            if (!archive) return 1;
            assert(library.functionNames.count);
            // Empty archive with a real function. A portable compilation fallback would succeed.
            id<MTLBinaryArchive> empty = [device newBinaryArchiveWithDescriptor:[MTLBinaryArchiveDescriptor new] error:&error];
            assert(empty);
            id<MTLFunction> fn = [library newFunctionWithName:library.functionNames.firstObject];
            assert(!metal_pipeline(device, fn, empty, MTLPipelineOptionFailOnBinaryArchiveMiss, &error) && error);
            for (NSString *name in library.functionNames) load_pipeline(device, library, name);
        }
        assert(library && queue);
        tiled_bf16(device, queue, library);
        masked_qk(device, queue, library);
        ordered_bf16(device, queue, library);
        enum { W = 133, T = 3, S = METAL_RESIDUAL_SOURCES, Q = 3, ROW = T * W };
        const float eps = 1e-6f;
        float sources[S][T][W] = {0}, queries[Q][W], scale[W];
        for (unsigned j = 1; j < S; ++j)
            for (unsigned t = 0; t < T; ++t)
                for (unsigned c = 0; c < W; ++c) sources[j][t][c] = sinf((float)(j + c * 3 + t * 11)) * (j + 1);
        for (unsigned q = 0; q < Q; ++q)
            for (unsigned c = 0; c < W; ++c) queries[q][c] = cosf((float)(q + c * 7));
        for (unsigned c = 0; c < W; ++c) scale[c] = 0.5f + c / (float)W;
        id<MTLBuffer> x = data(device, sources[1][0], ROW * sizeof(float)), gains = data(device, scale, sizeof(scale));
        id<MTLBuffer> source = data(device, sources[0][0], sizeof(sources)), query = data(device, queries[0], sizeof(queries));
        id<MTLBuffer> out = [device newBufferWithLength:Q * ROW * sizeof(float) options:MTLResourceStorageModeShared];
        assert(out);
        const float *y = out.contents;
        for (unsigned weighted = 0; weighted < 2; ++weighted) {
            const struct metal_norm_args norm = {W, weighted, eps};
            dispatch(device, queue, library, @"rms_norm_f32", @[ x, gains, out ], &norm, sizeof(norm), MTLSizeMake(T, 1, 1), true);
            for (unsigned t = 0; t < T; ++t) {
                const float inv = inverse_rms(sources[1][t], W, eps);
                for (unsigned c = 0; c < W; ++c)
                    assert(fabsf(y[t * W + c] - sources[1][t][c] * inv * (weighted ? scale[c] : 1)) < 3e-5f);
            }
        }
        const struct metal_residual_args residual = {W, T, S, eps};
        dispatch(device, queue, library, @"block_residual_read", @[ source, query, out ], &residual, sizeof(residual),
                 MTLSizeMake(T, Q, 1), true);
        for (unsigned q = 0; q < Q; ++q)
            for (unsigned t = 0; t < T; ++t) {
                float inv[S], weight[S], maximum = -INFINITY, total = 0;
                for (unsigned j = 0; j < S; ++j) {
                    inv[j] = inverse_rms(sources[j][t], W, eps);
                    float dot = 0;
                    for (unsigned c = 0; c < W; ++c) dot = fmaf(queries[q][c], sources[j][t][c] * inv[j], dot);
                    weight[j] = dot / sqrtf(W);
                    maximum = fmaxf(maximum, weight[j]);
                }
                for (unsigned j = 0; j < S; ++j) total += weight[j] = expf(weight[j] - maximum);
                for (unsigned c = 0; c < W; ++c) {
                    float z = 0;
                    for (unsigned j = 0; j < S; ++j) z = fmaf(weight[j] / total, sources[j][t][c] * inv[j], z);
                    assert(fabsf(y[q * ROW + t * W + c] - z) < 3e-5f);
                }
            }
        id<MTLBuffer> message = data(device, sources[2][0], ROW * sizeof(float));
        id<MTLBuffer> forget = data(device, sources[3][0], ROW * sizeof(float)), gain = data(device, sources[4][0], ROW * sizeof(float));
        dispatch(device, queue, library, @"message_mix_f32", @[ x, message, forget, gain, out ], NULL, 0,
                 MTLSizeMake(ROW, 1, 1), false);
        float mixed[ROW];
        for (unsigned t = 0; t < T; ++t)
            for (unsigned c = 0; c < W; ++c) {
                const float z = (1 - tanhf(sources[3][t][c])) * sources[1][t][c]
                              + tanhf(sources[4][t][c]) * sources[2][t][c];
                assert(fabsf(y[t * W + c] - z) < 3e-5f);
            }
        memcpy(mixed, y, sizeof(mixed));
        const float cap = 1.75f;
        dispatch(device, queue, library, @"logits_softcap_f32", @[ out ], &cap, sizeof(cap), MTLSizeMake(ROW, 1, 1), false);
        for (unsigned i = 0; i < ROW; ++i) assert(fabsf(y[i] - cap * tanhf(mixed[i] / cap)) < 3e-5f);
        check_loop(device, queue, library);
        check_experts(device, queue, library);
    }
    puts("test_metal_ops: FP32 norm, block residual, message mix and logit softcap within 3e-5 of reference");
    return 0;
}
