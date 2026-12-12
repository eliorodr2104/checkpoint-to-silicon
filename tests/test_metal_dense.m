#import "../runtime/metal_pipeline.h"
#include <assert.h>
#include <math.h>

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> libraries[2];
static id<MTLBinaryArchive> archives[2];

static id<MTLComputePipelineState> load(unsigned i, NSString *name)
{
    NSError *error = nil;
    id<MTLFunction> fn = [libraries[i] newFunctionWithName:name];
    assert(fn);
    id<MTLComputePipelineState> state = metal_pipeline(device, fn, archives[i], MTLPipelineOptionFailOnBinaryArchiveMiss, &error);
    if (!state) fprintf(stderr, "%s: %s\n", name.UTF8String, error.localizedDescription.UTF8String);
    assert(state);
    return state;
}

static void run(unsigned i, NSString *name, NSArray<id<MTLBuffer>> *buffers, const unsigned *args, size_t bytes,
                MTLSize groups, unsigned threads)
{
    id<MTLCommandBuffer> pass = [queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [pass computeCommandEncoder];
    [e setComputePipelineState:load(i, name)];
    for (unsigned j = 0; j < buffers.count; ++j) [e setBuffer:buffers[j] offset:0 atIndex:j];
    [e setBytes:args length:bytes atIndex:buffers.count];
    [e dispatchThreadgroups:groups threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    [e endEncoding];
    [pass commit];
    [pass waitUntilCompleted];
    assert(pass.status == MTLCommandBufferStatusCompleted);
}

static id<MTLBuffer> storage(size_t n)
{
    id<MTLBuffer> b = [device newBufferWithLength:n options:MTLResourceStorageModeShared];
    assert(b);
    return b;
}

// Independent scalar unpacker. Small dyadic operands make every partial sum exact in FP32.
static float weight(const unsigned char *packed, unsigned bits, unsigned r, unsigned k)
{
    const unsigned stride = 8 + 32 * bits;
    const unsigned char *tile = packed + r / 4 * (8 + 2 * stride);
    const unsigned char *group = tile + 8 + k / 64 * stride;
    unsigned lane = r % 4, c = k % 64;
    const unsigned char *p = group + 8 + lane * 4 + c % 4;
    unsigned code = 0, used = 0;
    for (unsigned plane = 8; plane; plane /= 2) {
        if (!(bits & plane)) continue;
        unsigned columns = 8 * plane;
        unsigned value = p[16 * ((c % columns) / 4)];
        code |= ((value >> (plane * (c / columns))) & ((1u << plane) - 1)) << used;
        p += 32 * plane;
        used += plane;
    }
    // The production threadgroup stages dequantized weights in half.
    return (_Float16)(((_Float16 const *)tile)[lane] * (float)group[lane] * (code - .5f * (signed char)group[4 + lane]));
}

static void preparation(void)
{
    enum { N = 128 };
    id<MTLBuffer> a = storage(N * 4), b = storage(N * 4), signs = storage(N), y = storage(N * 2), gains = storage(N * 2);
    for (unsigned mode = 0; mode <= 2; ++mode) {
        float v[N], sum = 0, worst = 0;
        for (int j = 0; j < N; ++j) {
            ((signed char *)signs.contents)[j] = j % 3 ? 1 : -1;
            ((_Float16 *)gains.contents)[j] = 1;
            float x = ((float *)a.contents)[j] = (j % 17 - 8) / 16.f;
            float u = ((float *)b.contents)[j] = (j % 7 - 3) / 8.f;
            v[j] = mode == 2 ? x / (1 + expf(-x)) * u : mode ? x + u : x;
            sum += v[j] * v[j];
        }
        unsigned args[] = {N, mode, 0, 64, mode == 1};
        run(0, @"prepare", @[gains,a,b,y,signs], args, sizeof args, MTLSizeMake(1,1,1), 256);
        if (mode == 1) for (unsigned j = 0; j < N; ++j) {
            assert(((float *)a.contents)[j] == v[j]);
            v[j] /= sqrtf(sum / N + 1e-6f);
        }
        for (unsigned h = 1; h < 64; h *= 2)
            for (unsigned j = 0; j < N; ++j) if (!(j & h)) {
                float x = v[j], other = v[j + h];
                v[j] = x + other;
                v[j + h] = x - other;
            }
        for (unsigned j = 0; j < N; ++j) {
            float want = (_Float16)(v[j] * (j % 3 ? .125f : -.125f));
            float err = fabsf(((_Float16 *)y.contents)[j] - want);
            assert(err <= (mode ? .004f : 0));
            worst = fmaxf(worst, err);
        }
        printf("prepare mode %u max abs %g\n", mode, worst);
    }
}

static void tiles(unsigned versions)
{
    enum { R = 64, K = 128, T = 128 };
    id<MTLBuffer> weights = storage(R * (K + 6)), x = storage(T * K * 2), y = storage(T * R * 4);
    float reference[T * R];
    const unsigned args[] = {0, R, K, 0};
    for (unsigned bits = 2; bits <= 8; ++bits) {
        if (bits == 7) continue;
        unsigned char *p = weights.contents;
        for (unsigned r = 0; r < R; r += 4) {
            for (unsigned j = 0; j < 4; ++j) ((_Float16 *)p)[j] = (j + 1) / 256.f;
            p += 8;
            for (unsigned g = 0; g < K / 64; ++g) {
                for (unsigned j = 0; j < 8; ++j) *p++ = j + 1;
                for (unsigned j = 0; j < 32 * bits; ++j) *p++ = (unsigned char)(j * 33 + r + g);
            }
        }
        for (unsigned n = 15; n <= 65; n = n == 15 ? 33 : n + 32) {
            for (unsigned j = 0; j < T * K; ++j)
                ((_Float16 *)x.contents)[j] = j < n * K ? ((int)(j % 17) - 8) / 16.f : 0;
            for (unsigned t = 0; t < n; ++t)
                for (unsigned r = 0; r < R; ++r) {
                    float sum = 0;
                    for (unsigned k = 0; k < K; ++k)
                        sum += weight(weights.contents, bits, r, k) * ((_Float16 *)x.contents)[t * K + k];
                    reference[t * R + r] = sum;
                }
            const unsigned sizes[][2] = {{64,64},{64,32},{64,16},{32,32},{32,16}};
            for (unsigned t = 0; t < 5; ++t)
                for (NSString *suffix in @[@"", @"_s", @"_sd"])
                    for (unsigned i = 0; i < versions; ++i) @autoreleasepool {
                        unsigned rows = sizes[t][0], tokens = sizes[t][1];
                        NSString *name = [NSString stringWithFormat:@"matmul%u_%ux%u%@", bits, rows, tokens, suffix];
                        memset(y.contents, 0xff, y.length);
                        run(i, name, @[weights, x, y], args, sizeof args, MTLSizeMake(R / rows, (n + tokens - 1) / tokens, 1), 128);
                        assert(!memcmp(reference, y.contents, n * R * 4));
                    }
        }
    }
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        assert(argc == 2 || argc == 3);
        device = MTLCreateSystemDefaultDevice();
        if (!device) { fputs("no Metal device\n", stderr); return 1; }
        queue = [device newCommandQueue];
        for (int i = 0; i < argc - 1; ++i) {
            NSURL *url = [NSURL fileURLWithPath:@(argv[i + 1])];
            libraries[i] = [device newLibraryWithURL:url error:NULL];
            NSData *data = [NSData dataWithContentsOfURL:url];
            archives[i] = metal_open_archive(device, data.bytes, data.length);
            assert(libraries[i] && archives[i]);
            for (NSString *name in libraries[i].functionNames) load(i, name);
        }
        preparation();
        tiles(argc - 1);
    }
}
