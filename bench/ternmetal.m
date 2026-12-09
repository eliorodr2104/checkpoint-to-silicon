/* ternmetal.m: does a ternary weight format beat the production Q4 on the Apple GPU, per MoE expert?
 * Build (from the repo root; no Metal toolchain needed, kernels are compiled at run time from
 * runtime/metal_experts.metal + bench/ternmetal.metal):
 *   xcrun clang -O2 -fobjc-arc -framework Metal -framework Foundation bench/ternmetal.m -o ternmetal
 * Run (from the repo root):
 *   ./ternmetal check                              correctness of every kernel against a CPU reference, no timing
 *   ./ternmetal bench [--out metal_results.json]   correctness, then the timing sweep (only kernels that pass are timed)
 *     --quick          5 repetitions, T<=16 and a 64 MB pool: debugging only, not a valid DRAM regime
 *     --hidden 2048 --inter 512 --dram-mb 512 --reps 21
 * Workload: one routed expert = gate (inter x hidden), up (inter x hidden), down (hidden x inter), three dispatches in one
 * encoder as production does (no SwiGLU / requantization between them; down reads its own int8 activations).
 * Formats: Q4, Q3 and T2 (2-bit codes {0,1,2}, value code - 1) run the production kernel unchanged; T2S (T2 without the
 * zero bytes), T16 (five trits per byte), BP (positive / negative bitplanes) and SP (T2S + sparse int8 corrections) run
 * the kernels of ternmetal.metal. Every kernel reads the production int8 activations and per-group scale / sum stats. */
#import <Metal/Metal.h>
#include <mach/mach_time.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../runtime/metal_experts.h"

enum { Q4, Q3, T2, T2S, T16, BP, SP, NFMT };
static const char *FN[NFMT] = {"Q4", "Q3", "T2", "T2S", "T16", "BP", "SP"};
static const unsigned GB[NFMT] = {136, 104, 72, 68, 56, 68, 84};  // bytes per 4-row x 64-column group
static const unsigned PBITS[NFMT] = {4, 3, 2, 0, 0, 0, 0};          // production kernel width argument
enum { K_PROD, K_PROD4, K_ROW, K_WIDE, K_BPS };
typedef struct { char name[40]; int fmt, kind, tk; char kname[40]; } Variant;
static Variant V[96];
static int NV;
static void add(int fmt, int kind, const char *tag, int tk)
{
    Variant *v = &V[NV++];
    v->fmt = fmt, v->kind = kind, v->tk = tk;
    if (kind == K_PROD) snprintf(v->kname, 40, "prod"), snprintf(v->name, 40, "%s.prod", FN[fmt]);
    else if (kind == K_PROD4) snprintf(v->kname, 40, "prod_tok4"), snprintf(v->name, 40, "%s.prod_tok4", FN[fmt]);
    else if (kind == K_BPS) snprintf(v->kname, 40, "bps"), snprintf(v->name, 40, "%s.bps_simdsum", FN[fmt]);
    else snprintf(v->kname, 40, "%s_%s_%d", kind == K_ROW ? "row" : "wide", tag, tk), snprintf(v->name, 40, "%s.%s", FN[fmt], v->kname);
}
static void build_variants(void)
{
    for (int f = Q4; f <= T2; ++f) add(f, K_PROD, "", 0), add(f, K_PROD4, "", 4);
    add(Q4, K_WIDE, "q4", 1), add(Q4, K_WIDE, "q4", 4);
    static const struct { int fmt; const char *tag; } tern[] = {{T2S, "t2s"}, {T16, "t16"}, {BP, "bp"}, {BP, "bpm"}, {SP, "sp"}};
    for (unsigned i = 0; i < 5; ++i) {
        for (int tk = 1; tk <= 4; tk *= 2) add(tern[i].fmt, K_ROW, tern[i].tag, tk);
        add(tern[i].fmt, K_WIDE, tern[i].tag, 1), add(tern[i].fmt, K_WIDE, tern[i].tag, 4);
    }
    add(BP, K_BPS, "", 1);
}
static int vtk(const Variant *v, unsigned T) { return v->kind == K_PROD ? (T == 1 ? 1 : 2) : v->tk; }
static bool valid(const Variant *v, unsigned T, unsigned groups_min)
{
    if (v->kind == K_PROD) return true;
    if (v->kind == K_WIDE && groups_min % 8) return false;
    return T % v->tk == 0;
}

/* ---------- random data, canonical weights, packers, CPU reference ---------- */
static uint64_t rs = 88172645463325252ull;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t)(rs >> 11); }
static double urand(void) { return (rnd() & 0xFFFFFF) / 16777216.0; }
static uint16_t h2b(float f) { _Float16 h = (_Float16)f; uint16_t b; memcpy(&b, &h, 2); return b; }
static float b2h(uint16_t b) { _Float16 h; memcpy(&h, &b, 2); return (float)h; }

typedef struct { unsigned rows, cols, groups; uint8_t *code, *sc; int8_t *zero; uint16_t *unit, *corr; } Canon;

// kind: 4 or 3 = affine codes of that width, 0 = ternary {0,1,2}, zero = 2. Corrections are always generated (SP uses them).
static Canon gen_canon(unsigned rows, unsigned cols, int kind)
{
    Canon c = {.rows = rows, .cols = cols, .groups = cols / 64};
    const unsigned G = c.groups, maxc = kind ? (1u << kind) - 1 : 2;
    c.code = malloc((size_t)rows * cols), c.sc = malloc((size_t)rows * G), c.zero = malloc((size_t)rows * G);
    c.unit = malloc(rows * 2), c.corr = malloc((size_t)rows * G * 4);
    for (unsigned r = 0; r < rows; ++r) {
        c.unit[r] = h2b(5e-5f + 1.5e-4f * (float)urand());
        for (unsigned g = 0; g < G; ++g) {
            c.sc[r * G + g] = 1 + rnd() % 255;
            c.zero[r * G + g] = kind ? (int8_t)(rnd() % (2 * maxc + 1)) : 2;
            for (unsigned j = 0; j < 64; ++j) c.code[(size_t)r * cols + g * 64 + j] = rnd() % (maxc + 1);
            for (unsigned h = 0; h < 2; ++h) c.corr[(r * G + g) * 2 + h] = (rnd() % 32) | (uint16_t)(((int)(rnd() % 255) - 127) & 255) << 5;
        }
    }
    if (rows > 14 && G > 4) {  // all-zero row, zero scale group, group whose weights are all zero, group with only corrections
        c.unit[5] = 0;
        c.sc[9 * G + 3] = 0;
        const unsigned c0 = kind ? 3 : 1;
        c.zero[11 * G + 4] = (int8_t)(2 * c0);
        for (unsigned j = 0; j < 64; ++j) c.code[(size_t)11 * cols + 4 * 64 + j] = c0;
        c.corr[(13 * G + 1) * 2] = c.corr[(13 * G + 1) * 2 + 1] = 0;
        c.sc[14 * G + 6 % G] = 1;
    }
    return c;
}


static size_t matrix_bytes(int fmt, unsigned rows, unsigned cols) { return (size_t)rows / 4 * (8 + (size_t)cols / 64 * GB[fmt]); }

static void pack_affine(const Canon *c, unsigned tile, unsigned g, int bits, uint8_t *o)  // production tile group, 8 + 32 bits bytes
{
    memset(o, 0, 8 + 32 * bits);
    for (unsigned r = 0; r < 4; ++r) {
        const unsigned row = 4 * tile + r;
        o[r] = c->sc[row * c->groups + g], o[4 + r] = (uint8_t)c->zero[row * c->groups + g];
        for (unsigned b = 0; b < 16; ++b)
            for (unsigned i = 0; i < 4; ++i) {
                const unsigned code = c->code[(size_t)row * c->cols + g * 64 + 4 * b + i];
                if (bits == 4) o[8 + 16 * (b % 8) + 4 * r + i] |= code << (4 * (b / 8));
                else {
                    o[8 + 16 * (b % 4) + 4 * r + i] |= (code & 3) << (2 * (b / 4));
                    if (bits == 3) o[8 + 64 + 16 * (b % 2) + 4 * r + i] |= ((code >> 2) & 1) << (b / 2);
                }
            }
    }
}
static uint8_t trit_byte(const uint8_t *t, int digits)
{
    unsigned v = 0;
    for (int d = 0; d < 5; ++d) v = 3 * v + (d < digits ? t[d] : 0);
    return (uint8_t)((v * 256 + 242) / 243);
}
static void t1_group(const uint8_t *packed, uint8_t *out)  // src/quant/quant.c t1_pack, one group of a tile (72 -> 56 bytes)
{
    uint8_t t[16][16];
    for (int p = 0; p < 16; ++p)
        for (int l = 0; l < 16; ++l) t[p][l] = packed[8 + 16 * (p / 4) + l] >> (2 * (p % 4)) & 3;
    memcpy(out, packed, 4);
    for (int m = 0; m < 3; ++m)
        for (int l = 0; l < 16; ++l) {
            uint8_t d[5];
            for (int k = 0; k < 5; ++k) d[k] = t[5 * m + k][l];
            out[4 + 16 * m + l] = trit_byte(d, 5);
        }
    for (int i = 0; i < 4; ++i) {
        uint8_t d[4];
        for (int k = 0; k < 4; ++k) d[k] = t[15][4 * k + i];
        out[4 + 48 + i] = trit_byte(d, 4);
    }
}
static void pack_matrix(int fmt, const Canon *c, uint8_t *out)
{
    for (unsigned tile = 0; tile < c->rows / 4; ++tile) {
        for (unsigned r = 0; r < 4; ++r) memcpy(out + 2 * r, &c->unit[4 * tile + r], 2);
        out += 8;
        for (unsigned g = 0; g < c->groups; ++g, out += GB[fmt]) {
            uint8_t t[136];
            if (fmt <= T2) pack_affine(c, tile, g, PBITS[fmt], out);
            else if (fmt == T2S || fmt == SP) {
                pack_affine(c, tile, g, 2, t);
                memcpy(out, t, 4), memcpy(out + 4, t + 8, 64);
                if (fmt == SP)
                    for (unsigned r = 0; r < 4; ++r) {
                        const uint16_t *k = &c->corr[((4 * tile + r) * c->groups + g) * 2];
                        const uint32_t w = k[0] | (uint32_t)k[1] << 16;
                        memcpy(out + 68 + 4 * r, &w, 4);
                    }
            } else if (fmt == T16) {
                pack_affine(c, tile, g, 2, t);
                t1_group(t, out);
            } else {  // BP: positive and negative masks per row, bit j = column j
                for (unsigned r = 0; r < 4; ++r) {
                    const unsigned row = 4 * tile + r;
                    uint64_t pm = 0, nm = 0;
                    for (unsigned j = 0; j < 64; ++j) {
                        const unsigned code = c->code[(size_t)row * c->cols + g * 64 + j];
                        pm |= (uint64_t)(code == 2) << j, nm |= (uint64_t)(code == 0) << j;
                    }
                    out[r] = c->sc[row * c->groups + g];
                    memcpy(out + 4 + 8 * r, &pm, 8), memcpy(out + 36 + 8 * r, &nm, 8);
                }
            }
        }
    }
}

// Reference: dequantized weight (unit * scale * (code - zero / 2), plus sparse corrections) times the dequantized int8
// activation, in double. den is the sum of the absolute terms of the affine decomposition (the error scale).
static void ref_matrix(const Canon *c, bool corr, const int8_t *xq, const float *xs, unsigned T, double *out, double *den)
{
    const unsigned G = c->groups;
    for (unsigned t = 0; t < T; ++t)
        for (unsigned r = 0; r < c->rows; ++r) {
            double acc = 0, d = 0;
            const double unit = b2h(c->unit[r]);
            for (unsigned g = 0; g < G; ++g) {
                const double scale = unit * c->sc[r * G + g], z = c->zero[r * G + g] * 0.5, as = xs[t * G + g];
                const int8_t *x = xq + (size_t)t * c->cols + g * 64;
                const uint8_t *code = c->code + (size_t)r * c->cols + g * 64;
                for (unsigned j = 0; j < 64; ++j) {
                    acc += scale * (code[j] - z) * (x[j] * as);
                    d += fabs(scale * code[j] * x[j] * as) + fabs(scale * z * x[j] * as);
                }
                if (corr)
                    for (unsigned h = 0; h < 2; ++h) {
                        const unsigned k = c->corr[(r * G + g) * 2 + h], idx = 32 * h + (k & 31);
                        const int v = (int)((k >> 5) & 255) - ((k >> 5) & 128 ? 256 : 0);
                        acc += scale * (v / 64.0) * (x[idx] * as), d += fabs(scale * (v / 64.0) * x[idx] * as);
                    }
            }
            out[(size_t)t * c->rows + r] = acc, den[(size_t)t * c->rows + r] = d;
        }
}

/* ---------- Metal plumbing ---------- */
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> lib;
static NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *psos;

static NSString *slurp(NSString *p)
{
    NSError *e = nil;
    NSString *s = [NSString stringWithContentsOfFile:p encoding:NSUTF8StringEncoding error:&e];
    if (!s) { fprintf(stderr, "cannot read %s\n", p.UTF8String); exit(1); }
    return s;
}
static void open_metal(NSString *repo)
{
    dev = MTLCreateSystemDefaultDevice();
    queue = [dev newCommandQueue];
    NSString *hdr = [slurp([repo stringByAppendingString:@"/runtime/metal_experts.h"]) stringByReplacingOccurrencesOfString:@"#pragma once" withString:@""];
    NSString *prod = [slurp([repo stringByAppendingString:@"/runtime/metal_experts.metal"]) stringByReplacingOccurrencesOfString:@"#include \"metal_experts.h\"" withString:hdr];
    NSString *src = [prod stringByAppendingString:slurp([repo stringByAppendingString:@"/bench/ternmetal.metal"])];
    MTLCompileOptions *o = [MTLCompileOptions new];
    o.languageVersion = MTLLanguageVersion3_1;
    o.mathMode = MTLMathModeSafe;  // production builds with -fno-fast-math
    NSError *e = nil;
    lib = [dev newLibraryWithSource:src options:o error:&e];
    if (!lib) { fprintf(stderr, "metal compile failed: %s\n", e.localizedDescription.UTF8String); exit(1); }
    psos = [NSMutableDictionary new];
}
static id<MTLComputePipelineState> pso_for(const char *kernel_name)
{
    NSString *n = @(kernel_name);
    id<MTLComputePipelineState> p = psos[n];
    if (p) return p;
    id<MTLFunction> f = [lib newFunctionWithName:n];
    NSError *e = nil;
    if (f) p = [dev newComputePipelineStateWithFunction:f error:&e];
    if (!p) { fprintf(stderr, "no pipeline %s\n", kernel_name); exit(1); }
    psos[n] = p;
    return p;
}
static const char *kernel_for(const Variant *v, unsigned T)
{
    return v->kind == K_PROD ? (T == 1 ? "affine_expert_project" : "affine_expert_project_pair") : v->kname;
}

static unsigned HIDDEN = 2048, INTER = 512, MAXT = 256;
typedef struct { id<MTLBuffer> buf; size_t off[3], sz[3], total, stride; unsigned nexp; } Pool;
static id<MTLBuffer> q1, s1, q2, s2, outb[3];  // activations (hidden cols for gate/up, inter cols for down) and outputs
static void mat_shape(int m, unsigned *R, unsigned *C) { *R = m < 2 ? INTER : HIDDEN, *C = m < 2 ? HIDDEN : INTER; }

static void fill_acts(int8_t *q, float *sc, struct metal_expert_stats *st, unsigned T, unsigned cols)
{
    const unsigned G = cols / 64;
    for (unsigned t = 0; t < T; ++t)
        for (unsigned g = 0; g < G; ++g) {
            int sum = 0;
            for (unsigned j = 0; j < 64; ++j) q[(size_t)t * cols + g * 64 + j] = (int8_t)((int)(rnd() % 255) - 127);
            sc[t * G + g] = 0.002f + 0.02f * (float)urand();
            if (t == 0 && g == 2) sc[t * G + g] = 0, memset(q + (size_t)t * cols + g * 64, 0, 64);  // zero activation group
            if (t == 1) sc[t * G + g] = 0, memset(q + (size_t)t * cols, 0, cols);                  // zero activation token
            for (unsigned j = 0; j < 64; ++j) sum += q[(size_t)t * cols + g * 64 + j];
            st[t * G + g] = (struct metal_expert_stats){sc[t * G + g], sc[t * G + g] * (float)sum, 0};
        }
}

// Dispatch geometry per kernel family. The production family uses threadExecutionWidth threads per group.
static void encode_expert(id<MTLComputeCommandEncoder> enc, const Variant *v, unsigned T, const Pool *p, size_t expert)
{
    id<MTLComputePipelineState> ps = pso_for(kernel_for(v, T));
    [enc setComputePipelineState:ps];
    const int tk = vtk(v, T);
    for (int m = 0; m < 3; ++m) {
        unsigned R, C;
        mat_shape(m, &R, &C);
        const struct metal_expert_args a = {R, C, T, PBITS[v->fmt], 0, 0};
        [enc setBuffer:p->buf offset:expert * p->stride + p->off[m] atIndex:0];
        [enc setBuffer:m < 2 ? q1 : q2 offset:0 atIndex:1];
        [enc setBuffer:m < 2 ? q1 : q2 offset:0 atIndex:2];
        [enc setBuffer:m < 2 ? s1 : s2 offset:0 atIndex:3];
        [enc setBuffer:outb[m] offset:0 atIndex:4];
        [enc setBytes:&a length:sizeof a atIndex:5];
        const NSUInteger w = ps.threadExecutionWidth;
        if (v->kind == K_WIDE) [enc dispatchThreadgroups:MTLSizeMake(R / 4, T / tk, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        else if (v->kind == K_BPS) [enc dispatchThreadgroups:MTLSizeMake(R, T, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        else [enc dispatchThreadgroups:MTLSizeMake((R + w - 1) / w, (T + tk - 1) / tk, 1) threadsPerThreadgroup:MTLSizeMake(w, 1, 1)];
    }
}

static Canon canon[3][3];  // [matrix][0: Q4 affine, 1: Q3 affine, 2: ternary]
static int canon_of(int fmt) { return fmt == Q4 ? 0 : fmt == Q3 ? 1 : 2; }

static Pool make_pool(int fmt, size_t want_bytes, unsigned min_experts)
{
    Pool p = {0};
    size_t off = 0;
    for (int m = 0; m < 3; ++m) {
        unsigned R, C;
        mat_shape(m, &R, &C);
        p.off[m] = off, p.sz[m] = matrix_bytes(fmt, R, C), off += (p.sz[m] + 15) & ~(size_t)15;
    }
    p.total = off, p.stride = (off + 255) & ~(size_t)255;
    p.nexp = (unsigned)((want_bytes + p.total - 1) / p.total);
    if (p.nexp < min_experts) p.nexp = min_experts;
    p.buf = [dev newBufferWithLength:p.stride * p.nexp options:MTLResourceStorageModeShared];
    uint8_t *base = p.buf.contents;
    for (int m = 0; m < 3; ++m) pack_matrix(fmt, &canon[m][canon_of(fmt)], base + p.off[m]);
    // distinct addresses are what the DRAM regime needs; the bytes of the copies are identical
    for (unsigned e = 1; e < p.nexp; ++e) memcpy(base + e * p.stride, base, p.total);
    return p;
}

/* ---------- correctness ---------- */
typedef struct { char name[48]; int fmt, matrix; unsigned T; double maxabs, maxrel; bool pass; } Corr;
static Corr CR[4096];
static int NCR;
static bool failed[96];
static double *refv[3], *refd[3];
static float *xs1, *xs2;  // per-group activation scales of the two activation buffers

static void correctness(int fmt, const Pool *p, double tol)
{
    const unsigned CT[3] = {1, 3, 16};
    for (int vi = 0; vi < NV; ++vi) {
        const Variant *v = &V[vi];
        if (v->fmt != fmt) continue;
        for (int e = 0; e < 2; ++e)
            for (unsigned ti = 0; ti < 3; ++ti) {
                const unsigned T = CT[ti];
                if (T == 3 && v->kind != K_PROD) continue;
                if (!valid(v, T, 8)) continue;
                memset(outb[0].contents, 0xFF, outb[0].length), memset(outb[1].contents, 0xFF, outb[1].length), memset(outb[2].contents, 0xFF, outb[2].length);
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                encode_expert(enc, v, T, p, e ? p->nexp - 1 : 0);
                [enc endEncoding], [cb commit], [cb waitUntilCompleted];
                for (int m = 0; m < 3; ++m) {
                    unsigned R, C;
                    mat_shape(m, &R, &C);
                    const float *gpu = outb[m].contents;
                    double maxabs = 0, maxrel = 0;
                    for (size_t i = 0; i < (size_t)T * R; ++i) {
                        const double err = fabs((double)gpu[i] - refv[m][i]);
                        const double rel = err == 0 ? 0 : err / (refd[m][i] + 1e-30);
                        if (!(err <= maxabs)) maxabs = err;  // NaN (unwritten 0xFF fill) propagates
                        if (!(rel <= maxrel)) maxrel = rel;
                    }
                    Corr *c = &CR[NCR++];
                    snprintf(c->name, 48, "%s", v->name);
                    c->fmt = fmt, c->matrix = m, c->T = T, c->maxabs = maxabs, c->maxrel = maxrel, c->pass = maxrel <= tol;
                    if (!c->pass) failed[vi] = true;
                }
            }
    }
}

static void build_refs(int fmt, unsigned T)  // reference for the first T tokens of the activation buffers, fmt selects canon+corr
{
    for (int m = 0; m < 3; ++m) {
        unsigned R, C;
        mat_shape(m, &R, &C);
        free(refv[m]), free(refd[m]);
        refv[m] = malloc((size_t)T * R * 8), refd[m] = malloc((size_t)T * R * 8);
        ref_matrix(&canon[m][canon_of(fmt)], fmt == SP, m < 2 ? (int8_t *)q1.contents : (int8_t *)q2.contents,
                   m < 2 ? xs1 : xs2, T, refv[m], refd[m]);
    }
}

/* ---------- timing ---------- */
typedef struct { double med, min, max; } St;
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }
static St stats_of(double *a, int n)
{
    qsort(a, n, sizeof *a, cmpd);
    return (St){n % 2 ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]), a[0], a[n - 1]};
}
static double now_us(void)
{
    static mach_timebase_info_data_t tb;
    if (!tb.denom) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * tb.numer / tb.denom / 1e3;
}
typedef struct { int vi, regime, recheck; unsigned T; St thr, gpu1, wall1, wall1_enc; double bytes; } Tim;  // us per expert
static Tim TM[2048];
static int NTM;
static St noop_gpu, noop_wall, noop_wall_enc;
static int REPS = 21, WARM = 3, LREPS = 101;

// N experts in one command buffer, GPU time per expert. dram: successive distinct experts, else expert 0 every time.
static double gpu_batch(const Variant *v, unsigned T, const Pool *p, int N, unsigned *cursor, bool dram)
{
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    for (int i = 0; i < N; ++i) {
        encode_expert(enc, v, T, p, dram ? (*cursor + i) % p->nexp : 0);
    }
    if (dram) *cursor = (*cursor + N) % p->nexp;
    [enc endEncoding], [cb commit], [cb waitUntilCompleted];
    return (cb.GPUEndTime - cb.GPUStartTime) * 1e6 / N;
}
// One expert per command buffer: GPU time, commit->completion wall time, and encode+commit+completion wall time.
static void latency1(const Variant *v, unsigned T, const Pool *p, unsigned *cursor, bool dram, double *gpu, double *wall, double *wall_enc)
{
    const double t0 = now_us();
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    encode_expert(enc, v, T, p, dram ? (*cursor)++ % p->nexp : 0);
    [enc endEncoding];
    const double t1 = now_us();
    [cb commit], [cb waitUntilCompleted];
    const double t2 = now_us();
    *gpu = (cb.GPUEndTime - cb.GPUStartTime) * 1e6, *wall = t2 - t1, *wall_enc = t2 - t0;
}
static void bench_noop(void)
{
    id<MTLBuffer> b = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    double *g = malloc(LREPS * 8), *w = malloc(LREPS * 8), *we = malloc(LREPS * 8);
    for (int i = -WARM; i < LREPS; ++i) {
        const double t0 = now_us();
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso_for("noop")];
        [enc setBuffer:b offset:0 atIndex:0];
        for (int k = 0; k < 3; ++k) [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        const double t1 = now_us();
        [cb commit], [cb waitUntilCompleted];
        const double t2 = now_us();
        if (i >= 0) g[i] = (cb.GPUEndTime - cb.GPUStartTime) * 1e6, w[i] = t2 - t1, we[i] = t2 - t0;
    }
    noop_gpu = stats_of(g, LREPS), noop_wall = stats_of(w, LREPS), noop_wall_enc = stats_of(we, LREPS);
    free(g), free(w), free(we);
}

static void time_variants(int fmt, const Pool *p, int quick, int recheck)
{
    static const unsigned TS[4] = {1, 16, 64, 256};
    static const int NB[4] = {128, 64, 32, 16};  // experts per command buffer
    double *a = malloc(512 * 8), *b = malloc(512 * 8), *c = malloc(512 * 8);
    for (int vi = 0; vi < NV; ++vi) {
        const Variant *v = &V[vi];
        if (v->fmt != fmt || failed[vi] || (recheck && v->kind != K_PROD)) continue;
        for (int regime = 0; regime < 2; ++regime)
            for (int ti = 0; ti < 4; ++ti) {
                const unsigned T = TS[ti];
                if (!valid(v, T, 8) || (quick && T > 16)) continue;
                unsigned cursor = 0;
                Tim *t = &TM[NTM++];
                t->vi = vi, t->recheck = recheck, t->regime = regime, t->T = T, t->bytes = (double)p->total;
                for (int r = -WARM; r < REPS; ++r) {
                    const double x = gpu_batch(v, T, p, NB[ti], &cursor, regime == 1);
                    if (r >= 0) a[r] = x;
                }
                t->thr = stats_of(a, REPS);
                for (int r = -WARM; r < LREPS; ++r) {
                    double g, w, we;
                    latency1(v, T, p, &cursor, regime == 1, &g, &w, &we);
                    if (r >= 0) a[r] = g, b[r] = w, c[r] = we;
                }
                t->gpu1 = stats_of(a, LREPS), t->wall1 = stats_of(b, LREPS), t->wall1_enc = stats_of(c, LREPS);
                printf("%s%-22s %-5s T=%-3u  thr %8.1f us/exp (%.1f..%.1f)  1x gpu %8.1f  wall %8.1f us\n", recheck ? "[recheck] " : "", v->name, regime ? "dram" : "cache",
                       T, t->thr.med, t->thr.min, t->thr.max, t->gpu1.med, t->wall1.med);
                fflush(stdout);
            }
    }
    free(a), free(b), free(c);
}

/* ---------- output ---------- */
static void json_st(FILE *f, const char *k, St s) { fprintf(f, "\"%s\":{\"median\":%.3f,\"min\":%.3f,\"max\":%.3f}", k, s.med, s.min, s.max); }
static double fmt_bytes[NFMT], fmt_total[NFMT];
static void write_json(const char *path, double tol)
{
    FILE *f = fopen(path, "w");
    fprintf(f, "{\"device\":\"%s\",\"hidden\":%u,\"inter\":%u,\"reps\":%d,\"latency_reps\":%d,\"correctness_tolerance_rel\":%g,\n", dev.name.UTF8String,
            HIDDEN, INTER, REPS, LREPS, tol);
    fprintf(f, "\"units\":\"microseconds per expert (gate+up+down); thr = N experts in one command buffer, GPU timestamps; "
               "gpu1/wall1 = one expert per command buffer (wall1 excludes encoding, wall1_enc includes it)\",\n");
    fprintf(f, "\"noop_3_dispatches\":{"), json_st(f, "gpu", noop_gpu), fprintf(f, ","), json_st(f, "wall", noop_wall), fprintf(f, ","),
        json_st(f, "wall_enc", noop_wall_enc), fprintf(f, "},\n\"formats\":{");
    for (int i = 0; i < NFMT; ++i) {
        const double w = 3.0 * INTER * HIDDEN;
        fprintf(f, "%s\"%s\":{\"group_bytes\":%u,\"bytes_per_expert\":%.0f,\"bits_per_weight\":%.4f}", i ? "," : "", FN[i], GB[i], fmt_bytes[i], 8 * fmt_bytes[i] / w);
    }
    fprintf(f, "},\n\"correctness\":[\n");
    for (int i = 0; i < NCR; ++i)
        fprintf(f, "%s{\"variant\":\"%s\",\"matrix\":%d,\"tokens\":%u,\"max_abs\":%.6g,\"max_rel\":%.6g,\"pass\":%s}", i ? ",\n" : "", CR[i].name, CR[i].matrix,
                CR[i].T, CR[i].maxabs, CR[i].maxrel, CR[i].pass ? "true" : "false");
    fprintf(f, "],\n\"timing\":[\n");
    for (int i = 0; i < NTM; ++i) {
        const Tim *t = &TM[i];
        fprintf(f, "%s{\"variant\":\"%s\",\"recheck\":%s,\"regime\":\"%s\",\"tokens\":%u,\"bytes_per_expert\":%.0f,", i ? ",\n" : "", V[t->vi].name, t->recheck ? "true" : "false", t->regime ? "dram" : "cache", t->T, t->bytes);
        json_st(f, "thr", t->thr), fprintf(f, ","), json_st(f, "gpu1", t->gpu1), fprintf(f, ","), json_st(f, "wall1", t->wall1), fprintf(f, ","),
            json_st(f, "wall1_enc", t->wall1_enc);
        fprintf(f, ",\"thr_GBps\":%.2f}", t->bytes / (t->thr.med * 1e3));
    }
    fprintf(f, "]}\n");
    fclose(f);
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        if (argc < 2) { fprintf(stderr, "usage: ternmetal check|bench [--quick] [--out file] [--hidden N --inter N --dram-mb N --reps N]\n"); return 1; }
        const bool bench = !strcmp(argv[1], "bench");
        bool quick = false;
        const char *out = "metal_results.json";
        size_t dram_mb = 512;
        for (int i = 2; i < argc; ++i) {
            if (!strcmp(argv[i], "--quick")) quick = true, dram_mb = 64, REPS = 5, LREPS = 21, WARM = 1;
            else if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
            else if (!strcmp(argv[i], "--hidden") && i + 1 < argc) HIDDEN = (unsigned)atoi(argv[++i]);
            else if (!strcmp(argv[i], "--inter") && i + 1 < argc) INTER = (unsigned)atoi(argv[++i]);
            else if (!strcmp(argv[i], "--dram-mb") && i + 1 < argc) dram_mb = (size_t)atoi(argv[++i]);
            else if (!strcmp(argv[i], "--reps") && i + 1 < argc) REPS = atoi(argv[++i]);
        }
        if (HIDDEN % 64 || INTER % 64) { fprintf(stderr, "shapes must be multiples of 64\n"); return 1; }
        if (!bench) dram_mb = 0;
        open_metal(@".");
        build_variants();
        const double tol = 1e-6;
        // activations: 256 tokens max for timing; the first 16 are the correctness set
        q1 = [dev newBufferWithLength:(size_t)MAXT * HIDDEN options:MTLResourceStorageModeShared];
        q2 = [dev newBufferWithLength:(size_t)MAXT * INTER options:MTLResourceStorageModeShared];
        s1 = [dev newBufferWithLength:(size_t)MAXT * HIDDEN / 64 * sizeof(struct metal_expert_stats) options:MTLResourceStorageModeShared];
        s2 = [dev newBufferWithLength:(size_t)MAXT * INTER / 64 * sizeof(struct metal_expert_stats) options:MTLResourceStorageModeShared];
        outb[0] = [dev newBufferWithLength:(size_t)MAXT * INTER * 4 options:MTLResourceStorageModeShared];
        outb[1] = [dev newBufferWithLength:(size_t)MAXT * INTER * 4 options:MTLResourceStorageModeShared];
        outb[2] = [dev newBufferWithLength:(size_t)MAXT * HIDDEN * 4 options:MTLResourceStorageModeShared];
        xs1 = malloc((size_t)MAXT * HIDDEN / 64 * 4), xs2 = malloc((size_t)MAXT * INTER / 64 * 4);
        fill_acts(q1.contents, xs1, s1.contents, MAXT, HIDDEN);
        fill_acts(q2.contents, xs2, s2.contents, MAXT, INTER);
        for (int m = 0; m < 3; ++m) {
            unsigned R, C;
            mat_shape(m, &R, &C);
            canon[m][0] = gen_canon(R, C, 4), canon[m][1] = gen_canon(R, C, 3), canon[m][2] = gen_canon(R, C, 0);
        }
        bench_noop();
        for (int fmt = 0; fmt < NFMT; ++fmt) {
            Pool p = make_pool(fmt, dram_mb << 20, 2);
            fmt_bytes[fmt] = (double)(p.sz[0] + p.sz[1] + p.sz[2]), fmt_total[fmt] = (double)p.total;
            build_refs(fmt, 16);
            correctness(fmt, &p, tol);
            int nfail = 0, ncheck = 0;
            for (int i = 0; i < NCR; ++i)
                if (CR[i].fmt == fmt) ncheck++, nfail += !CR[i].pass;
            printf("%s: %.0f bytes/expert (%.3f bits/weight), %u experts in pool (%.0f MB), correctness %d/%d pass\n", FN[fmt], fmt_bytes[fmt],
                   8 * fmt_bytes[fmt] / (3.0 * INTER * HIDDEN), p.nexp, (double)p.stride * p.nexp / 1048576, ncheck - nfail, ncheck);
            for (int i = 0; i < NCR; ++i)
                if (CR[i].fmt == fmt && !CR[i].pass) printf("  FAIL %s matrix %d T=%u maxrel %.3g maxabs %.3g\n", CR[i].name, CR[i].matrix, CR[i].T, CR[i].maxrel, CR[i].maxabs);
            if (bench) time_variants(fmt, &p, quick, 0);
        }
        if (bench) {  // drift check: the production Q4 kernel again after every other format
            Pool p = make_pool(Q4, dram_mb << 20, 2);
            time_variants(Q4, &p, quick, 1);
        }
        if (bench) write_json(out, tol);
        double worst = 0;
        for (int i = 0; i < NCR; ++i) if (CR[i].pass && CR[i].maxrel > worst) worst = CR[i].maxrel;
        printf("worst passing max_rel error %.3g (tolerance %g)\n", worst, tol);
    }
    return 0;
}
