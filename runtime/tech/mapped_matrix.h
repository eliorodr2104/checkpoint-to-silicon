// Read-only weight views. Only the current input and one block per worker are widened.
#pragma once
#include "../../src/common/minifloat.h"
#include "../../src/common/util.h"
#include "vmath.h"
#include "group32_kernel.h"
#include "hadamard.h"
#include "tile_format.h"
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <stdlib.h>
#include <string.h>

struct shard { const char *name; size_t size, header; const char *digest; };
struct ref { unsigned file; size_t offset, bytes; };
struct matrix {
    unsigned rows, cols;
    struct ref data, scale;
    bool e8;
    unsigned bits, fit;
    enum { BF, BF_SCALED, MX4, MX8 } format;
};

static const uint8_t **base;
static float fp8_table[256];

static const uint8_t *address(struct ref r);

static float bf(const uint8_t *p, size_t i)
{
    uint16_t hi;
    memcpy(&hi, p + 2*i, 2);
    uint32_t bits = (uint32_t)hi << 16;
    float x;
    memcpy(&x, &bits, 4);
    return x;
}

static float f32(const uint8_t *p, size_t i)
{
    float x;
    memcpy(&x, p + 4*i, 4);
    return x;
}

static void mx_input(const float *x, float *y, unsigned n)
{
    for (unsigned j = 0; j < n; j += 32) {
        float peak = 0;
        for (unsigned i = j; i < j+32; ++i) {
            check(isfinite(x[i]), "nonfinite matrix input");
            peak = fmaxf(peak, fabsf(x[i]));
        }
        float scale = peak ? ldexpf(1, (int)floorf(log2f(peak)) - 8) : 1;
        scale = fmaxf(scale, 0x1p-127f);
        for (unsigned i = j; i < j+32; ++i) y[i] = e4m3_round(x[i] / scale) * scale;
    }
}

struct best { float value; unsigned row; };
static unsigned token_of(unsigned row) { return row; }
#include "draft_rank.h"

// For normals E4M3 keeps three fraction bits. Adding half an ulp minus one plus
// the retained low bit gives ties to even. Subnormals use a fixed step of 2^-9.
static float32x4_t scaled_e4m3(float32x4_t weights, float scale)
{
    float32x4_t x = vdivq_f32(weights, vdupq_n_f32(scale));
    uint32x4_t bits = vreinterpretq_u32_f32(x);
    uint32x4_t odd = vandq_u32(vshrq_n_u32(bits, 20), vdupq_n_u32(1));
    uint32x4_t rounded = vaddq_u32(bits, vaddq_u32(odd, vdupq_n_u32(0x7ffff)));
    float32x4_t normal = vreinterpretq_f32_u32(vandq_u32(rounded, vdupq_n_u32(0xfff00000)));
    float32x4_t tiny = vmulq_n_f32(vrndnq_f32(vmulq_n_f32(x, 512)), 1.0f/512);
    float32x4_t value = vbslq_f32(vcltq_f32(vabsq_f32(x), vdupq_n_f32(0x1p-6f)), tiny, normal);
    return vmaxq_f32(vdupq_n_f32(-448), vminq_f32(value, vdupq_n_f32(448)));
}

static float32x4_t load_bf4(const uint8_t *p)
{
    uint16x4_t bits = vreinterpret_u16_u8(vld1_u8(p));
    return vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(bits), 16));
}

enum { MV_TILE = 64, MAX_BATCH = 8 };
struct mv_job { struct matrix m; const float *x; float *y; struct best *winners; unsigned tokens; const uint8_t *data, *scales; };

static inline float mx_block(const struct mv_job *j, size_t at, float *block)
{
    const struct matrix m = j->m;
    const uint8_t *data = j->data, *scales = j->scales;
    size_t b = at/32;
    float scale = m.e8 ? ldexpf(1, (int)scales[b]-127) : f32(scales, b);
    check(isfinite(scale) && scale > 0, "invalid MX scale");
    if (m.format == MX4) {
        for (unsigned c = 0; c < 16; ++c) {
            uint8_t pair = data[at/2+c];
            block[2*c] = E2M1[pair & 15];
            block[2*c+1] = E2M1[pair >> 4];
        }
    } else if (m.format == MX8) {
        for (unsigned c = 0; c < 32; ++c) block[c] = fp8_table[data[at+c]];
    } else {
        for (unsigned c = 0; c < 32; c += 4)
            vst1q_f32(block+c, scaled_e4m3(load_bf4(data + 2*(at+c)), scale));
    }
    return scale;
}

// Reuse each widened weight tile across the window. Preserve the four FMA lanes and
// their reduction order so the router sees exactly the same logits as single-token decode.
static void sweep_products(const struct mv_job *j, size_t begin, size_t end)
{
    const struct matrix m = j->m;
    enum { R = 4, N = 4 };
    float *tile = checked_malloc((size_t)R*m.cols*sizeof(float));
    for (size_t r = begin; r < end; r += R) {
        unsigned rows = end-r < R ? (unsigned)(end-r) : R;
        for (unsigned k = 0; k < rows; ++k) {
            float *w = tile+k*m.cols;
            size_t at = (r+k)*m.cols;
            if (m.format == BF) {
                for (unsigned i = 0; i < m.cols; i += 4)
                    vst1q_f32(w+i, load_bf4(j->data+2*(at+i)));
            } else {
                for (unsigned i = 0; i < m.cols; i += 32) {
                    float scale = mx_block(j, at+i, w+i);
                    for (unsigned c = i; c < i+32; c += 4)
                        vst1q_f32(w+c, vmulq_n_f32(vld1q_f32(w+c), scale));
                }
            }
        }
        for (unsigned t = 0; t < j->tokens; t += N) {
            unsigned n = j->tokens-t < N ? j->tokens-t : N;
            float32x4_t sum[R][N] = {0};
            for (unsigned i = 0; i < m.cols; i += 4) {
                float32x4_t x[N];
                for (unsigned b = 0; b < N; ++b)
                    x[b] = vld1q_f32(j->x + (size_t)(t+(b<n ? b : 0))*m.cols+i);
                for (unsigned k = 0; k < rows; ++k) {
                    float32x4_t w = vld1q_f32(tile+k*m.cols+i);
                    for (unsigned b = 0; b < N; ++b) sum[k][b] = vfmaq_f32(sum[k][b], w, x[b]);
                }
            }
            for (unsigned k = 0; k < rows; ++k)
                for (unsigned b = 0; b < n; ++b) {
                    float score = vaddvq_f32(sum[k][b]);
                    check(isfinite(score), "nonfinite matrix product");
                    j->y[(size_t)(t+b)*m.rows+r+k] = score;
                }
        }
    }
    free(tile);
}

static inline __attribute__((always_inline)) void mv_kernel(const void *ctx, size_t begin, size_t end, unsigned n)
{
    const struct mv_job *j = ctx;
    const struct matrix m = j->m;
    const uint8_t *data = j->data;
    struct draft_rank rank = {0};
    for (size_t r = begin; r < end; ++r) {
        float32x4_t sum[MAX_BATCH] = {0};
        if (m.format == BF) {
            const uint8_t *row = data + 2*r*m.cols;
            for (unsigned i = 0; i < m.cols; i += 4) {
                float32x4_t w = load_bf4(row + 2*i);
                for (unsigned t = 0; t < n; ++t)
                    sum[t] = vfmaq_f32(sum[t], w, vld1q_f32(j->x + t*m.cols + i));
            }
        } else {
            for (unsigned i = 0; i < m.cols; i += 32) {
                float block[32];
                float scale = mx_block(j, r*m.cols+i, block);
                for (unsigned c = 0; c < 32; c += 4) {
                    float32x4_t w = vmulq_n_f32(vld1q_f32(block+c), scale);
                    for (unsigned t = 0; t < n; ++t)
                        sum[t] = vfmaq_f32(sum[t], w, vld1q_f32(j->x + t*m.cols + i+c));
                }
            }
        }
        for (unsigned t = 0; t < n; ++t) {
            float score = vaddvq_f32(sum[t]);
            check(isfinite(score), "nonfinite matrix product");
            if (j->winners) rank_offer(&rank, 1, (struct best){score, (unsigned)r});
            else j->y[t*m.rows+r] = score;
        }
    }
    if (j->winners) j->winners[begin/MV_TILE] = rank.top[0];
}

static void mv_rows(const void *ctx, size_t begin, size_t end)
{
    const struct mv_job *j = ctx;
    if (j->tokens > MAX_BATCH) sweep_products(j, begin, end);
    else if (j->tokens == 1) mv_kernel(ctx, begin, end, 1);
    else if (j->tokens == MAX_BATCH) mv_kernel(ctx, begin, end, MAX_BATCH);
    else mv_kernel(ctx, begin, end, j->tokens);
}

static void packed_rows(const void *ctx, size_t begin, size_t end)
{
    struct g32_job job = *(const struct g32_job *)ctx;
    for (unsigned left = job.tokens; left; left -= job.tokens) {
        job.tokens = left < MAX_BATCH ? left : MAX_BATCH;
        g32_rows(&job, begin, end);
        job.input += (size_t)job.tokens*job.cols;
        job.scale += (size_t)job.tokens*(job.cols/32);
        job.output += (size_t)job.tokens*job.rows;
    }
}

// Fit independent groups of 64 against the same projection's activation moment.
// The compiler emits the signs of rotation_make(64) once for all such groups.
enum { QUANT_GROUP = 64, MAX_COLS = 32768, BLOCK = 64 };
static signed char column_signs[MAX_COLS];
static void rotation_of(unsigned n, unsigned *block, const signed char **signs)
{
    check(n <= MAX_COLS, "invalid affine width");
    *block = QUANT_GROUP;
    *signs = column_signs;
}
#include "affine_tile.h"

struct affine_job {
    const uint8_t *base;
    const struct activations *in;
    float *out;
    unsigned rows, bits;
};

static void affine_rows(const void *ctx, size_t first, size_t end)
{
    const struct affine_job *j = ctx;
    const struct activations *a = j->in;
    size_t stride = (4 + 8*j->bits)*(a->cols/QUANT_GROUP);
    for (size_t r = first; r < end; r += 4) {
        const uint8_t *tile = j->base+r*stride;
        for (unsigned t = 0; t < a->tokens; t += TILE_TOKENS) {
            unsigned n = a->tokens-t < TILE_TOKENS ? a->tokens-t : TILE_TOKENS;
            float *out = j->out+(size_t)t*j->rows+r;
            if (j->bits == 2) quant_tile_layout(tile, 2, a, t, n, false, out, j->rows, true);
            else quant_tile_layout(tile, 3, a, t, n, false, out, j->rows, true);
        }
    }
}

static void affine_batch(struct matrix m, const float *x, float *y, unsigned n)
{
    static struct activations a;
    check(!(m.rows%4) && (m.bits == 2 || m.bits == 3), "invalid affine matrix");
    struct affine_job j = {address(m.data), &a, y, m.rows, m.bits};
    for (unsigned t = 0; t < n;) {
        unsigned count = n-t < BLOCK ? n-t : BLOCK;
        quant_prepare(&a, x+(size_t)t*m.cols, m.cols, count, false);
        j.out = y+(size_t)t*m.rows;
        parallel_for(m.rows, MV_TILE, &j, affine_rows);
        t += count;
    }
}

static float *moments;
static void capture_moment(struct matrix m, const float *x, unsigned n)
{
    float *h = moments+(size_t)(m.fit-1)*QUANT_GROUP*QUANT_GROUP;
    unsigned rows = n*(m.cols/QUANT_GROUP);
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, QUANT_GROUP, QUANT_GROUP, rows, 1, x, QUANT_GROUP,
                x, QUANT_GROUP, 1, h, QUANT_GROUP);
}

static void mv_batch(struct matrix m, const float *x, float *y, unsigned n)
{
    check(n <= UINT32_MAX/m.cols, "matrix batch too large");
    float *rounded = NULL;
    if (m.format != BF) {
        rounded = checked_malloc((size_t)n*m.cols*sizeof(float));
        mx_input(x, rounded, n*m.cols);
        x = rounded;
    }
    if (moments && m.fit) capture_moment(m, x, n);
    if (m.bits && m.fit) {
        affine_batch(m, x, y, n);
        for (size_t i = 0; i < (size_t)n*m.rows; ++i) check(isfinite(y[i]), "nonfinite affine product");
    } else if (m.bits) {
        size_t count = n*m.cols;
        int8_t *input = checked_malloc(count);
        float *scale = checked_malloc(count/32*sizeof(float));
        g32_pack(x, count/32, input, scale);
        const struct g32_job job = {address(m.data),input,scale,y,m.rows,m.cols,n,m.bits};
        parallel_for(m.rows, MV_TILE, &job, packed_rows);
        for (size_t i = 0; i < (size_t)n*m.rows; ++i) check(isfinite(y[i]), "nonfinite packed product");
        free(input);
        free(scale);
    } else {
        const struct mv_job job = {m,x,y,NULL,n,address(m.data),m.format == BF ? NULL : address(m.scale)};
        parallel_for(m.rows, MV_TILE, &job, mv_rows);
    }
    free(rounded);
}

static void mv(struct matrix m, const float *x, float *y)
{
    mv_batch(m, x, y, 1);
}

static unsigned greedy_bf(struct matrix m, const float *x)
{
    unsigned tiles = (m.rows+MV_TILE-1)/MV_TILE;
    struct best *winners = checked_malloc(tiles*sizeof(*winners));
    const struct mv_job job = {m,x,NULL,winners,1,address(m.data),NULL};
    parallel_for(m.rows, MV_TILE, &job, mv_rows);
    struct draft_rank result = {0};
    for (unsigned i = 0; i < tiles; ++i) rank_offer(&result, 1, winners[i]);
    free(winners);
    return result.top[0].row;
}
