// BF16 matrices as stored (lower's STORE_BF16: the small matrices a recipe keeps as the checkpoint has them, such as a
// sigmoid router, relative-bias, sink, dynamic-convolution and message-gate projections) and F32 vectors (STORE_F32):
// their products on the pool, a dot product per token and row on NEON, or for a block of sme_tokens tokens and more
// FP32 outer products on SME, the rows widened exactly (other sums' order than NEON's, so other last bits). Included by
// native.c, one translation unit.

static const uint16_t *bf16_rows(size_t offset) { return (const uint16_t *)(weight_start + offset); }
static const float *vector_f32(size_t offset) { return (const float *)(weight_start + offset); }
static inline float32x4_t bf16x4(const uint16_t *p) { return vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(p), 16)); }
static inline float bf16_float(uint16_t h)
{
    const uint32_t bits = (uint32_t)h << 16;
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

// n % 8 == 0.
static float dot_bf16(const uint16_t *w, const float *x, unsigned n)
{
    float32x4_t s[2] = {vdupq_n_f32(0), vdupq_n_f32(0)};
    for (unsigned i = 0; i < n; i += 8)
        s[0] = vfmaq_f32(s[0], bf16x4(w + i), vld1q_f32(x + i)), s[1] = vfmaq_f32(s[1], bf16x4(w + i + 4), vld1q_f32(x + i + 4));
    return vaddvq_f32(vaddq_f32(s[0], s[1]));
}

// Four rows share each activation load. The two FP32 FMA chains per row and their reduction match dot_bf16.
static void dot_bf16_rows(const uint16_t *w, const float *x, unsigned n, unsigned rows, float *y)
{
    unsigned r = 0;
    for (; r + 4 <= rows; r += 4) {
        float32x4_t sum[4][2] = {0};
        for (unsigned i = 0; i < n; i += 8) {
            const float32x4_t x0 = vld1q_f32(x + i), x1 = vld1q_f32(x + i + 4);
            for (unsigned j = 0; j < 4; ++j) {
                const uint16x8_t b = vld1q_u16(w + (size_t)(r + j) * n + i);
                const float32x4_t w0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b), 16));
                const float32x4_t w1 = vreinterpretq_f32_u32(vshll_high_n_u16(b, 16));
                sum[j][0] = vfmaq_f32(sum[j][0], w0, x0);
                sum[j][1] = vfmaq_f32(sum[j][1], w1, x1);
            }
        }
        for (unsigned j = 0; j < 4; ++j) y[r + j] = vaddvq_f32(vaddq_f32(sum[j][0], sum[j][1]));
    }
    for (; r < rows; ++r) y[r] = dot_bf16(w + (size_t)r * n, x, n);
}

// Four rows by two tokens fit 16 FMA chains in registers. Widen each weight once for both tokens.
static void dot_bf16_token_pair(const uint16_t *w, const float *x, unsigned n, unsigned rows, float *y, unsigned stride)
{
    unsigned r = 0;
    for (; r + 4 <= rows; r += 4) {
        float32x4_t sum[4][2][2] = {0};
        for (unsigned i = 0; i < n; i += 8) {
            const float32x4_t x0 = vld1q_f32(x + i), x1 = vld1q_f32(x + i + 4);
            const float32x4_t next0 = vld1q_f32(x + n + i), next1 = vld1q_f32(x + n + i + 4);
            for (unsigned j = 0; j < 4; ++j) {
                const uint16x8_t b = vld1q_u16(w + (size_t)(r + j) * n + i);
                const float32x4_t w0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b), 16));
                const float32x4_t w1 = vreinterpretq_f32_u32(vshll_high_n_u16(b, 16));
                sum[j][0][0] = vfmaq_f32(sum[j][0][0], w0, x0);
                sum[j][0][1] = vfmaq_f32(sum[j][0][1], w1, x1);
                sum[j][1][0] = vfmaq_f32(sum[j][1][0], w0, next0);
                sum[j][1][1] = vfmaq_f32(sum[j][1][1], w1, next1);
            }
        }
        for (unsigned j = 0; j < 4; ++j) {
            y[r + j] = vaddvq_f32(vaddq_f32(sum[j][0][0], sum[j][0][1]));
            y[stride + r + j] = vaddvq_f32(vaddq_f32(sum[j][1][0], sum[j][1][1]));
        }
    }
    for (; r < rows; ++r) {
        y[r] = dot_bf16(w + (size_t)r * n, x, n);
        y[stride + r] = dot_bf16(w + (size_t)r * n, x + n, n);
    }
}

#ifndef BF16_MAIN
#define BF16_MAIN (512u << 10)  // products of up to this many weights x tokens run on main
#endif
// NEON can share a pool phase across distinct inputs. SME uses one input and its common transpose.
enum { BF16_JOBS = 6 };
struct bf16_job { const uint16_t *weight; const float *input; float *output; unsigned rows; };
static struct {
    unsigned first[BF16_JOBS + 1], cols, T;
    struct bf16_job job[BF16_JOBS];
    float *xt;
    unsigned g32_bits[BF16_JOBS];  // 0 for BF16, otherwise one width per compact projection
} bf;

static void bf16_task(const struct phase *p, unsigned u)
{
    (void)p;
    unsigned k = 0;
    while (u >= bf.first[k + 1]) ++k;
    const struct bf16_job *m = bf.job + k;
    const unsigned begin = (u - bf.first[k]) * 16, end = begin + 16 < m->rows ? begin + 16 : m->rows;
    const uint16_t *w = m->weight + (size_t)begin * bf.cols;
    unsigned t = 0;
    for (; t + 1 < bf.T; t += 2)
        dot_bf16_token_pair(w, m->input + (size_t)t * bf.cols, bf.cols, end - begin,
                            m->output + (size_t)t * m->rows + begin, m->rows);
    if (t < bf.T)
        dot_bf16_rows(w, m->input + (size_t)t * bf.cols, bf.cols, end - begin,
                      m->output + (size_t)t * m->rows + begin);
}

static inline __attribute__((always_inline)) void bf16_neon_units(void (*task)(const struct phase *, unsigned),
                                                                  unsigned units, size_t elements, unsigned tokens)
{
    const double bytes = (double)(elements / tokens) * sizeof(uint16_t);  // elements: rows x cols x tokens
    if (elements <= BF16_MAIN) {
        const uint64_t mark = detail_start(), at = kernel_begin();
        for (unsigned u = 0; u < units; ++u) task(NULL, u);
        detail_end(DETAIL_BF16, mark);
        kernel_end(at, bytes, 2.0 * elements);
    } else {
        struct phase *p = next_phase();
        *p = (struct phase){.task = task, .first = {units}, .task_bytes = bytes, .flops = 2.0 * elements};
        run_pool(p);
    }
}

static void bf16_neon(unsigned count, const struct bf16_job *jobs, unsigned cols, unsigned T)
{
    bf.cols = cols, bf.T = T, bf.first[0] = 0;
    size_t elements = 0;
    for (unsigned k = 0; k < count; ++k) {
        bf.job[k] = jobs[k];
        bf.first[k + 1] = bf.first[k] + (jobs[k].rows + 15) / 16;
        elements += (size_t)jobs[k].rows * cols * T;
    }
    bf16_neon_units(bf16_task, bf.first[count], elements, T);
}

#if SME_PREFILL
// st[n][r] = sum over d < depth of kt[d][n] qt[d][r], n < keys (whole 32s), r < 32: kt rows stride apart, qt 32 wide.
__arm_locally_streaming __arm_new("za") static void sme_outer(const float *kt, unsigned stride, const float *qt,
                                                           unsigned keys, float (*st)[32], unsigned depth)
{
    const svbool_t all = svptrue_b32();
    for (unsigned n0 = 0; n0 < keys; n0 += 32) {
        svzero_za();
        for (unsigned d = 0; d < depth; ++d) {
            svfloat32_t k0 = svld1_f32(all, kt + (size_t)d * stride + n0), k1 = svld1_f32(all, kt + (size_t)d * stride + n0 + 16);
            svfloat32_t q0 = svld1_f32(all, qt + 32 * d), q1 = svld1_f32(all, qt + 32 * d + 16);
            svmopa_za32_f32_m(0, all, all, k0, q0);
            svmopa_za32_f32_m(1, all, all, k1, q0);
            svmopa_za32_f32_m(2, all, all, k0, q1);
            svmopa_za32_f32_m(3, all, all, k1, q1);
        }
        for (unsigned i = 0; i < 16; ++i) {
            svst1_hor_za32(0, i, all, st[n0 + i]);
            svst1_hor_za32(2, i, all, st[n0 + i] + 16);
            svst1_hor_za32(1, i, all, st[n0 + 16 + i]);
            svst1_hor_za32(3, i, all, st[n0 + 16 + i] + 16);
        }
    }
}

// out[j * stride + i] = sum over d < depth of kt[32 d + i] qt[32 d + j], i < rows, j < tokens (rows, tokens <= 32): one tile of
// 32 weight rows and 32 tokens. The sums are sme_outer's, in its order; ZA's vertical slices (one token, the rows along it)
// go straight to the output rows, with no staging tile and no scalar scatter.
__arm_locally_streaming __arm_new("za") static void sme_tile_store(const float *kt, const float *qt, unsigned depth, float *out,
                                                                size_t stride, unsigned rows, unsigned tokens)
{
    const svbool_t all = svptrue_b32();
    svzero_za();
    for (unsigned d = 0; d < depth; ++d) {
        svfloat32_t k0 = svld1_f32(all, kt + 32 * (size_t)d), k1 = svld1_f32(all, kt + 32 * (size_t)d + 16);
        svfloat32_t q0 = svld1_f32(all, qt + 32 * (size_t)d), q1 = svld1_f32(all, qt + 32 * (size_t)d + 16);
        svmopa_za32_f32_m(0, all, all, k0, q0);
        svmopa_za32_f32_m(1, all, all, k1, q0);
        svmopa_za32_f32_m(2, all, all, k0, q1);
        svmopa_za32_f32_m(3, all, all, k1, q1);
    }
    const svbool_t low = svwhilelt_b32_u32(0, rows), high = svwhilelt_b32_u32(16, rows);
    for (unsigned j = 0; j < 16 && j < tokens; ++j) {
        svst1_ver_za32(0, j, low, out + j * stride);
        svst1_ver_za32(1, j, high, out + j * stride + 16);
    }
    for (unsigned j = 0; j < 16 && 16 + j < tokens; ++j) {
        svst1_ver_za32(2, j, low, out + (16 + j) * stride);
        svst1_ver_za32(3, j, high, out + (16 + j) * stride + 16);
    }
}

// a[0..3] <- the transpose of the 4 x 4 block they hold.
static inline void transpose4(float32x4_t a[4])
{
    const float64x2_t t0 = vreinterpretq_f64_f32(vtrn1q_f32(a[0], a[1])), t1 = vreinterpretq_f64_f32(vtrn2q_f32(a[0], a[1]));
    const float64x2_t t2 = vreinterpretq_f64_f32(vtrn1q_f32(a[2], a[3])), t3 = vreinterpretq_f64_f32(vtrn2q_f32(a[2], a[3]));
    a[0] = vreinterpretq_f32_f64(vtrn1q_f64(t0, t2)), a[1] = vreinterpretq_f32_f64(vtrn1q_f64(t1, t3));
    a[2] = vreinterpretq_f32_f64(vtrn2q_f64(t0, t2)), a[3] = vreinterpretq_f32_f64(vtrn2q_f64(t1, t3));
}

// The input transposed per tile of 32 tokens: xt[tile][column][32], tokens past T zero. Groups of 4 tokens by 4 columns go
// through registers; the group that straddles T is written value by value.
static void bf16_transpose_task(const struct phase *p, unsigned tile)
{
    (void)p;
    float *out = bf.xt + (size_t)tile * bf.cols * 32;
    const float *x = bf.job[0].input;
    for (unsigned r = 0; r < 32; r += 4) {
        const unsigned t = 32 * tile + r;
        if (t + 4 <= bf.T) {
            for (unsigned c = 0; c < bf.cols; c += 4) {
                float32x4_t v[4];
                for (unsigned j = 0; j < 4; ++j) v[j] = vld1q_f32(x + (size_t)(t + j) * bf.cols + c);
                transpose4(v);
                for (unsigned j = 0; j < 4; ++j) vst1q_f32(out + (size_t)(c + j) * 32 + r, v[j]);
            }
            continue;
        }
        for (unsigned c = 0; c < bf.cols; ++c)
            for (unsigned j = 0; j < 4; ++j) out[(size_t)c * 32 + r + j] = t + j < bf.T ? x[(size_t)(t + j) * bf.cols + c] : 0;
    }
}

// panel[c][i] = the widened w[i][c] for i < rows, 0 for rows <= i < 32 (cols % 8 == 0): 4 rows by 8 columns at a time,
// widened and transposed in registers.
static void bf16_panel(float *panel, const uint16_t *w, unsigned cols, unsigned rows)
{
    unsigned i = 0;
    for (; i + 4 <= rows; i += 4)
        for (unsigned c = 0; c < cols; c += 8) {
            float32x4_t lo[4], hi[4];
            for (unsigned j = 0; j < 4; ++j) {
                const uint16x8_t b = vld1q_u16(w + (size_t)(i + j) * cols + c);
                lo[j] = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b), 16));
                hi[j] = vreinterpretq_f32_u32(vshll_high_n_u16(b, 16));
            }
            transpose4(lo), transpose4(hi);
            for (unsigned j = 0; j < 4; ++j) {
                vst1q_f32(panel + (size_t)(c + j) * 32 + i, lo[j]);
                vst1q_f32(panel + (size_t)(c + 4 + j) * 32 + i, hi[j]);
            }
        }
    for (; i < rows; ++i)
        for (unsigned c = 0; c < cols; ++c) panel[(size_t)c * 32 + i] = bf16_float(w[(size_t)i * cols + c]);
    for (; i % 4; ++i)
        for (unsigned c = 0; c < cols; ++c) panel[(size_t)c * 32 + i] = 0;
    for (; i < 32; i += 4)
        for (unsigned c = 0; c < cols; ++c) vst1q_f32(panel + (size_t)c * 32 + i, vdupq_n_f32(0));
}

#if MODEL_COMPACT_HYPER
static void g32_panel(float *panel, const struct bf16_job *m, unsigned r0, unsigned rows, unsigned bits);
// Even a single 32-token tile can keep the pool busy quantizing a wide input.
enum { G32_TRANSPOSE_COLS = 256 };
static unsigned g32_chunks(void) { return (bf.cols + G32_TRANSPOSE_COLS - 1) / G32_TRANSPOSE_COLS; }
static void g32_transpose_task(const struct phase *p, unsigned unit);
#endif

// One 32-row panel: widened and transposed once (rows past the matrix zero), then every token tile.
static void bf16_sme_task(const struct phase *p, unsigned u)
{
    (void)p;
    static __thread float *panel;
    static __thread unsigned capacity;
    unsigned k = 0;
    while (u >= bf.first[k + 1]) ++k;
    const struct bf16_job *m = bf.job + k;
    const unsigned r0 = (u - bf.first[k]) * 32, n = m->rows - r0 < 32 ? m->rows - r0 : 32, cols = bf.cols;
    if (cols > capacity) {
        free(panel);
        panel = aligned_alloc(128, (size_t)cols * 32 * sizeof(float));
        check(panel != NULL, "bf16 allocation failed");
        capacity = cols;
    }
#if MODEL_COMPACT_HYPER
    if (bf.g32_bits[k]) g32_panel(panel, m, r0, n, bf.g32_bits[k]);
    else
#endif
        bf16_panel(panel, m->weight + (size_t)r0 * cols, cols, n);
    for (unsigned t0 = 0; t0 < bf.T; t0 += 32)
        sme_tile_store(panel, bf.xt + (size_t)(t0 / 32) * cols * 32, cols, m->output + (size_t)t0 * m->rows + r0, m->rows, n,
                       bf.T - t0 < 32 ? bf.T - t0 : 32);
}

static void bf16_permanent_peak(size_t *reserved, size_t bytes)
{
    bytes = page_bytes(bytes);
    if (!memory.bounded || bytes <= *reserved) return;
    memory.fixed += bytes - *reserved;
    *reserved = bytes;
    memory_fit();
}

static void panel_multiply(unsigned count, const struct bf16_job *jobs, unsigned cols, unsigned T, const unsigned *bits)
{
    static float *xt;
    static size_t capacity, xt_reserved, panel_reserved;
    const size_t floats = (size_t)(T + 31) / 32 * 32 * cols;
    const size_t panel_bytes = page_bytes((size_t)cols * 32 * sizeof(float));
    bf16_permanent_peak(&panel_reserved, (size_t)(workers + 1) * panel_bytes);
    if (floats > capacity) {
        bf16_permanent_peak(&xt_reserved, floats * sizeof(float));
        free(xt);
        xt = aligned_alloc(128, floats * sizeof(float));
        check(xt != NULL, "bf16 allocation failed");
        capacity = floats;
    }
    double bytes = 0, elements = 0;
    bf.cols = cols, bf.T = T, bf.first[0] = 0, bf.xt = xt;
    for (unsigned k = 0; k < count; ++k) {
        bf.job[k] = jobs[k];
        bf.g32_bits[k] = bits ? bits[k] : 0;
        const double weights = (double)jobs[k].rows * cols;
        elements += weights;
        bytes += bits ? weights / 32 * (2 + 4 * bits[k]) : weights * sizeof(uint16_t);
        bf.first[k + 1] = bf.first[k] + (jobs[k].rows + 31) / 32;
    }
#if MODEL_COMPACT_HYPER
    if (bits) tasks(g32_transpose_task, ((T + 31) / 32) * g32_chunks());
    else
#endif
        tasks(bf16_transpose_task, (T + 31) / 32);
    struct phase *p = next_phase();  // tasks(bf16_sme_task, ...) with the weight bytes and multiply-adds
    *p = (struct phase){.task = bf16_sme_task, .first = {bf.first[count]}, .task_bytes = bytes,
                        .flops = 2.0 * elements * T};
    run_pool(p);
}
#endif

#if SME_PREFILL
// MODEL_SME_SHARED (on by default, =0 for NEON): the shared expert's BF16 products (gate, up and its mixing gate, then down) in a prefill pass of SME_TOKENS
// tokens or more go through bf16_multiply on SME instead of NEON dot products. The sums come in another order, so other last
// bits: on by default where there is SME. Decode and passes under SME_TOKENS tokens stay on NEON. PLE's key and value products are not included:
// ple_inject issues them in chunks of NGRAM_PUBLISHED_TOKENS (16) tokens, under the 32 an SME tile holds and under SME_TOKENS.
static bool sme_shared;
#endif

#if MODEL_GPU_HYBRID
static bool bf16_uses_sme(unsigned T)
{
#if SME_PREFILL
    return use_sme && T >= sme_tokens;
#else
    (void)T;
    return false;
#endif
}
#endif

// y[k] (T x rows[k]) = x (T x cols) times the BF16 matrices at offset[k] (rows[k] x cols), transposed.
static void bf16_multiply(unsigned count, const size_t *offset, const unsigned *rows, float *const *y, const float *x,
                          unsigned cols, unsigned T)
{
#if MODEL_GPU_HYBRID
    if (hybrid_prefill && (hybrid_ops & HYBRID_BF16) && gpu_hybrid_bf16(x, cols, T, count, offset, rows, y, bf16_uses_sme(T))) {
        ++hybrid_bf16_batches;
        return;
    }
#endif
    struct bf16_job jobs[BF16_JOBS];
    for (unsigned k = 0; k < count; ++k) jobs[k] = (struct bf16_job){bf16_rows(offset[k]), x, y[k], rows[k]};
#if SME_PREFILL
    if (use_sme && T >= sme_tokens) {
        panel_multiply(count, jobs, cols, T, NULL);
        return;
    }
#endif
    bf16_neon(count, jobs, cols, T);
}
