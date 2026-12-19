// Gated DeltaNet run-time kernels (deltanet.h). Included into the runtime's one translation unit, or by a test.
//
// Decode (T = 1) is bound by the state: dk dv values per value head read and written per token (2 MB FP32 per layer at
// 32 x 128 x 128). One pass: per tile of 32 value columns (one 128-byte line per key row, 16 KB per tile in L1) the
// first sweep reads the old state and accumulates S^T k and S^T q together; then
//     delta = beta (v - e^g S^T k),  o = e^g S^T q + (k . q) delta       (o = S'^T q with S' = e^g S + k delta^T)
// and the second sweep, from L1, writes S' = e^g S + k delta^T. DRAM sees one read and one write of the state.
//
// Prefill: the chunked WY (UT-transform) form of the vendor's torch_chunk_gated_delta_rule and flash-linear-attention's
// chunk_gated_delta_rule, chunks of 64, per value head with the state in L1/L2 across chunks. With gamma the in-chunk
// cumulative g and A[i][j] = beta_i (k_i . k_j) e^(gamma_i - gamma_j) (j < i):
//     [W | U] = (I + A)^-1 [beta e^gamma K | beta V]       forward substitution (half the products of an explicit inverse)
//     Vn = U - W S,   O = (e^gamma Q) S + (Q K^T o D) Vn   D[i][j] = e^(gamma_i - gamma_j), j <= i
//     S  = e^gamma_last S + (e^(gamma_last - gamma) K)^T Vn
// Every exponent is <= 0 (g <= 0), so nothing overflows. Products: NEON register tiles of 4 x 16.
#include "deltanet.h"

#include <string.h>

#include "vmath.h"

static inline unsigned deltanet_width(const struct deltanet_p *p) { return 2 * p->qk_heads * p->dk + p->v_heads * p->dv; }

// Channels [c0, c1) (multiples of 4) of deltanet_conv: every channel has its own taps and ring column, so ranges are
// independent (tokens are not: a token's ring write is a later token's tap).
static void deltanet_conv_channels(const struct deltanet_p *p, const float *weight, float *ring, unsigned position,
                                   const float *in, unsigned T, float *out, unsigned c0, unsigned c1)
{
    const unsigned C = deltanet_conv_width(p), back = p->taps - 1;
    for (unsigned t = 0; t < T; ++t) {
        const unsigned at = position + t;
        float *y = out + (size_t)t * C;
        const float *w = weight + (size_t)back * C, *x = in + (size_t)t * C;
        for (unsigned c = c0; c < c1; c += 4) vst1q_f32(y + c, vmulq_f32(vld1q_f32(w + c), vld1q_f32(x + c)));
        for (unsigned j = 0; j < back; ++j) {  // tap j reads position at - back + j
            if (at + j < back) continue;
            const unsigned q = at - back + j;
            const float *src = q >= position ? in + (size_t)(q - position) * C : ring + (size_t)(q % p->ring) * C;
            w = weight + (size_t)j * C;
            for (unsigned c = c0; c < c1; c += 4)
                vst1q_f32(y + c, vfmaq_f32(vld1q_f32(y + c), vld1q_f32(w + c), vld1q_f32(src + c)));
        }
        for (unsigned c = c0; c < c1; c += 4) vst1q_f32(y + c, tech_silu(vld1q_f32(y + c)));
        memcpy(ring + (size_t)(at % p->ring) * C + c0, x + c0, (c1 - c0) * sizeof(float));
    }
}

static void deltanet_conv(const struct deltanet_p *p, const float *weight, float *ring, unsigned position, const float *in,
                          unsigned T, float *out)
{
    deltanet_conv_channels(p, weight, ring, position, in, T, out, 0, deltanet_conv_width(p));
}

static void deltanet_inputs(const struct deltanet_p *p, const float *a_log, const float *dt_bias, float *qkv, const float *a,
                            const float *b, unsigned T, float *g, float *beta)
{
    const unsigned C = deltanet_width(p);
    for (unsigned t = 0; t < T; ++t) {
        float *row = qkv + (size_t)t * C;
        for (unsigned h = 0; h < 2 * p->qk_heads; ++h) {
            float *x = row + h * p->dk;
            const float scale = (h < p->qk_heads ? 1 / sqrtf((float)p->dk) : 1) / sqrtf(tech_dot(x, x, p->dk) + 1e-6f);
            for (unsigned i = 0; i < p->dk; i += 4) vst1q_f32(x + i, vmulq_n_f32(vld1q_f32(x + i), scale));
        }
        for (unsigned h = 0; h < p->v_heads; ++h) {
            const size_t i = (size_t)t * p->v_heads + h;
            const float x = a[i] + dt_bias[h];
            beta[i] = 1 / (1 + expf(-b[i]));
            g[i] = -expf(a_log[h]) * (x > 20 ? x : log1pf(expf(x)));
        }
    }
}

// The fused step of one value head over a state of FP32 (half false) or FP16 values, tiled (deltanet.h).
#define IDX(i, c) ((size_t)(c) * dk + (size_t)(i) * DELTANET_TILE)
static inline __attribute__((always_inline)) void step_head(const float *q, const float *k, const float *v, float decay,
                                                            float b, void *state, bool half, unsigned dk, unsigned dv, float *o)
{
    float *S32 = state;
    __fp16 *S16 = state;
    const float kq = tech_dot(k, q, dk);
#define LOAD8(s, at) do { if (half) for (unsigned r = 0; r < 4; ++r) { const float16x8_t h = vld1q_f16(S16 + (at) + 8 * r); \
        s[2 * r] = vcvt_f32_f16(vget_low_f16(h)), s[2 * r + 1] = vcvt_high_f32_f16(h); } \
        else for (unsigned r = 0; r < 8; ++r) s[r] = vld1q_f32(S32 + (at) + 4 * r); } while (0)
    for (unsigned c = 0; c < dv; c += 32) {
        float32x4_t memory[8], read[8], s[8];
        for (unsigned r = 0; r < 8; ++r) memory[r] = read[r] = vdupq_n_f32(0);
        for (unsigned i = 0; i < dk; ++i) {
            LOAD8(s, IDX(i, c));
            for (unsigned r = 0; r < 8; ++r) memory[r] = vfmaq_n_f32(memory[r], s[r], k[i]), read[r] = vfmaq_n_f32(read[r], s[r], q[i]);
        }
        float32x4_t delta[8];
        for (unsigned r = 0; r < 8; ++r) {
            delta[r] = vmulq_n_f32(vfmsq_n_f32(vld1q_f32(v + c + 4 * r), memory[r], decay), b);
            vst1q_f32(o + c + 4 * r, vfmaq_n_f32(vmulq_n_f32(read[r], decay), delta[r], kq));
        }
        for (unsigned i = 0; i < dk; ++i) {
            const size_t at = IDX(i, c);
            LOAD8(s, at);
            for (unsigned r = 0; r < 8; ++r) s[r] = vfmaq_n_f32(vmulq_n_f32(s[r], decay), delta[r], k[i]);
            if (half)
                for (unsigned r = 0; r < 4; ++r) vst1q_f16(S16 + at + 8 * r, vcvt_high_f16_f32(vcvt_f16_f32(s[2 * r]), s[2 * r + 1]));
            else
                for (unsigned r = 0; r < 8; ++r) vst1q_f32(S32 + at + 4 * r, s[r]);
        }
    }
#undef LOAD8
}
#undef IDX

static inline __attribute__((always_inline)) void step_heads(const struct deltanet_p *p, void *state, bool half,
                                                             const float *qkv, const float *g, const float *beta, float *out,
                                                             unsigned h0, unsigned h1)
{
    const unsigned K = p->qk_heads * p->dk, ratio = p->v_heads / p->qk_heads;
    for (unsigned h = h0; h < h1; ++h) {
        const float *q = qkv + (h / ratio) * p->dk;
        const size_t at = (size_t)h * p->dk * p->dv;
        step_head(q, q + K, qkv + 2 * K + h * p->dv, expf(g[h]), beta[h], half ? (void *)((__fp16 *)state + at) : (float *)state + at,
                  half, p->dk, p->dv, out + h * p->dv);
    }
}

static void deltanet_step(const struct deltanet_p *p, float *state, const float *qkv, const float *g, const float *beta,
                          float *out, unsigned h0, unsigned h1)
{
    step_heads(p, state, false, qkv, g, beta, out, h0, h1);
}

static void deltanet_step_half(const struct deltanet_p *p, __fp16 *state, const float *qkv, const float *g,
                               const float *beta, float *out, unsigned h0, unsigned h1)
{
    step_heads(p, state, true, qkv, g, beta, out, h0, h1);
}

// C[M][N] = scale C + alpha A B (scale 0: C is not read). A [M][K] row-major (lda), B [K][N] (ldb). M % 4, K % 4, N % 16.
static void gemm_nn(unsigned M, unsigned N, unsigned K, float alpha, const float *A, unsigned lda, const float *B,
                    unsigned ldb, float scale, float *C, unsigned ldc)
{
    for (unsigned i = 0; i < M; i += 4)
        for (unsigned j = 0; j < N; j += 16) {
            float32x4_t acc[4][4];
            for (unsigned r = 0; r < 4; ++r)
                for (unsigned c = 0; c < 4; ++c)
                    acc[r][c] = scale == 0 ? vdupq_n_f32(0) : vmulq_n_f32(vld1q_f32(C + (size_t)(i + r) * ldc + j + 4 * c), scale);
            for (unsigned k = 0; k < K; k += 4) {
                float32x4_t a[4];
                for (unsigned r = 0; r < 4; ++r) a[r] = vmulq_n_f32(vld1q_f32(A + (size_t)(i + r) * lda + k), alpha);
#define LANE(l) do { const float *b = B + (size_t)(k + l) * ldb + j; \
                const float32x4_t b0 = vld1q_f32(b), b1 = vld1q_f32(b + 4), b2 = vld1q_f32(b + 8), b3 = vld1q_f32(b + 12); \
                for (unsigned r = 0; r < 4; ++r) { acc[r][0] = vfmaq_laneq_f32(acc[r][0], b0, a[r], l); \
                    acc[r][1] = vfmaq_laneq_f32(acc[r][1], b1, a[r], l); acc[r][2] = vfmaq_laneq_f32(acc[r][2], b2, a[r], l); \
                    acc[r][3] = vfmaq_laneq_f32(acc[r][3], b3, a[r], l); } } while (0)
                LANE(0); LANE(1); LANE(2); LANE(3);
#undef LANE
            }
            for (unsigned r = 0; r < 4; ++r)
                for (unsigned c = 0; c < 4; ++c) vst1q_f32(C + (size_t)(i + r) * ldc + j + 4 * c, acc[r][c]);
        }
}

// C[M][N] = scale C + At^T B, At [K][M] (lda), B [K][N] (ldb). M % 4, N % 16.
static void gemm_tn(unsigned M, unsigned N, unsigned K, const float *At, unsigned lda, const float *B, unsigned ldb,
                    float scale, float *C, unsigned ldc)
{
    for (unsigned i = 0; i < M; i += 4)
        for (unsigned j = 0; j < N; j += 16) {
            float32x4_t acc[4][4];
            for (unsigned r = 0; r < 4; ++r)
                for (unsigned c = 0; c < 4; ++c)
                    acc[r][c] = scale == 0 ? vdupq_n_f32(0) : vmulq_n_f32(vld1q_f32(C + (size_t)(i + r) * ldc + j + 4 * c), scale);
            for (unsigned k = 0; k < K; ++k) {
                const float32x4_t a = vld1q_f32(At + (size_t)k * lda + i);
                const float *b = B + (size_t)k * ldb + j;
                const float32x4_t b0 = vld1q_f32(b), b1 = vld1q_f32(b + 4), b2 = vld1q_f32(b + 8), b3 = vld1q_f32(b + 12);
#define ROW(r) acc[r][0] = vfmaq_laneq_f32(acc[r][0], b0, a, r), acc[r][1] = vfmaq_laneq_f32(acc[r][1], b1, a, r), \
               acc[r][2] = vfmaq_laneq_f32(acc[r][2], b2, a, r), acc[r][3] = vfmaq_laneq_f32(acc[r][3], b3, a, r)
                ROW(0); ROW(1); ROW(2); ROW(3);
#undef ROW
            }
            for (unsigned r = 0; r < 4; ++r)
                for (unsigned c = 0; c < 4; ++c) vst1q_f32(C + (size_t)(i + r) * ldc + j + 4 * c, acc[r][c]);
        }
}

static size_t deltanet_scratch(const struct deltanet_p *p)
{
    const size_t n = DELTANET_CHUNK, dk = p->dk, dv = p->dv;
    // Q, K; KQt; R, X; A (n x 2n); T, Tt; Wt, Qdt; O; gamma, beta, e^gamma
    return 2 * n * dk + 2 * dk * n + 2 * n * (dk + dv) + 2 * n * n + 2 * n * n + 2 * dk * n + n * dv + 3 * n;
}

struct chunk { float *Q, *K, *KQt, *R, *X, *A, *T, *Tt, *Wt, *Qdt, *O, *gamma, *beta, *eg; unsigned n, np; };

// The chunk at c0 of value head h: Q, K [np][dk], R's right half [np][dv] = V, gamma (cumulative g), beta, e^gamma;
// the padding rows n..np are zero with g = 0 (they change nothing).
static struct chunk chunk_load(const struct deltanet_p *p, float *scratch, const float *qkv, const float *g, const float *beta,
                               unsigned c0, unsigned n, unsigned np, unsigned h)
{
    const unsigned C = deltanet_width(p), K = p->qk_heads * p->dk, dk = p->dk, dv = p->dv, ld = dk + dv, N = DELTANET_CHUNK;
    const unsigned qh = h / (p->v_heads / p->qk_heads);
    struct chunk c = {.n = n, .np = np};
    c.Q = scratch, c.K = c.Q + N * dk, c.KQt = c.K + N * dk, c.R = c.KQt + 2 * dk * N, c.X = c.R + N * ld;
    c.A = c.X + N * ld, c.T = c.A + 2 * N * N, c.Tt = c.T + N * N, c.Wt = c.Tt + N * N, c.Qdt = c.Wt + dk * N;
    c.O = c.Qdt + dk * N, c.gamma = c.O + N * dv, c.beta = c.gamma + N, c.eg = c.beta + N;
    float sum = 0;
    for (unsigned i = 0; i < np; ++i) {
        if (i < n) {
            const float *row = qkv + (size_t)(c0 + i) * C;
            memcpy(c.Q + i * dk, row + qh * dk, dk * sizeof(float));
            memcpy(c.K + i * dk, row + K + qh * dk, dk * sizeof(float));
            memcpy(c.R + i * ld + dk, row + 2 * K + h * dv, dv * sizeof(float));
            sum += g[(size_t)(c0 + i) * p->v_heads + h], c.beta[i] = beta[(size_t)(c0 + i) * p->v_heads + h];
        } else {
            memset(c.Q + i * dk, 0, dk * sizeof(float)), memset(c.K + i * dk, 0, dk * sizeof(float));
            memset(c.R + i * ld + dk, 0, dv * sizeof(float)), c.beta[i] = 0;
        }
        c.gamma[i] = sum, c.eg[i] = expf(sum);
    }
    return c;
}

// M[i][j] (row stride ld) times e^(gamma_i - gamma_j) where j < i (j <= i with diagonal), else 0; transposed: times
// e^(gamma_j - gamma_i) where i < j (i <= j). scale: a factor per row i, or NULL.
static void chunk_decay(const float *gamma, unsigned np, float *M, unsigned ld, bool transposed, bool diagonal,
                        const float *scale)
{
    for (unsigned i = 0; i < np; ++i) {
        const float32x4_t gi = vdupq_n_f32(gamma[i]), si = vdupq_n_f32(scale ? scale[i] : 1);
        for (unsigned j = 0; j < np; j += 4) {
            const float32x4_t gj = vld1q_f32(gamma + j);
            const float32x4_t d = tech_exp(transposed ? vsubq_f32(gj, gi) : vsubq_f32(gi, gj));
            const uint32x4_t index = vaddq_u32(vdupq_n_u32(j), (uint32x4_t){0, 1, 2, 3}), at = vdupq_n_u32(i);
            const uint32x4_t keep = transposed ? (diagonal ? vcgeq_u32(index, at) : vcgtq_u32(index, at))
                                               : (diagonal ? vcleq_u32(index, at) : vcltq_u32(index, at));
            vst1q_f32(M + i * ld + j, vbslq_f32(keep, vmulq_f32(vmulq_f32(vld1q_f32(M + i * ld + j), d), si), vdupq_n_f32(0)));
        }
    }
}

// R = [sign beta e^gamma K | beta V].
static void chunk_scale(const struct deltanet_p *p, const struct chunk *c, float sign)
{
    const unsigned dk = p->dk, ld = dk + p->dv;
    for (unsigned i = 0; i < c->np; ++i) {
        const float e = sign * c->eg[i] * c->beta[i];
        for (unsigned k = 0; k < dk; k += 4) vst1q_f32(c->R + i * ld + k, vmulq_n_f32(vld1q_f32(c->K + i * dk + k), e));
        for (unsigned k = dk; k < ld; k += 4) vst1q_f32(c->R + i * ld + k, vmulq_n_f32(vld1q_f32(c->R + i * ld + k), c->beta[i]));
    }
}

static void chunk_store(const struct deltanet_p *p, const struct chunk *c, unsigned c0, unsigned h, float *out)
{
    for (unsigned i = 0; i < c->n; ++i)
        memcpy(out + ((size_t)(c0 + i) * p->v_heads + h) * p->dv, c->O + i * p->dv, p->dv * sizeof(float));
}

// dst[j][i] = scale src[i][j] (rows, cols % 4 == 0), by 4 x 4 register transposes.
static void transpose(const float *src, unsigned lds, unsigned rows, unsigned cols, float *dst, unsigned ldd, float scale)
{
    for (unsigned i = 0; i < rows; i += 4)
        for (unsigned j = 0; j < cols; j += 4) {
            const float *a = src + (size_t)i * lds + j;
            const float32x4x2_t t01 = vtrnq_f32(vld1q_f32(a), vld1q_f32(a + lds));
            const float32x4x2_t t23 = vtrnq_f32(vld1q_f32(a + 2 * lds), vld1q_f32(a + 3 * lds));
            float *d = dst + (size_t)j * ldd + i;
            vst1q_f32(d, vmulq_n_f32(vcombine_f32(vget_low_f32(t01.val[0]), vget_low_f32(t23.val[0])), scale));
            vst1q_f32(d + ldd, vmulq_n_f32(vcombine_f32(vget_low_f32(t01.val[1]), vget_low_f32(t23.val[1])), scale));
            vst1q_f32(d + 2 * ldd, vmulq_n_f32(vcombine_f32(vget_high_f32(t01.val[0]), vget_high_f32(t23.val[0])), scale));
            vst1q_f32(d + 3 * ldd, vmulq_n_f32(vcombine_f32(vget_high_f32(t01.val[1]), vget_high_f32(t23.val[1])), scale));
        }
}

// NEON, one chunk of one value head: the products in register tiles, (I + A)^-1 R by forward substitution in place.
static void chunk_neon(const struct deltanet_p *p, float *S, const float *qkv, const float *g, const float *beta,
                       unsigned c0, unsigned n, float *out, unsigned h, float *scratch)
{
    const unsigned dk = p->dk, dv = p->dv, ld = dk + dv, Z = DELTANET_TILE, np = (n + 15) / 16 * 16;
    const struct chunk c = chunk_load(p, scratch, qkv, g, beta, c0, n, np, h);
    float *P = c.A + np * np;
    transpose(c.K, dk, np, dk, c.KQt, np, 1);
    gemm_nn(np, np, dk, 1, c.K, dk, c.KQt, np, 0, c.A, np);  // k_i . k_j
    gemm_nn(np, np, dk, 1, c.Q, dk, c.KQt, np, 0, P, np);    // q_i . k_j
    chunk_decay(c.gamma, np, c.A, np, false, false, c.beta);
    chunk_decay(c.gamma, np, P, np, false, true, NULL);
    chunk_scale(p, &c, 1);
    for (unsigned k = 0; k < ld; k += 32)  // [W | U] = (I + A)^-1 R, 32 columns at a time
        for (unsigned i = 1; i < n; ++i) {
            float32x4_t x[8];
            for (unsigned r = 0; r < 8; ++r) x[r] = vld1q_f32(c.R + i * ld + k + 4 * r);
            for (unsigned j = 0; j < i; ++j) {
                const float a = c.A[i * np + j];
                for (unsigned r = 0; r < 8; ++r) x[r] = vfmsq_n_f32(x[r], vld1q_f32(c.R + j * ld + k + 4 * r), a);
            }
            for (unsigned r = 0; r < 8; ++r) vst1q_f32(c.R + i * ld + k + 4 * r, x[r]);
        }
    for (unsigned t = 0; t < dv; t += Z) gemm_nn(np, Z, dk, -1, c.R, ld, S + t * dk, Z, 1, c.R + dk + t, ld);  // Vn = U - W S
    for (unsigned i = 0; i < np; ++i) {
        const float d = expf(c.gamma[np - 1] - c.gamma[i]);
        for (unsigned k = 0; k < dk; k += 4) {
            vst1q_f32(c.Q + i * dk + k, vmulq_n_f32(vld1q_f32(c.Q + i * dk + k), c.eg[i]));
            vst1q_f32(c.K + i * dk + k, vmulq_n_f32(vld1q_f32(c.K + i * dk + k), d));
        }
    }
    for (unsigned t = 0; t < dv; t += Z) gemm_nn(np, Z, dk, 1, c.Q, dk, S + t * dk, Z, 0, c.O + t, dv);  // e^gamma Q S
    gemm_nn(np, dv, np, 1, P, np, c.R + dk, ld, 1, c.O, dv);                                           // + P Vn
    for (unsigned t = 0; t < dv; t += Z) gemm_tn(dk, Z, np, c.K, dk, c.R + dk + t, ld, c.eg[np - 1], S + t * dk, Z);
    chunk_store(p, &c, c0, h, out);
}

// Chunk-major over the heads: a chunk's rows of qkv (64 x 32 KB) stay in the TLB and caches across the heads, and
// the heads' states (64 KB each) in L2 across chunks.
static void deltanet_chunk(const struct deltanet_p *p, float *state, const float *qkv, const float *g, const float *beta,
                           unsigned T, float *out, unsigned h0, unsigned h1, float *scratch)
{
    for (unsigned c0 = 0; c0 < T; c0 += DELTANET_CHUNK)
        for (unsigned h = h0; h < h1; ++h)
            chunk_neon(p, state + (size_t)h * p->dk * p->dv, qkv, g, beta, c0, T - c0 < DELTANET_CHUNK ? T - c0 : DELTANET_CHUNK,
                       out, h, scratch);
}

#if DELTANET_SME
#include <arm_sme.h>

// C = scale C + At^T B on the SME unit: FP32 FMOPA into the four ZA tiles, blocks of 32 x 32. Column j of B (and C)
// is at (j / 32) bstride + j % 32 from its row: 32 for row-major, dk 32 for the tiled state. M, N % 32 == 0.
struct sme_product {
    unsigned M, N, K, lda, ldb, bstride, ldc, cstride;
    const float *At, *B;
    float *C, scale;
};

__arm_locally_streaming __arm_new("za") static void sme_products(const struct sme_product *list, unsigned count)
{
    const svbool_t all = svptrue_b32();
    for (const struct sme_product *o = list; o < list + count; ++o)
        for (unsigned i0 = 0; i0 < o->M; i0 += 32)
            for (unsigned j0 = 0; j0 < o->N; j0 += 32) {
                const float *b = o->B + (size_t)(j0 / 32) * o->bstride;
                float *c = o->C + (size_t)(j0 / 32) * o->cstride + (size_t)i0 * o->ldc;
                if (o->scale == 0) svzero_za();
                else
                    for (unsigned r = 0; r < 16; ++r) {
                        float *top = c + (size_t)r * o->ldc, *bottom = c + (size_t)(16 + r) * o->ldc;
                        svwrite_hor_za32_f32_m(0, r, all, svmul_n_f32_x(all, svld1_f32(all, top), o->scale));
                        svwrite_hor_za32_f32_m(1, r, all, svmul_n_f32_x(all, svld1_f32(all, top + 16), o->scale));
                        svwrite_hor_za32_f32_m(2, r, all, svmul_n_f32_x(all, svld1_f32(all, bottom), o->scale));
                        svwrite_hor_za32_f32_m(3, r, all, svmul_n_f32_x(all, svld1_f32(all, bottom + 16), o->scale));
                    }
                for (unsigned k = 0; k < o->K; ++k) {
                    const float *a = o->At + (size_t)k * o->lda + i0, *bk = b + (size_t)k * o->ldb;
                    const svfloat32_t a0 = svld1_f32(all, a), a1 = svld1_f32(all, a + 16);
                    const svfloat32_t b0 = svld1_f32(all, bk), b1 = svld1_f32(all, bk + 16);
                    svmopa_za32_f32_m(0, all, all, a0, b0);
                    svmopa_za32_f32_m(1, all, all, a0, b1);
                    svmopa_za32_f32_m(2, all, all, a1, b0);
                    svmopa_za32_f32_m(3, all, all, a1, b1);
                }
                for (unsigned r = 0; r < 16; ++r) {
                    float *top = c + (size_t)r * o->ldc, *bottom = c + (size_t)(16 + r) * o->ldc;
                    svst1_hor_za32(0, r, all, top), svst1_hor_za32(1, r, all, top + 16);
                    svst1_hor_za32(2, r, all, bottom), svst1_hor_za32(3, r, all, bottom + 16);
                }
            }
}

// T = (I + A)^-1 for A strictly lower (row stride lda): row i = e_i - sum_{j<i} A[i][j] T_j, 16 columns in registers
// (T_j is zero right of j). n^3 / 6 multiply-adds.
static void chunk_inverse(const float *A, unsigned lda, unsigned np, float *T)
{
    memset(T, 0, (size_t)np * np * sizeof(float));
    for (unsigned i = 0; i < np; ++i) {
        float *t = T + i * np;
        t[i] = 1;
        for (unsigned c = 0; c <= i; c += 16) {
            float32x4_t x[4];
            for (unsigned r = 0; r < 4; ++r) x[r] = vld1q_f32(t + c + 4 * r);
            for (unsigned j = c; j < i; ++j) {
                const float a = A[i * lda + j];
                for (unsigned r = 0; r < 4; ++r) x[r] = vfmsq_n_f32(x[r], vld1q_f32(T + j * np + c + 4 * r), a);
            }
            for (unsigned r = 0; r < 4; ++r) vst1q_f32(t + c + 4 * r, x[r]);
        }
    }
}

// SME, one chunk of one value head: every product on the unit in two streaming sessions, (I + A)^-1 made explicitly so
// that applying it is a product; P^T comes out of the Gram product (K [K; Q]^T) and -W^T out of R^T T^T, so no
// transposes of results. Chunks padded to 32 rows.
static void chunk_sme(const struct deltanet_p *p, float *S, const float *qkv, const float *g, const float *beta,
                      unsigned c0, unsigned n, float *out, unsigned h, float *scratch)
{
    const unsigned dk = p->dk, dv = p->dv, ld = dk + dv, Z = DELTANET_TILE, np = (n + 31) / 32 * 32;
    const struct chunk c = chunk_load(p, scratch, qkv, g, beta, c0, n, np, h);
    transpose(c.K, dk, np, dk, c.KQt, 2 * np, 1), transpose(c.Q, dk, np, dk, c.KQt + np, 2 * np, 1);
    const struct sme_product gram = {np, 2 * np, dk, 2 * np, 2 * np, 32, 2 * np, 32, c.KQt, c.KQt, c.A, 0};
    sme_products(&gram, 1);  // A = [K K^T | K Q^T]
    chunk_decay(c.gamma, np, c.A, 2 * np, false, false, c.beta);
    chunk_decay(c.gamma, np, c.A + np, 2 * np, true, true, NULL);  // P^T
    chunk_scale(p, &c, -1);
    chunk_inverse(c.A, 2 * np, np, c.T);
    transpose(c.T, np, np, np, c.Tt, np, 1);
    for (unsigned e = 0; e < dk; ++e)
        for (unsigned i = 0; i < np; i += 4)
            vst1q_f32(c.Qdt + e * np + i, vmulq_f32(vld1q_f32(c.KQt + e * 2 * np + np + i), vld1q_f32(c.eg + i)));
    for (unsigned i = 0; i < np; ++i) {
        const float d = expf(c.gamma[np - 1] - c.gamma[i]);
        for (unsigned k = 0; k < dk; k += 4) vst1q_f32(c.K + i * dk + k, vmulq_n_f32(vld1q_f32(c.K + i * dk + k), d));
    }
    const struct sme_product rest[6] = {
        {np, dv, np, np, ld, 32, ld, 32, c.Tt, c.R + dk, c.X + dk, 0},                 // U = T beta V
        {dk, np, np, ld, np, 32, np, 32, c.R, c.Tt, c.Wt, 0},                          // -W^T = (-beta e^gamma K)^T T^T
        {np, dv, dk, np, Z, dk * Z, ld, 32, c.Wt, S, c.X + dk, 1},                     // Vn = U - W S
        {np, dv, dk, np, Z, dk * Z, dv, 32, c.Qdt, S, c.O, 0},                         // O = e^gamma Q S
        {np, dv, np, 2 * np, ld, 32, dv, 32, c.A + np, c.X + dk, c.O, 1},              //   + P Vn
        {dk, dv, np, dk, ld, 32, Z, dk * Z, c.K, c.X + dk, S, c.eg[np - 1]},           // S = e^gamma_last S + Kd^T Vn
    };
    sme_products(rest, 6);
    chunk_store(p, &c, c0, h, out);
}

static void deltanet_chunk_sme(const struct deltanet_p *p, float *state, const float *qkv, const float *g, const float *beta,
                               unsigned T, float *out, unsigned h0, unsigned h1, float *scratch)
{
    for (unsigned c0 = 0; c0 < T; c0 += DELTANET_CHUNK)
        for (unsigned h = h0; h < h1; ++h)
            chunk_sme(p, state + (size_t)h * p->dk * p->dv, qkv, g, beta, c0, T - c0 < DELTANET_CHUNK ? T - c0 : DELTANET_CHUNK,
                      out, h, scratch);
}
#endif

static void deltanet_tile(const struct deltanet_p *p, const float *plain, float *tiled)
{
    for (size_t h = 0; h < p->v_heads; ++h)
        for (unsigned i = 0; i < p->dk; ++i)
            for (unsigned j = 0; j < p->dv; ++j)
                tiled[(h * p->dk * p->dv) + (j / DELTANET_TILE) * p->dk * DELTANET_TILE + i * DELTANET_TILE + j % DELTANET_TILE] =
                    plain[(h * p->dk + i) * p->dv + j];
}

static void deltanet_untile(const struct deltanet_p *p, const float *tiled, float *plain)
{
    for (size_t h = 0; h < p->v_heads; ++h)
        for (unsigned i = 0; i < p->dk; ++i)
            for (unsigned j = 0; j < p->dv; ++j)
                plain[(h * p->dk + i) * p->dv + j] =
                    tiled[(h * p->dk * p->dv) + (j / DELTANET_TILE) * p->dk * DELTANET_TILE + i * DELTANET_TILE + j % DELTANET_TILE];
}

static void deltanet_gated_norm(const struct deltanet_p *p, const float *weight, const float *o, const float *z, unsigned T,
                                float *y)
{
    for (size_t r = 0; r < (size_t)T * p->v_heads; ++r) {
        const float *x = o + r * p->dv, *gate = z + r * p->dv, *w = weight + (p->head_norm ? r % p->v_heads * p->dv : 0);
        if (p->gate_first) {  // o act(z) into y first (y may be o: elementwise), then its norm
            float *h = y + r * p->dv;
            for (unsigned j = 0; j < p->dv; j += 4) {
                const float32x4_t zg = vld1q_f32(gate + j);
                vst1q_f32(h + j, vmulq_f32(vld1q_f32(x + j), p->sigmoid_gate ? tech_sigmoid(zg) : tech_silu(zg)));
            }
            const float32x4_t inverse = vdupq_n_f32(1 / sqrtf(tech_dot(h, h, p->dv) / p->dv + p->eps));
            for (unsigned j = 0; j < p->dv; j += 4)
                vst1q_f32(y + r * p->dv + j, vmulq_f32(vmulq_f32(vld1q_f32(h + j), inverse), vld1q_f32(w + j)));
            continue;
        }
        const float32x4_t inverse = vdupq_n_f32(1 / sqrtf(tech_dot(x, x, p->dv) / p->dv + p->eps));
        for (unsigned j = 0; j < p->dv; j += 4) {
            const float32x4_t zg = vld1q_f32(gate + j), act = p->sigmoid_gate ? tech_sigmoid(zg) : tech_silu(zg);
            vst1q_f32(y + r * p->dv + j, vmulq_f32(vmulq_f32(vmulq_f32(vld1q_f32(x + j), inverse), vld1q_f32(w + j)), act));
        }
    }
}
