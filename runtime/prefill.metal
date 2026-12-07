// GPU prefill for the compiled decoder: the same graph as block_step in native.c, on T tokens at once.
// Model dimensions come from the MODEL_* defines of schedule.h (included with -include at build time).
// Quantized matrices are in 4-row tiles: the 4 FP16 row units, then per group of 64 columns the 4 scale codes,
// the 4 zeros in half steps (scale = code x unit, offset = -(zero / 2) x scale), then the 4 row payloads interleaved in chunks of 4 bytes.
#include <metal_stdlib>
using namespace metal;

#define GROUP 64
#define LARGEST (MODEL_HIDDEN > MODEL_WIDTH ? MODEL_HIDDEN : MODEL_WIDTH)

// Codes of columns 4b..4b+3 of row r of a tile group (p = its payload).
template <uint BITS>
inline uchar4 tile_codes(device const uchar *p, uint r, uint b)
{
    const uint lane = 4 * r;
    if (BITS == 8) return *(device const uchar4 *)(p + 16 * b + lane);
    uchar4 c;
    if (BITS >= 4) {  // nibble byte k = code k | code k + 32 << 4
        uchar4 n = *(device const uchar4 *)(p + 16 * (b % 8) + lane);
        c = b < 8 ? (n & uchar(15)) : (n >> uchar(4));
        if (BITS == 5) c |= ((*(device const uchar4 *)(p + 128 + 16 * (b % 2) + lane) >> uchar(b / 2)) & uchar(1)) << uchar(4);
        if (BITS == 6) c |= ((*(device const uchar4 *)(p + 128 + 16 * (b % 4) + lane) >> uchar(2 * (b / 4))) & uchar(3)) << uchar(4);
    } else {
        c = (*(device const uchar4 *)(p + 16 * (b % 4) + lane) >> uchar(2 * (b / 4))) & uchar(3);
        if (BITS == 3) c |= ((*(device const uchar4 *)(p + 64 + 16 * (b % 2) + lane) >> uchar(b / 2)) & uchar(1)) << uchar(2);
    }
    return c;
}

struct matmul_args { uint offset, rows, cols, split; };

// Staging variants of matmul (TUNE_GPU_STAGING). STEP columns are staged at a time:
// 64 with rows padded to 72 halves, or 32 in contiguous 8x8 blocks (half the threadgroup memory: 8 KB for 64 x 64); with
// two buffers, step s + 1 is staged while step s multiplies, one barrier per step. Same sums in the same order in all.
template <uint STEP>
inline uint spot(uint row, uint col)  // index of (row, col) in a staged tile
{
    return STEP == GROUP ? row * (STEP + 8) + col : ((row / 8) * (STEP / 8) + col / 8) * 64 + row % 8 * 8 + col % 8;
}

// Dequantizes step s of this thread's row into w and stages the tokens' columns of that step into v.
template <uint BITS, uint ROWS, uint TOKENS, uint STEP>
inline void stage(threadgroup half *w, threadgroup half *v, device const uchar *tiles, uint group_bytes, float unit,
                  device const half *x, uint cols, uint row, uint part, uint tid, uint s)
{
    constexpr uint BLOCKS = STEP / 4 / (128 / ROWS);  // blocks of 4 columns per thread
    device const uchar *tile = tiles + (ulong)(s * STEP / GROUP) * group_bytes;
    const uint r = row % 4;
    const float scale = unit * float(tile[r]), low = -(float(as_type<char>(tile[4 + r])) * 0.5f) * scale;
    for (uint i = 0; i < BLOCKS; ++i) {
        const uint b = BLOCKS * part + i;
        *(threadgroup half4 *)(w + spot<STEP>(row, 4 * b)) =
            half4(low + scale * float4(tile_codes<BITS>(tile + 8, r, s * STEP % GROUP / 4 + b)));
    }
    for (uint i = 0; i < TOKENS * STEP / 512; ++i) {
        const uint e = tid + 128 * i, t = e / (STEP / 4), k = 4 * (e % (STEP / 4));
        *(threadgroup half4 *)(v + spot<STEP>(t, k)) = *(device const half4 *)(x + (ulong)t * cols + s * STEP + k);
    }
}

// y[t][row] = sum over columns of w[row][col] * x[t][col]. A threadgroup computes ROWS rows x TOKENS tokens: each STEP
// columns are dequantized to half in threadgroup memory, then 4 simdgroups multiply ROWS / SR x TOKENS / ST blocks of
// SR rows x ST tokens with 8x8 matrices, accumulating in float. Every tile takes the same sums in the same order, so the
// result does not depend on the tile. The token tiles of 16 and 32 serve short prompts, which would otherwise pay for
// whole 64-token tiles. Split-K: with several threadgroups along z, each takes its share of the column groups and writes
// its partial sums a.split floats after the previous one's (reduce adds them up). x has a multiple of 64 rows.
template <uint BITS, uint ROWS, uint TOKENS, uint STEP, uint BUFFERS>
kernel void matmul(device const uchar *weights [[buffer(0)]], device const half *x [[buffer(1)]],
                   device float *y [[buffer(2)]], constant matmul_args &a [[buffer(3)]],
                   uint3 tg [[threadgroup_position_in_grid]], uint3 grid [[threadgroups_per_grid]],
                   uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr uint RG = TOKENS >= 32 ? 2 : ROWS / 16, SR = ROWS / RG, ST = TOKENS / (4 / RG);  // simdgroups along rows
    constexpr uint PARTS = 128 / ROWS, PITCH = STEP == GROUP ? STEP + 8 : 8;  // threads per row; load stride
    threadgroup half wt[BUFFERS][STEP == GROUP ? ROWS * (STEP + 8) : ROWS * STEP];
    threadgroup half xt[BUFFERS][STEP == GROUP ? TOKENS * (STEP + 8) : TOKENS * STEP];
    const uint row0 = tg.x * ROWS, tok0 = tg.y * TOKENS, groups = a.cols / GROUP;
    const uint group_bytes = 4 * (2 + 8 * BITS);
    const uint row = tid / PARTS, part = tid % PARTS;
    device const uchar *tiles = weights + a.offset + (ulong)((row0 + row) / 4) * (8 + groups * group_bytes);
    const float unit = float(((device const half *)tiles)[row % 4]);
    tiles += 8;
    x += (ulong)tok0 * a.cols;
    const uint first = groups * tg.z / grid.z * (GROUP / STEP), last = groups * (tg.z + 1) / grid.z * (GROUP / STEP);
    y += (ulong)tg.z * a.split;
    const uint rows = SR * (sg % RG), tokens = ST * (sg / RG);
    simdgroup_float8x8 acc[SR / 8][ST / 8];
    for (uint i = 0; i < SR / 8; ++i)
        for (uint j = 0; j < ST / 8; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#define STAGE(s) stage<BITS, ROWS, TOKENS, STEP>(wt[(s) % BUFFERS], xt[(s) % BUFFERS], tiles, group_bytes, unit, x, a.cols, \
                                                   row, part, tid, s)
    if (BUFFERS == 2) STAGE(first);
    for (uint s = first; s < last; ++s) {
        if (BUFFERS == 1) STAGE(s);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (BUFFERS == 2 && s + 1 < last) STAGE(s + 1);
        threadgroup const half *w0 = wt[s % BUFFERS], *v0 = xt[s % BUFFERS];
        for (uint k = 0; k < STEP; k += 8) {
            simdgroup_half8x8 w[SR / 8], v[ST / 8];
            for (uint i = 0; i < SR / 8; ++i) simdgroup_load(w[i], w0 + spot<STEP>(rows + 8 * i, k), PITCH);
            for (uint j = 0; j < ST / 8; ++j) simdgroup_load(v[j], v0 + spot<STEP>(tokens + 8 * j, k), PITCH, ulong2(0, 0), true);
            for (uint i = 0; i < SR / 8; ++i)
                for (uint j = 0; j < ST / 8; ++j) simdgroup_multiply_accumulate(acc[i][j], w[i], v[j], acc[i][j]);
        }
        if (BUFFERS == 1) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#undef STAGE
    for (uint i = 0; i < SR / 8; ++i)
        for (uint j = 0; j < ST / 8; ++j)
            simdgroup_store(acc[i][j], y + (ulong)(tok0 + tokens + 8 * j) * a.rows + row0 + rows + 8 * i, a.rows, ulong2(0, 0), true);
}
// Host names: matmul<bits>_<rows>x<tokens><variant>, variant "" (64-column steps), "_s" (32, blocks), "_sd" (32, two buffers).
#define MATMUL(B, R, T, S, N, V) template [[host_name("matmul" #B "_" #R "x" #T V)]] kernel void matmul<B, R, T, S, N>( \
    device const uchar *, device const half *, device float *, constant matmul_args &, uint3, uint3, uint, uint);
#define MATMUL_WIDTHS(R, T, S, N, V) MATMUL(2, R, T, S, N, V) MATMUL(3, R, T, S, N, V) MATMUL(4, R, T, S, N, V) \
    MATMUL(5, R, T, S, N, V) MATMUL(6, R, T, S, N, V) MATMUL(8, R, T, S, N, V)
#define MATMULS(R, T) MATMUL_WIDTHS(R, T, 64, 1, "") MATMUL_WIDTHS(R, T, 32, 1, "_s") MATMUL_WIDTHS(R, T, 32, 2, "_sd")
MATMULS(64, 64)
MATMULS(64, 32)
MATMULS(64, 16)
MATMULS(32, 32)
MATMULS(32, 16)

// The same product for at most 8 tokens (decode), bound by reading the weights once: a simdgroup takes one
// 4-row tile, lane l works on row l / 8 and blocks 2 (l % 8), 2 (l % 8) + 1 of every group, then 8 lanes add up.
template <uint BITS>
kernel void matvec(device const uchar *weights [[buffer(0)]], device const half *x [[buffer(1)]],
                   device float *y [[buffer(2)]], constant matmul_args &a [[buffer(3)]],
                   constant uint &tokens [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    const uint tile_index = 4 * tg + sg, groups = a.cols / GROUP, group_bytes = 4 * (2 + 8 * BITS);
    const uint r = lane / 8, b = 2 * (lane % 8);
    device const uchar *tile = weights + a.offset + (ulong)tile_index * (8 + groups * group_bytes);
    const float unit = float(((device const half *)tile)[r]);
    tile += 8;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint g = 0; g < groups; ++g, tile += group_bytes) {
        const float scale = unit * float(tile[r]), low = -(float(as_type<char>(tile[4 + r])) * 0.5f) * scale;
        const float4 w0 = low + scale * float4(tile_codes<BITS>(tile + 8, r, b));
        const float4 w1 = low + scale * float4(tile_codes<BITS>(tile + 8, r, b + 1));
        device const half *column = x + g * GROUP + 4 * b;
        for (uint t = 0; t < 8; ++t)
            if (t < tokens) {
                device const half4 *v = (device const half4 *)(column + (ulong)t * a.cols);
                acc[t] += dot(w0, float4(v[0])) + dot(w1, float4(v[1]));
            }
    }
    for (uint t = 0; t < 8; ++t)
        if (t < tokens) {
            float sum = acc[t];
            sum += simd_shuffle_xor(sum, 1);
            sum += simd_shuffle_xor(sum, 2);
            sum += simd_shuffle_xor(sum, 4);
            if (lane % 8 == 0) y[(ulong)t * a.rows + 4 * tile_index + r] = sum;
        }
}
template [[host_name("matvec2")]] kernel void matvec<2>(device const uchar *, device const half *, device float *, constant matmul_args &, constant uint &, uint, uint, uint);
template [[host_name("matvec3")]] kernel void matvec<3>(device const uchar *, device const half *, device float *, constant matmul_args &, constant uint &, uint, uint, uint);
template [[host_name("matvec4")]] kernel void matvec<4>(device const uchar *, device const half *, device float *, constant matmul_args &, constant uint &, uint, uint, uint);
template [[host_name("matvec5")]] kernel void matvec<5>(device const uchar *, device const half *, device float *, constant matmul_args &, constant uint &, uint, uint, uint);
template [[host_name("matvec6")]] kernel void matvec<6>(device const uchar *, device const half *, device float *, constant matmul_args &, constant uint &, uint, uint, uint);
template [[host_name("matvec8")]] kernel void matvec<8>(device const uchar *, device const half *, device float *, constant matmul_args &, constant uint &, uint, uint, uint);

// Input of a quantized matrix, one threadgroup per token: mode 0 copies a, mode 1 is RMSNorm of a with
// the FP16 gains at byte `gains` of the weights, mode 2 is silu(a) * b. With `add`, mode 1 first adds b into a
// (the residual) and stores it. Then the block Hadamard rotation of rotate_input (transform, then signs and
// 1 / sqrt(block)), written as half. Blocks up to 128 run in registers: a simdgroup takes 128 values, 4 a lane,
// with the same pairs and the same additions and subtractions as the CPU loop.
struct prepare_args { uint n, mode, gains, block, add; };
// The register path reads a and b again instead of a threadgroup copy, so only the general transform needs one; it
// holds half where LARGEST floats would not fit the 32 KB of threadgroup memory (the 1.5B's 8960-wide FFN input).
#if LARGEST * 4 + 128 <= 32768
typedef float scratch_t;
#else
typedef half scratch_t;  // Half-precision scratch for short blocks at this width.
#endif
kernel void prepare(device const uchar *weights [[buffer(0)]], device float *a [[buffer(1)]],
                    device const float *b [[buffer(2)]], device half *out [[buffer(3)]],
                    device const char *signs [[buffer(4)]], constant prepare_args &p [[buffer(5)]],
                    uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    uint threads [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup scratch_t s[LARGEST];
    threadgroup float partial[32];
    const uint n = p.n;
    const bool registers = p.block <= 128 && n % 128 == 0;
    float squares = 0;
    for (uint i = tid; i < n; i += threads) {
        float e = a[(ulong)t * n + i];
        if (p.mode == 2) e = e / (1.0f + exp(-e)) * b[(ulong)t * n + i];
        else if (p.add) a[(ulong)t * n + i] = e += b[(ulong)t * n + i];
        if (!registers) s[i] = e;
        squares += e * e;
    }
    float inverse = 1;
    device const half *gain = (device const half *)(weights + p.gains);
    if (p.mode == 1) {
        squares = simd_sum(squares);
        if (lane == 0) partial[sg] = squares;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = 0;
        for (uint i = 0; i < threads / 32; ++i) total += partial[i];
        inverse = 1.0f / sqrt(total / n + MODEL_NORM_EPS);
        if (!registers)
            for (uint i = tid; i < n; i += threads) s[i] = float(s[i]) * inverse * float(gain[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);  // a holds the residual sums
    const float scale = 1.0f / sqrt(float(p.block));
    if (registers) {
        for (uint c = 128 * sg + 4 * lane; c < n; c += 128 * (threads / 32)) {
            const ulong at = (ulong)t * n + c;
            float4 v = *(device const float4 *)(a + at);
            if (p.mode == 2) v = v / (1.0f + exp(-v)) * *(device const float4 *)(b + at);
            else if (p.mode == 1) v = v * inverse * float4(gain[c], gain[c + 1], gain[c + 2], gain[c + 3]);
            if (p.block > 1) v = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
            if (p.block > 2) v = float4(v.x + v.z, v.y + v.w, v.x - v.z, v.y - v.w);
            for (uint h = 1; 4 * h < p.block; h <<= 1) {
                const float4 other = simd_shuffle_xor(v, h);
                v = lane & h ? other - v : v + other;
            }
            const char4 sign = *(device const char4 *)(signs + c);
            *(device half4 *)(out + (ulong)t * n + c) = half4(v * (scale * float4(sign)));
        }
        return;
    }
    for (uint h = 1; h < p.block; h <<= 1) {
        for (uint e = tid; e < n / 2; e += threads) {
            const uint i = e / h * 2 * h + e % h;
            const float x = float(s[i]), y = float(s[i + h]);
            s[i] = x + y;
            s[i + h] = x - y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = tid; i < n; i += threads) out[(ulong)t * n + i] = half(float(s[i]) * (scale * float(signs[i])));
}

// Biases, rotary embedding of q and k, and the keys and values of the block into the KV cache.
struct rope_args { uint bias_q, bias_k, bias_v, position; float gain; };
#define NO_BIAS 0xffffffffu
kernel void rope(device const uchar *weights [[buffer(0)]], device const float *qf [[buffer(1)]],
                 device const float *kf [[buffer(2)]], device const float *vf [[buffer(3)]],
                 device float *q [[buffer(4)]], device half *keys [[buffer(5)]],
                 device const float *frequency [[buffer(6)]], constant rope_args &p [[buffer(7)]],
                 device half *values [[buffer(8)]],
                 uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                 uint threads [[threads_per_threadgroup]])
{
    const uint half_width = MODEL_HEAD_WIDTH / 2, pairs = (MODEL_HEADS + MODEL_KV_HEADS) * half_width;
    const float position = float(p.position + t);
    for (uint e = tid; e < pairs; e += threads) {
        const uint head = e / half_width, j = e % half_width;
        const bool is_query = head < MODEL_HEADS;
        const uint base = (is_query ? head : head - MODEL_HEADS) * MODEL_HEAD_WIDTH;
        device const float *in = is_query ? qf + (ulong)t * MODEL_WIDTH : kf + (ulong)t * MODEL_KV;
        const uint bias = is_query ? p.bias_q : p.bias_k;
        float x = in[base + j], y = in[base + j + half_width];
        if (bias != NO_BIAS) {
            x += float(((device const half *)(weights + bias))[base + j]);
            y += float(((device const half *)(weights + bias))[base + j + half_width]);
        }
        const float angle = position * frequency[j];
        float c = precise::cos(angle), s = precise::sin(angle);
        if (p.gain != 1.0f) c *= p.gain, s *= p.gain;  // YaRN past its crossing; below it the same bits
        const float a = x * c - y * s, b = y * c + x * s;
        if (is_query) {
            device float *out = q + (ulong)t * MODEL_WIDTH + base;
            out[j] = a, out[j + half_width] = b;
        } else {
            device half *out = keys + (ulong)(p.position + t) * MODEL_KV + base;
            out[j] = half(a), out[j + half_width] = half(b);
        }
    }
    for (uint i = tid; i < MODEL_KV; i += threads) {
        float v = vf[(ulong)t * MODEL_KV + i];
        if (p.bias_v != NO_BIAS) v += float(((device const half *)(weights + p.bias_v))[i]);
        values[(ulong)(p.position + t) * MODEL_KV + i] = half(v);
    }
}

// Causal attention, FlashAttention style: a threadgroup takes 32 query tokens of one head (8 per simdgroup)
// and walks the keys in blocks of KEYS held in threadgroup memory (32 for 64-wide heads, 16 for 128: 16 KB of keys and
// values either way, inside the 32 KB of threadgroup memory). Scores and the weighted values are 8x8 float
// matrix products; the online softmax runs on the scores in threadgroup memory, 4 lanes per query row.
struct attend_args { uint position, tokens; };
#define HW MODEL_HEAD_WIDTH
#define KEYS (2048 / HW)
#define LANE_KEYS (KEYS / 4)  // keys per lane: 4 lanes per query row
kernel void attend(device const float *q [[buffer(0)]], device const half *keys [[buffer(1)]],
                   device float *mixed [[buffer(2)]], constant attend_args &p [[buffer(3)]],
                   device const half *values [[buffer(4)]],
                   uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float kt[KEYS * HW], vt[KEYS * HW], st[4][8 * KEYS], dt[4][64];
    const uint head = tg.y, group = head / (MODEL_HEADS / MODEL_KV_HEADS), first = 32 * tg.x + 8 * sg;
    const uint row = lane / 4, part = lane % 4, limit = p.position + first + row;  // last key of this lane's row
    const uint end = p.position + min(32 * tg.x + 32, p.tokens);  // keys the threadgroup needs
    simdgroup_float8x8 qm[HW / 8], o[HW / 8];
    for (uint d = 0; d < HW / 8; ++d) {
        simdgroup_load(qm[d], q + (ulong)first * MODEL_WIDTH + head * HW + 8 * d, MODEL_WIDTH);
        o[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    float top = -INFINITY, total = 0;
    for (uint c = 0; c < end; c += KEYS) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = tid; e < KEYS * HW / 4; e += 128) {
            const uint k = e / (HW / 4), d = 4 * (e % (HW / 4));
            const bool in = c + k < end;
            const ulong at = (ulong)(c + k) * MODEL_KV + group * HW + d;
            *(threadgroup float4 *)(kt + k * HW + d) = in ? float4(*(device const half4 *)(keys + at)) : 0;
            *(threadgroup float4 *)(vt + k * HW + d) = in ? float4(*(device const half4 *)(values + at)) : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0; j < KEYS / 8; ++j) {
            simdgroup_float8x8 s = make_filled_simdgroup_matrix<float, 8, 8>(0.0f), k;
            for (uint d = 0; d < HW / 8; ++d) {
                simdgroup_load(k, kt + 8 * j * HW + 8 * d, HW, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s, qm[d], k, s);
            }
            simdgroup_store(s, st[sg] + 8 * j, KEYS);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float *line = st[sg] + row * KEYS + LANE_KEYS * part;
        float x[LANE_KEYS], peak = -INFINITY;
        for (uint i = 0; i < LANE_KEYS; ++i) {
            x[i] = c + LANE_KEYS * part + i <= limit ? line[i] * MODEL_ATTENTION_SCALE : -INFINITY;
            peak = max(peak, x[i]);
        }
        peak = max(peak, simd_shuffle_xor(peak, 1));
        peak = max(peak, simd_shuffle_xor(peak, 2));
        const float next = max(top, peak), rescale = exp(top - next);
        float sum = 0;
        for (uint i = 0; i < LANE_KEYS; ++i) sum += line[i] = exp(x[i] - next);
        sum += simd_shuffle_xor(sum, 1);
        sum += simd_shuffle_xor(sum, 2);
        total = total * rescale + sum;
        top = next;
        for (uint i = 0; i < 2; ++i) dt[sg][row * 8 + 2 * part + i] = 2 * part + i == row ? rescale : 0;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 scale, w, v;
        simdgroup_load(scale, dt[sg], 8);
        for (uint d = 0; d < HW / 8; ++d) simdgroup_multiply(o[d], scale, o[d]);
        for (uint j = 0; j < KEYS / 8; ++j) {
            simdgroup_load(w, st[sg] + 8 * j, KEYS);
            for (uint d = 0; d < HW / 8; ++d) {
                simdgroup_load(v, vt + 8 * j * HW + 8 * d, HW);
                simdgroup_multiply_accumulate(o[d], w, v, o[d]);
            }
        }
    }
    for (uint i = 0; i < 2; ++i) dt[sg][row * 8 + 2 * part + i] = 2 * part + i == row ? 1 / total : 0;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 scale;
    simdgroup_load(scale, dt[sg], 8);
    for (uint d = 0; d < HW / 8; ++d) {
        simdgroup_multiply(o[d], scale, o[d]);
        simdgroup_store(o[d], mixed + (ulong)first * MODEL_WIDTH + head * HW + 8 * d, MODEL_WIDTH);
    }
}

// y[i] = the sum of the p.y partial products of a split-K matmul, p.x floats apart, in a fixed order.
kernel void reduce(device float *y [[buffer(0)]], device const float *parts [[buffer(1)]], constant uint2 &p [[buffer(2)]],
                   uint i [[thread_position_in_grid]])
{
    float sum = parts[i];
    for (uint z = 1; z < p.y; ++z) sum += parts[(ulong)z * p.x + i];
    y[i] = sum;
}

kernel void add(device float *x [[buffer(0)]], device const float *y [[buffer(1)]], uint i [[thread_position_in_grid]])
{
    x[i] += y[i];
}
