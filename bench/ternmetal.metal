// ternmetal.metal: ternary-format expert kernels for bench/ternmetal.m.
// The host compiles this text appended to runtime/metal_experts.metal (production kernels, unchanged, with its header
// inlined), so metal_expert_args, metal_expert_stats, expert_half and expert_project_tokens come from there.
//
// Weight layout of every format: 4-row tile = 8 bytes (4 FP16 row units) + groups * group_bytes(F); group = 64 columns.
// Q4  136 B: 4 scale codes, 4 zeros, 128 B nibbles (production).
// T2S  68 B: 4 scale codes, 64 B crumbs (production 2-bit payload, no zero bytes; value = code - 1).
// T16  56 B: 4 scale codes, 52 B trits (quant.c t1_pack), decoded with (uint8)(q * 3^d) * 3 >> 8.
// BP   68 B: 4 scale codes, 4 x 8 B positive masks, 4 x 8 B negative masks (one 64-bit mask pair per row).
// SP   84 B: T2S + per row two corrections (one per 32 columns): 5-bit index | int8 value << 5. weight += value / 64 steps.
using namespace metal;

constant uchar P3[5] = {1, 3, 9, 27, 81};
enum { F_Q4, F_T2S, F_T16, F_BP, F_BPM, F_SP };
constexpr uint group_bytes(uint f) { return f == F_Q4 ? 136 : f == F_T16 ? 56 : f == F_SP ? 84 : 68; }

static inline uchar4 ld4(device const uchar *p) { return *(device const uchar4 *)p; }
static inline uint ld32(device const uchar *p) { return *(device const uint *)p; }

// Adds the integer products of this row's 64 codes with Tk activation rows into s[t]. g: the group (scale codes first).
template <uint F, uint Tk>
static inline void group_dot(device const uchar *g, uint row, device const char4 *q, uint ts, thread int4 *s)
{
    if (F == F_Q4) {
        for (uint b = 0; b < 16; ++b) {
            const int4 c = int4((ld4(g + 8 + 16 * (b % 8) + 4 * row) >> uchar(4 * (b / 8))) & uchar(15));
            for (uint t = 0; t < Tk; ++t) s[t] += c * int4(q[b + t * ts]);
        }
    } else if (F == F_T2S || F == F_SP) {
        for (uint b = 0; b < 16; ++b) {
            const int4 c = int4((ld4(g + 4 + 16 * (b % 4) + 4 * row) >> uchar(2 * (b / 4))) & uchar(3)) - 1;
            for (uint t = 0; t < Tk; ++t) s[t] += c * int4(q[b + t * ts]);
        }
        if (F == F_SP) {
            const uint cw = ld32(g + 68 + 4 * row);
            device const char *qc = (device const char *)q;
            for (uint t = 0; t < Tk; ++t) {
                int corr = 0;
                for (uint h = 0; h < 2; ++h) {
                    const uint c = (cw >> (16 * h)) & 0xFFFF;
                    corr += ((int((c >> 5) & 255) ^ 128) - 128) * int(qc[4 * t * ts + 32 * h + (c & 31)]);
                }
                s[t] = s[t] * 64 + int4(corr, 0, 0, 0);
            }
        }
    } else if (F == F_T16) {
        for (uint m = 0; m < 3; ++m) {
            const uchar4 qb = ld4(g + 4 + 16 * m + 4 * row);
            for (uint d = 0; d < 5; ++d) {
                const uint p = 5 * m + d, b = (p % 4) * 4 + p / 4;
                const int4 c = int4((ushort4(uchar4(qb * P3[d])) * ushort(3)) >> 8) - 1;
                for (uint t = 0; t < Tk; ++t) s[t] += c * int4(q[b + t * ts]);
            }
        }
        const int4 c = int4((ushort4(uchar4(ld4(g + 52) * P3[row])) * ushort(3)) >> 8) - 1;  // trit vector 15: digit = row
        for (uint t = 0; t < Tk; ++t) s[t] += c * int4(q[15 + t * ts]);
    } else {  // F_BP: add / subtract (select) or F_BPM: multiply by the signed bit
        const uint2 pm = uint2(ld32(g + 4 + 8 * row), ld32(g + 8 + 8 * row));
        const uint2 nm = uint2(ld32(g + 36 + 8 * row), ld32(g + 40 + 8 * row));
        const uint4 sh = uint4(0, 1, 2, 3);
        for (uint b = 0; b < 16; ++b) {
            const uint pw = (b < 8 ? pm.x : pm.y) >> (4 * (b % 8)), nw = (b < 8 ? nm.x : nm.y) >> (4 * (b % 8));
            const uint4 pb = (uint4(pw) >> sh) & 1u, nb = (uint4(nw) >> sh) & 1u;
            for (uint t = 0; t < Tk; ++t) {
                const int4 x = int4(q[b + t * ts]);
                if (F == F_BP) s[t] += select(int4(0), x, pb != 0u) - select(int4(0), x, nb != 0u);
                else s[t] += (int4(pb) - int4(nb)) * x;
            }
        }
    }
}

// Adds one group's contribution (integer sum already reduced) to the accumulator.
template <uint F>
static inline float group_acc(float acc, int integer, float scale, metal_expert_stats in, device const uchar *g, uint row)
{
    if (F == F_Q4) {
        const float low = -(float(as_type<char>(g[4 + row])) * 0.5f) * scale;
        return fma(low, in.sum, fma(float(integer), scale * in.scale, acc));
    }
    return fma(float(integer), scale * in.scale * (F == F_SP ? 1.0f / 64 : 1.0f), acc);
}

// Production structure: one thread per output row, Tk consecutive tokens, same dispatch as affine_expert_project[_pair].
template <uint F, uint Tk>
static inline void tern_rows(device const uchar *weights, device const char4 *q, device const metal_expert_stats *stats,
                             device float *out, constant metal_expert_args &a, uint row_id, uint first)
{
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
    if (row_id >= a.rows || first >= a.tokens) return;
    const uint groups = a.cols / 64, row = row_id % 4;
    device const uchar *tile = weights + ulong(row_id / 4) * (8 + groups * group_bytes(F));
    const float unit = expert_half(((device const ushort *)tile)[row]);
    tile += 8;
    const uint start = first * groups;
    float acc[Tk] = {};
    for (uint g = 0; g < groups; ++g, tile += group_bytes(F)) {
        int4 s[Tk] = {};
        group_dot<F, Tk>(tile, row, q + 16 * (start + g), 16 * groups, s);
        const float scale = unit * float(tile[row]);
        for (uint t = 0; t < Tk; ++t)
            acc[t] = group_acc<F>(acc[t], s[t].x + s[t].y + s[t].z + s[t].w, scale, stats[start + t * groups + g], tile, row);
    }
    for (uint t = 0; t < Tk; ++t) out[ulong(first + t) * a.rows + row_id] = acc[t];
}

// Wide structure for tiny decode matrices: one simdgroup per 4-row tile, lane = 4 * group slot + row, groups strided by 8
// across the lanes, then a shuffle-xor reduction over the 8 slots. Needs groups % 8 == 0 and tokens % Tk == 0.
template <uint F, uint Tk>
static inline void tern_wide(device const uchar *weights, device const char4 *q, device const metal_expert_stats *stats,
                             device float *out, constant metal_expert_args &a, uint tile_id, uint first, uint lane)
{
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
    if (4 * tile_id >= a.rows || first >= a.tokens) return;
    const uint groups = a.cols / 64, row = lane % 4, slot = lane / 4;
    device const uchar *tile = weights + ulong(tile_id) * (8 + groups * group_bytes(F));
    const float unit = expert_half(((device const ushort *)tile)[row]);
    tile += 8;
    const uint start = first * groups;
    float acc[Tk] = {};
    for (uint g = slot; g < groups; g += 8) {
        device const uchar *grp = tile + g * group_bytes(F);
        int4 s[Tk] = {};
        group_dot<F, Tk>(grp, row, q + 16 * (start + g), 16 * groups, s);
        const float scale = unit * float(grp[row]);
        for (uint t = 0; t < Tk; ++t)
            acc[t] = group_acc<F>(acc[t], s[t].x + s[t].y + s[t].z + s[t].w, scale, stats[start + t * groups + g], grp, row);
    }
    for (uint t = 0; t < Tk; ++t) {
        acc[t] += simd_shuffle_xor(acc[t], 4);
        acc[t] += simd_shuffle_xor(acc[t], 8);
        acc[t] += simd_shuffle_xor(acc[t], 16);
        if (lane < 4) out[ulong(first + t) * a.rows + 4 * tile_id + lane] = acc[t];
    }
}

#define ARGS device const uchar *w [[buffer(0)]], device const char4 *q [[buffer(1)]], device const char4 *r [[buffer(2)]], \
             device const metal_expert_stats *st [[buffer(3)]], device float *out [[buffer(4)]], \
             constant metal_expert_args &a [[buffer(5)]]
#define ROW_KERNEL(tag, F, Tk) \
    kernel void row_##tag##_##Tk(ARGS, uint2 tid [[thread_position_in_grid]]) \
    { \
        const uint first = Tk * tid.y; \
        if (first + Tk <= a.tokens) tern_rows<F, Tk>(w, q, st, out, a, tid.x, first); \
        else for (uint t = first; t < a.tokens; ++t) tern_rows<F, 1>(w, q, st, out, a, tid.x, t); \
    }
#define WIDE_KERNEL(tag, F, Tk) \
    kernel void wide_##tag##_##Tk(ARGS, uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) \
    { tern_wide<F, Tk>(w, q, st, out, a, tg.x, Tk * tg.y, lane); }
#define ALL(tag, F) ROW_KERNEL(tag, F, 1) ROW_KERNEL(tag, F, 2) ROW_KERNEL(tag, F, 4) WIDE_KERNEL(tag, F, 1) WIDE_KERNEL(tag, F, 4)
ALL(q4, F_Q4) ALL(t2s, F_T2S) ALL(t16, F_T16) ALL(bp, F_BP) ALL(bpm, F_BPM) ALL(sp, F_SP)

// The production kernel template, unchanged, four tokens per thread (production ships 1 and 2).
kernel void prod_tok4(ARGS, uint2 tid [[thread_position_in_grid]])
{
    expert_project_tokens<4>(w, q, r, st, out, a, tid.x, 4 * tid.y);
}

// Bitplane masks with simd_sum: one simdgroup per output row, lane = column pair of every group, a single simd_sum at the
// end (the per-group scale is applied lane-locally, so no per-group reduction is needed).
kernel void bps(ARGS, uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
{
#pragma clang fp contract(off)
    const uint groups = a.cols / 64, row_id = tg.x, token = tg.y, row = row_id % 4;
    if (row_id >= a.rows || token >= a.tokens) return;
    device const uchar *tile = w + ulong(row_id / 4) * (8 + groups * 68);
    const float unit = expert_half(((device const ushort *)tile)[row]);
    tile += 8;
    float acc = 0;
    for (uint g = 0; g < groups; ++g, tile += 68) {
        const uint word = lane < 16 ? 0 : 4, sh = 2 * (lane % 16);
        const uint pb = (ld32(tile + 4 + 8 * row + word) >> sh) & 3, nb = (ld32(tile + 36 + 8 * row + word) >> sh) & 3;
        const int2 x = int2(((device const char2 *)q)[(ulong(token) * groups + g) * 32 + lane]);
        const int part = (pb & 1 ? x.x : 0) - (nb & 1 ? x.x : 0) + (pb & 2 ? x.y : 0) - (nb & 2 ? x.y : 0);
        acc = fma(float(part), unit * float(tile[row]) * st[token * groups + g].scale, acc);
    }
    acc = simd_sum(acc);
    if (lane == 0) out[ulong(token) * a.rows + row_id] = acc;
}

kernel void noop(device float *o [[buffer(0)]], uint t [[thread_position_in_grid]]) { if (t == 0xFFFFFFFFu) o[0] = 0; }
