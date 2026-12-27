#include <metal_stdlib>
#include "metal_experts.h"
using namespace metal;

// Widen the FP16 row unit by bits, including tiny units that a native half operation could flush.
static inline float expert_half(ushort bits)
{
    const uint sign = uint(bits & 0x8000) << 16, exponent = (bits >> 10) & 31, fraction = bits & 1023;
    if (!exponent) return as_type<float>(sign | as_type<uint>(float(fraction) * 0x1p-24f));
    const uint widened = exponent == 31 ? 255 : exponent + 112;
    return as_type<float>(sign | (widened << 23) | (fraction << 13));
}

// Modelc's 4-row, 64-column affine tiles. Each block contains 4 consecutive codes of this row.
static inline uchar4 expert_codes(device const uchar *packed, uint row, uint bits, uint block)
{
    const uint lane = 4 * row;
    if (bits == 4) {
        const uchar4 n = *(device const uchar4 *)(packed + 16 * (block % 8) + lane);
        return (n >> uchar(4 * (block / 8))) & uchar(15);
    }
    uchar4 n = (*(device const uchar4 *)(packed + 16 * (block % 4) + lane) >> uchar(2 * (block / 4))) & uchar(3);
    if (bits == 3)
        n |= ((*(device const uchar4 *)(packed + 64 + 16 * (block % 2) + lane) >> uchar(block / 2)) & uchar(1)) << uchar(2);
    return n;
}

template <uint Tokens>
static inline void expert_project_tokens(device const uchar *weights, device const char4 *q, device const char4 *r,
                                         device const metal_expert_stats *stats, device float *out,
                                         constant metal_expert_args &a, uint row_id, uint first)
{
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
    if (row_id >= a.rows || first >= a.tokens) return;
    const uint groups = a.cols / 64, group_bytes = 4 * (2 + 8 * a.bits), row = row_id % 4;
    device const uchar *tile = weights + ulong(row_id / 4) * (8 + groups * group_bytes);
    const float unit = expert_half(((device const ushort *)tile)[row]);
    tile += 8;
    const uint start = first * groups;
    float acc[Tokens] = {};
    for (uint g = 0; g < groups; ++g, tile += group_bytes) {
        int4 sum[Tokens] = {}, residual[Tokens] = {};
        const uint col = 16 * (start + g);
        // The two activation rows share each packed code load and keep independent accumulators.
        for (uint b = 0; b < 16; ++b) {
            const int4 code = int4(expert_codes(tile + 8, row, a.bits, b));
            for (uint t = 0; t < Tokens; ++t) {
                const uint index = col + 16 * t * groups + b;
                sum[t] += code * int4(q[index]);
                if (a.residual) residual[t] += code * int4(r[index]);
            }
        }
        const float scale = unit * float(tile[row]);
        const float low = -(float(as_type<char>(tile[4 + row])) * 0.5f) * scale;
        for (uint t = 0; t < Tokens; ++t) {
            const int4 total = a.residual ? 254 * sum[t] + residual[t] : sum[t];
            const int integer = total.x + total.y + total.z + total.w;
            const metal_expert_stats input = stats[start + t * groups + g];
            const float step = input.scale * (a.residual ? 1.0f / 254 : 1.0f);
            acc[t] = fma(float(integer), scale * step, acc[t]);
            acc[t] = fma(low, input.sum, acc[t]);
            if (!a.residual && a.centered) acc[t] = fma(scale * (float((1u << a.bits) - 1) / 2), input.rest, acc[t]);
        }
    }
    for (uint t = 0; t < Tokens; ++t) out[ulong(first + t) * a.rows + row_id] = acc[t];
}

kernel void affine_expert_project(device const uchar *weights [[buffer(0)]], device const char4 *q [[buffer(1)]],
                                  device const char4 *r [[buffer(2)]], device const metal_expert_stats *stats [[buffer(3)]],
                                  device float *out [[buffer(4)]], constant metal_expert_args &a [[buffer(5)]],
                                  uint2 tid [[thread_position_in_grid]])
{
    expert_project_tokens<1>(weights, q, r, stats, out, a, tid.x, tid.y);
}

kernel void affine_expert_project_pair(device const uchar *weights [[buffer(0)]], device const char4 *q [[buffer(1)]],
                                       device const char4 *r [[buffer(2)]], device const metal_expert_stats *stats [[buffer(3)]],
                                       device float *out [[buffer(4)]], constant metal_expert_args &a [[buffer(5)]],
                                       uint2 tid [[thread_position_in_grid]])
{
    const uint first = 2 * tid.y;
    if (first + 1 < a.tokens) expert_project_tokens<2>(weights, q, r, stats, out, a, tid.x, first);
    else expert_project_tokens<1>(weights, q, r, stats, out, a, tid.x, first);
}

// Codes as FP16 without an integer conversion: 1024 + code has unit spacing.
static inline float4 batch_codes(ushort4 code) { return float4(as_type<half4>(ushort4(code | 0x6400)) - 1024.0h); }

// Up to 8 rows per weight read. A lane decodes whole groups of one weight row, and every row of the batch reuses the codes.
// A group's dot is at most 64 * 15 * 127, so its FP32 sum is the exact integer in any order. The epilogue then walks the
// groups in order, with the bits of expert_project_tokens and of the CPU tile.
template <uint Bits, uint Tokens>
kernel void affine_batch(device const uchar *weights [[buffer(0)]], device const half4 *q [[buffer(1)]],
                         device const metal_expert_stats *stats [[buffer(2)]], device float *out [[buffer(3)]],
                         constant metal_batch_args &a [[buffer(4)]], threadgroup float *sums [[threadgroup(0)]],
                         uint tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
{
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
    constexpr uint Tiles = METAL_BATCH_TILES(Tokens), Rows = 4 * Tiles, Words = Bits == 4 ? 8 : 4, Parts = 16 / Words;
    const uint groups = a.cols / 64, group_bytes = 4 * (2 + 8 * Bits), stride = 8 + groups * group_bytes, r = lane % 4;
    device const uchar *base = weights + ulong(Tiles * tile) * stride + 8;
    device const half4 *x[Tokens];
    for (uint t = 0; t < Tokens; ++t) x[t] = q + ulong(a.row[min(t, a.tokens - 1)]) * (a.cols / 4);
    for (uint g = lane / 4; g < groups; g += 8) {
        device const uchar *payload = base + g * group_bytes + 8 + 4 * r;
        float sum[Tiles][Tokens];
        ushort4 high[Tiles][2];
        for (uint k = 0; k < Tiles; ++k) {
            for (uint t = 0; t < Tokens; ++t) sum[k][t] = 0;
            for (uint h = 0; Bits == 3 && h < 2; ++h)
                high[k][h] = ushort4(*(device const uchar4 *)(payload + k * stride + 64 + 16 * h));
        }
        for (uint w = 0; w < Words; ++w) {
            half4 v[Parts][Tokens];
            for (uint j = 0; j < Parts; ++j)
                for (uint t = 0; t < Tokens; ++t) v[j][t] = x[t][16 * g + w + Words * j];
            for (uint k = 0; k < Tiles; ++k) {
                const ushort4 packed = ushort4(*(device const uchar4 *)(payload + k * stride + 16 * w));
                for (uint j = 0; j < Parts; ++j) {
                    ushort4 code = Bits == 4 ? (packed >> ushort(4 * j)) & 15 : (packed >> ushort(2 * j)) & 3;
                    if (Bits == 3) code |= ((high[k][w % 2] >> ushort(w / 2 + 2 * j)) & 1) << 2;
                    const float4 c = batch_codes(code);
                    for (uint t = 0; t < Tokens; ++t) {
                        const float4 y = float4(v[j][t]);
                        sum[k][t] = fma(c.w, y.w, fma(c.z, y.z, fma(c.y, y.y, fma(c.x, y.x, sum[k][t]))));
                    }
                }
            }
        }
        for (uint k = 0; k < Tiles; ++k)
            for (uint t = 0; t < Tokens; ++t) sums[(g * Tokens + t) * Rows + 4 * k + r] = sum[k][t];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < Rows * min(Tokens, a.tokens); i += 32) {
        const uint row = i % Rows, t = i / Rows, l = row % 4;
        device const uchar *header = base + (row / 4) * stride;
        device const metal_expert_stats *input = stats + ulong(a.row[t]) * groups;
        const float unit = expert_half(((device const ushort *)(header - 8))[l]);
        float acc = 0;
        for (uint g = 0; g < groups; ++g, header += group_bytes) {
            const metal_expert_stats s = input[g];
            const float scale = unit * float(header[l]), low = -(float(as_type<char>(header[4 + l])) * 0.5f) * scale;
            acc = fma(sums[(g * Tokens + t) * Rows + row], scale * s.scale, acc);
            acc = fma(low, s.sum, acc);
            acc = fma(scale * (float((1u << Bits) - 1) / 2), s.rest, acc);
        }
        out[ulong(t) * a.rows + Rows * tile + row] = acc;
    }
}
#define AFFINE_BATCH(B, T) template [[host_name("affine_batch" #B "_" #T)]] kernel void affine_batch<B, T>( \
    device const uchar *, device const half4 *, device const metal_expert_stats *, device float *, \
    constant metal_batch_args &, threadgroup float *, uint, uint);
#define AFFINE_BATCHES(B) AFFINE_BATCH(B, 1) AFFINE_BATCH(B, 2) AFFINE_BATCH(B, 3) AFFINE_BATCH(B, 4) AFFINE_BATCH(B, 8)
AFFINE_BATCHES(2)
AFFINE_BATCHES(3)
AFFINE_BATCHES(4)

// runtime exp_neon, operation by operation: the CPU's bits.
static inline float4 batch_exp(float4 x)
{
#pragma clang fp contract(off)
    x = max(min(x, 88.0f), -88.0f);
    const float4 n = rint(x * 1.44269504088896341f);
    const float4 r = fma(-n, float4(-2.12194440e-4f), fma(-n, float4(0.693359375f), x));
    float4 p = fma(float4(1.9875691500e-4f), r, float4(1.3981999507e-3f));
    p = fma(p, r, float4(8.3334519073e-3f));
    p = fma(p, r, float4(4.1665795894e-2f));
    p = fma(p, r, float4(1.6666665459e-1f));
    p = fma(p, r, float4(5.0000001201e-1f));
    p = fma(p, r * r, r + 1.0f);
    return p * as_type<float4>((int4(n) + 127) << 23);
}

static inline float4 batch_swiglu(float4 gate, float4 up)
{
#pragma clang fp contract(off)
    return gate / (1.0f + batch_exp(-gate)) * up;
}

kernel void batch_swiglu_f32(device float4 *gate [[buffer(0)]], device const float4 *up [[buffer(1)]],
                             uint i [[thread_position_in_grid]])
{
    gate[i] = batch_swiglu(gate[i], up[i]);
}

// One quantized activation row per y, 128 columns per threadgroup: an optional SwiGLU, the block Hadamard rotation and signs,
// then integers and stats per 64 columns, in the CPU's order (runtime prepare_span). The capped SwiGLU uses Metal's tanh and
// exp, within a few units in the last place of the CPU's.
kernel void expert_quantize_f32(device const float4 *input [[buffer(0)]], device const float4 *up [[buffer(1)]],
                                device half4 *q [[buffer(2)]], device metal_expert_stats *stats [[buffer(3)]],
                                device const char4 *signs [[buffer(4)]], constant metal_quant_args &p [[buffer(5)]],
                                uint2 tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
{
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
    const uint col = 32 * tile.x + lane, width = p.cols / 4;
    const ulong at = ulong(tile.y) * width + col;
    const bool live = col < width;
    float4 v = 0;
    if (live) v = input[at];
    if (live && p.gated) {
        const float4 u = up[at];
        if (p.gate_cap > 0)
            v = tanh(v / p.gate_cap) * p.gate_cap * (1.0f / (1.0f + exp(-v))) * (tanh(u / p.up_cap) * p.up_cap);
        else v = batch_swiglu(v, u);
    }
    v = float4(v.y + v.x, v.x - v.y, v.w + v.z, v.z - v.w);
    v = float4(v.z + v.x, v.w + v.y, v.x - v.z, v.y - v.w);
    for (uint h = 1; 4 * h < p.block; h <<= 1) {
        const float4 other = simd_shuffle_xor(v, ushort(h));
        v = lane & h ? other - v : v + other;
    }
    if (live) v *= (1.0f / sqrt(float(p.block))) * float4(signs[col]);
    const uint first = lane & 16;
    float4 peak = 0, sum = 0, lost = 0;
    for (uint j = 0; j < 16; ++j) {
        const float4 a = simd_shuffle(v, ushort(first + j));
        peak = max(peak, abs(a));
        sum += a;
    }
    const float top = max(max(peak.x, peak.y), max(peak.z, peak.w)), scale = top > 0 ? top / 127 : 1;
    const float4 a = v * (1 / scale), code = rint(a), error = a - code;
    for (uint j = 0; j < 16; ++j) lost += simd_shuffle(error, ushort(first + j));
    if (!live) return;
    q[at] = half4(code);
    if (lane == first)
        stats[at / 16] = {scale, (sum.x + sum.y) + (sum.z + sum.w), scale * ((lost.x + lost.y) + (lost.z + lost.w))};
}

// Each row's experts in ascending order, as the CPU adds them.
kernel void expert_mix_f32(device const float4 *down [[buffer(0)]], device float4 *out [[buffer(1)]],
                           constant metal_mix_args &a [[buffer(2)]], uint2 p [[thread_position_in_grid]])
{
#pragma clang fp contract(off)
    const uint width = a.width / 4;
    float4 sum = 0;
    for (uint k = 0; k < a.count[p.y]; ++k) {
        const metal_route route = a.route[p.y][k];
        sum += down[ulong(route.row) * width + p.x] * route.weight;
    }
    out[ulong(p.y) * width + p.x] = sum;
}
