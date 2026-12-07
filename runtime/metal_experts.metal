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
