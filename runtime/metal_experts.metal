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

kernel void affine_expert_project(device const uchar *weights [[buffer(0)]], device const char4 *q [[buffer(1)]],
                                  device const char4 *r [[buffer(2)]], device const metal_expert_stats *stats [[buffer(3)]],
                                  device float *out [[buffer(4)]], constant metal_expert_args &a [[buffer(5)]],
                                  uint2 tid [[thread_position_in_grid]])
{
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
    if (tid.x >= a.rows || tid.y >= a.tokens) return;
    const uint groups = a.cols / 64, group_bytes = 4 * (2 + 8 * a.bits), row = tid.x % 4;
    device const uchar *tile = weights + ulong(tid.x / 4) * (8 + groups * group_bytes);
    const float unit = expert_half(((device const ushort *)tile)[row]);
    tile += 8;
    const uint start = tid.y * groups;
    float acc = 0;
    for (uint g = 0; g < groups; ++g, tile += group_bytes) {
        int4 sum(0), residual(0);
        const uint col = 16 * (start + g);
        for (uint b = 0; b < 16; ++b) {
            const int4 code = int4(expert_codes(tile + 8, row, a.bits, b));
            sum += code * int4(q[col + b]);
            if (a.residual) residual += code * int4(r[col + b]);
        }
        if (a.residual) sum = 254 * sum + residual;
        const int integer = sum.x + sum.y + sum.z + sum.w;
        const float scale = unit * float(tile[row]);
        const float low = -(float(as_type<char>(tile[4 + row])) * 0.5f) * scale;
        const metal_expert_stats input = stats[start + g];
        const float step = input.scale * (a.residual ? 1.0f / 254 : 1.0f);
        acc = fma(float(integer), scale * step, acc);
        acc = fma(low, input.sum, acc);
        if (!a.residual && a.centered) acc = fma(scale * (float((1u << a.bits) - 1) / 2), input.rest, acc);
    }
    out[ulong(tid.y) * a.rows + tid.x] = acc;
}
