#include <metal_stdlib>
#include "metal_ops.h"
#include "metal_experts.metal"
using namespace metal;

inline float reduce_simdgroups(threadgroup const float *partial)
{
    float sum = 0;
    for (uint s = 0; s < METAL_OP_SIMDGROUPS; ++s) sum += partial[s];
    return sum;
}

inline float inverse_rms_f32(device const float *row, threadgroup float *partial, uint width, float eps,
                             uint tid, uint group, uint lane, uint threads)
{
    float squares = 0;
    for (uint i = tid; i < width; i += threads) squares = fma(row[i], row[i], squares);
    squares = simd_sum(squares);
    if (!lane) partial[group] = squares;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return 1.0f / sqrt(reduce_simdgroups(partial) / (float)width + eps);
}

// FP32 RMS normalization of one embedding or controller row, with optional per-channel gain.
kernel void rms_norm_f32(device const float *input [[buffer(0)]], device const float *gain [[buffer(1)]],
                         device float *output [[buffer(2)]], constant metal_norm_args &p [[buffer(3)]],
                         uint token [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint group [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                         uint threads [[threads_per_threadgroup]])
{
    if (threads != METAL_OP_THREADS || !p.width) return;
    threadgroup float partial[METAL_OP_SIMDGROUPS];
    const ulong row = (ulong)token * p.width;
    const float inv = inverse_rms_f32(input + row, partial, p.width, p.eps, tid, group, lane, threads);
    for (uint i = tid; i < p.width; i += threads) {
        const float x = input[row + i] * inv;
        output[row + i] = p.weighted ? x * gain[i] : x;
    }
}

// Only the staged copy of the carry is normalized. Stream gains repeat for each token.
kernel void hyper_norm_f32(device float *carry [[buffer(0)]], device const float *gain [[buffer(1)]],
                           constant metal_hyper_args &p [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]], uint group [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float partial[METAL_OP_SIMDGROUPS];
    device float *x = carry + (ulong)row * p.width;
    const float inv = inverse_rms_f32(x, partial, p.width, p.eps, tid, group, lane, METAL_OP_THREADS);
    for (uint i = tid; i < p.width; i += METAL_OP_THREADS)
        x[i] = (x[i] * inv) * gain[(row % p.streams) * p.width + i];
}

kernel void hyper_mid_f32(device float *down [[buffer(0)]], constant metal_hyper_args &p [[buffer(1)]],
                          uint i [[thread_position_in_grid]])
{
    const float d = down[i] / float(p.streams);
    down[i] = d / (1.0f + exp(-d));
}

kernel void hyper_mix_f32(device const float *hn [[buffer(0)]], device const float *mix [[buffer(1)]],
                          device float *output [[buffer(2)]], device float *inject [[buffer(3)]],
                          constant metal_hyper_args &p [[buffer(4)]], uint i [[thread_position_in_grid]])
{
    const ulong start = (ulong)(i / p.width) * p.streams * p.width + i % p.width;
    float sum = 0;
    for (uint s = 0; s < p.streams; ++s) {
        const ulong j = start + (ulong)s * p.width;
        sum = fma(1.0f / (1.0f + exp(-mix[j])), hn[j], sum);
    }
    output[i] = sum / float(p.streams);
    for (uint s = i % p.width; s < p.injections; s += p.width) {
        const ulong j = (ulong)(i / p.width) * p.streams + s;
        inject[j] = 2.0f / (1.0f + exp(-inject[j] / float(p.streams)));
    }
}

// For each token, concatenate the separately normalized hidden and message rows.
kernel void rms_norm_pair_f32(device const float *hidden [[buffer(0)]], device const float *message [[buffer(1)]],
                              device float *output [[buffer(2)]], constant metal_norm_args &p [[buffer(3)]],
                              uint2 tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                              uint group [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                              uint2 shape [[threads_per_threadgroup]])
{
    if (shape.x != METAL_OP_THREADS || shape.y != 1 || tile.y > 1 || !p.width) return;
    threadgroup float partial[METAL_OP_SIMDGROUPS];
    device const float *row = (tile.y ? message : hidden) + (ulong)tile.x * p.width;
    device float *out = output + ((ulong)tile.x * 2 + tile.y) * p.width;
    const float inv = inverse_rms_f32(row, partial, p.width, p.eps, tid, group, lane, shape.x);
    for (uint i = tid; i < p.width; i += shape.x) out[i] = row[i] * inv;
}

// One SIMD group per weight row, shared across a pair of FP32 activation rows.
kernel void bf16_project_f32(device const ushort *weights [[buffer(0)]], device const float *input [[buffer(1)]],
                             device float *output [[buffer(2)]], constant metal_bf16_args &p [[buffer(3)]],
                             uint2 tile [[threadgroup_position_in_grid]], uint group [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]], uint2 shape [[threads_per_threadgroup]])
{
    const uint row = tile.x * METAL_OP_SIMDGROUPS + group, token = 2 * tile.y;
    if (shape.x != METAL_OP_THREADS || shape.y != 1 || row >= p.rows || token >= p.tokens) return;
    const bool pair = token + 1 < p.tokens;
    device const ushort *w = weights + (ulong)row * p.cols;
    device const float *x = input + (ulong)token * p.cols;
    float a = 0, b = 0;
    for (ulong c = lane; c < p.cols; c += METAL_OP_SIMD_WIDTH) {
        const float value = as_type<float>((uint)w[c] << 16);
        a = fma(value, x[c], a);
        if (pair) b = fma(value, x[c + p.cols], b);
    }
    a = simd_sum(a), b = simd_sum(b);
    if (!lane) {
        const ulong at = (ulong)token * p.rows + row;
        output[at] = a;
        if (pair) output[at + p.rows] = b;
    }
}

// Up to 8 rows per BF16 weight read, with the bits of the CPU's dot_bf16: a lane keeps one of its 8 FMA chains for one row
// in each of two tiles of 4. Columns come in whole groups of 8.
template <uint Tokens>
kernel void bf16_batch(device const ushort *weights [[buffer(0)]], device const float *input [[buffer(1)]],
                       device float *output [[buffer(2)]], constant metal_batch_args &a [[buffer(3)]],
                       uint tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
{
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
    constexpr uint Tiles = METAL_BATCH_BF16_ROWS / 4;
    device const float *x[Tokens];
    for (uint t = 0; t < Tokens; ++t) x[t] = input + ulong(a.row[min(t, a.tokens - 1)]) * a.cols;
    device const ushort *w[Tiles];
    float chain[Tiles][Tokens];
    const uint row = METAL_BATCH_BF16_ROWS * tile + lane % 4;
    for (uint k = 0; k < Tiles; ++k) {
        w[k] = weights + ulong(min(row + 4 * k, a.rows - 1)) * a.cols;
        for (uint t = 0; t < Tokens; ++t) chain[k][t] = 0;
    }
    for (uint c = lane / 4; c < a.cols; c += 8) {
        float v[Tokens];
        for (uint t = 0; t < Tokens; ++t) v[t] = x[t][c];
        for (uint k = 0; k < Tiles; ++k) {
            const float value = as_type<float>(ushort2(0, w[k][c]));
            for (uint t = 0; t < Tokens; ++t) chain[k][t] = fma(value, v[t], chain[k][t]);
        }
    }
    for (uint k = 0; k < Tiles; ++k)
        for (uint t = 0; t < Tokens; ++t) {
            float y = chain[k][t];
            y += simd_shuffle_xor(y, 16);
            y += simd_shuffle_xor(y, 4);
            y += simd_shuffle_xor(y, 8);
            if (lane < 4 && t < a.tokens && row + 4 * k < a.rows) output[ulong(t) * a.rows + row + 4 * k] = y;
        }
}
#define BF16_BATCH(T) template [[host_name("bf16_batch_" #T)]] kernel void bf16_batch<T>( \
    device const ushort *, device const float *, device float *, constant metal_batch_args &, uint, uint);
BF16_BATCH(1) BF16_BATCH(2) BF16_BATCH(3) BF16_BATCH(4) BF16_BATCH(8)

// Four SIMD groups each compute a 16 x 16 quadrant. Zero-fill both panels
// before the collective loads, then scatter only live cells from the last tile.
kernel void bf16_project_tiled_f32(device const ushort *weights [[buffer(0)]], device const float *input [[buffer(1)]],
                                    device float *output [[buffer(2)]], constant metal_bf16_args &p [[buffer(3)]],
                                    uint2 tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float w[32 * 16], x[32 * 16], result[32 * 32];
    const uint r0 = tile.x * 32, t0 = tile.y * 32, r = (sg % 2) * 16, t = (sg / 2) * 16;
    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 2; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    for (ulong base = 0; base < p.cols; base += 16) {
        for (uint i = tid; i < 512; i += METAL_OP_THREADS) {
            const uint row = r0 + i / 16, token = t0 + i / 16;
            const ulong c = base + i % 16;
            w[i] = row < p.rows && c < p.cols ? as_type<float>(uint(weights[(ulong)row * p.cols + c]) << 16) : 0;
            x[i] = token < p.tokens && c < p.cols ? input[(ulong)token * p.cols + c] : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < 16; k += 8) {
            simdgroup_float8x8 a[2], b[2];
            for (uint i = 0; i < 2; ++i) {
                simdgroup_load(a[i], x + (t + 8 * i) * 16 + k, 16);
                simdgroup_load(b[i], w + (r + 8 * i) * 16 + k, 16, ulong2(0), true);
            }
            for (uint i = 0; i < 2; ++i)
                for (uint j = 0; j < 2; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 2; ++j) simdgroup_store(acc[i][j], result + (t + 8 * i) * 32 + r + 8 * j, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 1024; i += METAL_OP_THREADS) {
        const uint row = r0 + i % 32, token = t0 + i / 32;
        if (row < p.rows && token < p.tokens) output[(ulong)token * p.rows + row] = result[i];
    }
}

// Gate and optional scalar mix occupy disjoint regions of the branch workspace.
kernel void shared_activate_f32(device float *gate [[buffer(0)]], device const float *up [[buffer(1)]],
                                device float *mix [[buffer(2)]], constant uint &gated_tokens [[buffer(3)]],
                                uint i [[thread_position_in_grid]])
{
    const float g = gate[i];
    gate[i] = (g / (1.0f + exp(-g))) * up[i];
    if (i < gated_tokens) mix[i] = 1.0f / (1.0f + exp(-mix[i]));
}

// Match the CPU projection selected for this pass. SME accumulates one FMA chain, the NEON kernel two float4 chains.
kernel void bf16_project_ordered_f32(device const ushort *weights [[buffer(0)]], device const float *input [[buffer(1)]],
                                     device float *output [[buffer(2)]], constant metal_bf16_ordered_args &p [[buffer(3)]],
                                     uint2 point [[thread_position_in_grid]])
{
    const uint row = point.x, t = point.y;
    if (row >= p.rows || t >= p.tokens) return;
    const device ushort *w = weights + (ulong)row * p.cols;
    const device float *x = input + (ulong)t * p.cols;
    float value = 0;
    if (p.sme) {
        for (uint c = 0; c < p.cols; ++c) value = fma(as_type<float>((uint)w[c] << 16), x[c], value);
    } else {
        float4 low = 0, high = 0;
        for (uint c = 0; c < p.cols; c += 8) {
            const float4 a = as_type<float4>(uint4(w[c], w[c + 1], w[c + 2], w[c + 3]) << 16);
            const float4 b = as_type<float4>(uint4(w[c + 4], w[c + 5], w[c + 6], w[c + 7]) << 16);
            low = fma(a, float4(x[c], x[c + 1], x[c + 2], x[c + 3]), low);
            high = fma(b, float4(x[c + 4], x[c + 5], x[c + 6], x[c + 7]), high);
        }
        const float4 sum = low + high;
        value = (sum.x + sum.y) + (sum.z + sum.w);
    }
    output[(ulong)t * p.rows + row] = value;
}

// One read of block attention residuals. Sources are [source][token][channel], queries [query][channel], and the
// output [query][token][channel]. Every source is RMS-normalized for both its logit and its contribution to the read.
kernel void block_residual_read(device const float *sources [[buffer(0)]], device const float *queries [[buffer(1)]],
                                device float *output [[buffer(2)]], constant metal_residual_args &p [[buffer(3)]],
                                uint2 tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                uint group [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                uint2 shape [[threads_per_threadgroup]])
{
    const uint threads = shape.x;
    if (threads != METAL_OP_THREADS || shape.y != 1 || !p.width || !p.sources || p.sources > METAL_RESIDUAL_SOURCES || tile.x >= p.tokens)
        return;
    threadgroup float partial[METAL_RESIDUAL_SOURCES][METAL_OP_SIMDGROUPS];
    threadgroup float inv[METAL_RESIDUAL_SOURCES], weight[METAL_RESIDUAL_SOURCES];
    const ulong stride = (ulong)p.tokens * p.width, row = (ulong)tile.x * p.width;
    for (uint j = 0; j < p.sources; ++j) {
        device const float *x = sources + (ulong)j * stride + row;
        float squares = 0;
        for (uint i = tid; i < p.width; i += threads) squares = fma(x[i], x[i], squares);
        squares = simd_sum(squares);
        if (!lane) partial[j][group] = squares;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < p.sources) inv[tid] = 1.0f / sqrt(reduce_simdgroups(partial[tid]) / (float)p.width + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const float *q = queries + (ulong)tile.y * p.width;
    for (uint j = 0; j < p.sources; ++j) {
        device const float *x = sources + (ulong)j * stride + row;
        float dot = 0;
        for (uint i = tid; i < p.width; i += threads) dot = fma(q[i], x[i] * inv[j], dot);
        dot = simd_sum(dot);
        if (!lane) partial[j][group] = dot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!tid) {
        const float scale = 1.0f / sqrt((float)p.width);
        float peak = -INFINITY, total = 0;
        for (uint j = 0; j < p.sources; ++j) {
            weight[j] = reduce_simdgroups(partial[j]) * scale;
            peak = max(peak, weight[j]);
        }
        for (uint j = 0; j < p.sources; ++j) {
            weight[j] = exp(weight[j] - peak);
            total += weight[j];
        }
        for (uint j = 0; j < p.sources; ++j) weight[j] /= total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < p.width; i += threads) {
        float value = 0;
        for (uint j = 0; j < p.sources; ++j) value = fma(weight[j], sources[(ulong)j * stride + row + i] * inv[j], value);
        output[(ulong)tile.y * stride + row + i] = value;
    }
}

// The loop's message epilogue after the three controller projections (FP32 input and output).
kernel void message_mix_f32(device const float *hidden [[buffer(0)]], device const float *message [[buffer(1)]],
                            device const float *forget [[buffer(2)]], device const float *gain [[buffer(3)]],
                            device float *output [[buffer(4)]], uint i [[thread_position_in_grid]])
{
    output[i] = (1.0f - tanh(forget[i])) * hidden[i] + tanh(gain[i]) * message[i];
}

kernel void logits_softcap_f32(device float *logits [[buffer(0)]], constant float &cap [[buffer(1)]],
                                uint i [[thread_position_in_grid]])
{
    if (cap > 0) logits[i] = cap * tanh(logits[i] / cap);
}

// The CPU stages the live prefix of the per-visit convolution ring ahead of the current block.
// The kernel reads only that view. Updating the ring remains part of the caller's existing state transition.
kernel void depthwise_conv_f32(device const float *input [[buffer(0)]], device const float *fixed [[buffer(1)]],
                               device const float *dynamic [[buffer(2)]], device float *output [[buffer(3)]],
                               constant metal_conv_args &p [[buffer(4)]], uint index [[thread_position_in_grid]])
{
#pragma clang fp contract(off)
    if (index >= p.tokens * p.channels) return;
    const uint t = index / p.channels, c = index % p.channels, current = p.history + t;
    float sum = 0;
    if (p.head_width) {
        const uint groups = p.channels / p.head_width;
        const ulong row = ((ulong)t * groups + c / p.head_width) * p.taps;
        for (uint back = 0; back < p.taps && back <= current; ++back) {
            const float coefficient = fixed[(ulong)back * p.channels + c] + dynamic[row + back];
            sum += input[(ulong)(current - back) * p.channels + c] * coefficient;
        }
    } else {
        const uint first = p.taps - 1 - min(current, p.taps - 1);
        for (uint j = first; j < p.taps; ++j) {
            const uint back = p.taps - 1 - j;
            sum += input[(ulong)(current - back) * p.channels + c] * fixed[(ulong)c * p.taps + j];
        }
    }
    output[index] = (sum + input[(ulong)current * p.channels + c]) / p.divisor;
}

// CPU-prepared queries and CPU-rounded positional or ring KV. Four SIMD groups handle four query
// rows independently for this head. The running maximum keeps exponentials bounded.
kernel void attention_fp16(device const float *query [[buffer(0)]], device const half *keys [[buffer(1)]],
                            device const half *values [[buffer(2)]], device const float *relative [[buffer(3)]],
                            device const float *sinks [[buffer(4)]], device const float *projection [[buffer(5)]],
                            device float *out [[buffer(6)]], constant metal_attention_args &p [[buffer(7)]],
                            uint2 tile [[threadgroup_position_in_grid]], uint group [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]])
{
    const uint t = tile.x * METAL_OP_SIMDGROUPS + group, h = tile.y;
    if (t >= p.tokens) return;
    const uint last = p.position + t;
    const uint first = p.window && last + 1 > p.window ? last + 1 - p.window : 0;
    const uint kv = h / (p.heads / p.kv_heads), stride = p.kv_heads * p.head_width;
    const ulong head = (ulong)t * p.heads + h, row = head * p.head_width;
    float q[4] = {0, 0, 0, 0}, acc[4] = {0, 0, 0, 0};
    for (uint j = 0, d = lane; d < p.head_width; ++j, d += METAL_OP_SIMD_WIDTH) q[j] = query[row + d] * p.scale;
    float top = p.sinks ? sinks[head] : -INFINITY, total = p.sinks ? 1.0f : 0.0f;
    for (uint k = first; k <= last; ++k) {
        const ulong at = (ulong)(k - p.first_key) * stride + kv * p.head_width;
        float score = 0;
        for (uint j = 0, d = lane; d < p.head_width; ++j, d += METAL_OP_SIMD_WIDTH)
            score = fma(q[j], float(keys[at + d]), score);
        score = simd_sum(score);
        const uint distance = last - k;
        if (p.rank && distance < p.extent) {
            float bias = 0;
            if (!lane)
                for (uint r = 0; r < p.rank; ++r)
                    bias += relative[head * p.rank + r] * projection[(ulong)r * p.extent + distance];
            score += simd_sum(bias);
        }
        const float maximum = max(score, top);
        const float past = total > 0 ? exp(top - maximum) : 0, next = exp(score - maximum);
        total = total * past + next;
        top = maximum;
        for (uint j = 0, d = lane; d < p.head_width; ++j, d += METAL_OP_SIMD_WIDTH)
            acc[j] = fma(next, float(values[at + d]), acc[j] * past);
    }
    for (uint j = 0, d = lane; d < p.head_width; ++j, d += METAL_OP_SIMD_WIDTH) out[row + d] = acc[j] / total;
}

// The NEON FP16 tile's exact two-vector FMA chains and pairwise reduction, one output per thread.
kernel void attention_qk_ordered(device const float *query [[buffer(0)]], device const half *keys [[buffer(1)]],
                                 device float *scores [[buffer(2)]], device const ushort *mask [[buffer(3)]],
                                 constant metal_qk_args &p [[buffer(4)]],
                                 uint2 point [[thread_position_in_grid]])
{
    const uint k = point.x, row = point.y;
    if (k >= p.keys || row >= p.tokens * p.heads) return;
    if (p.mask_stride && !(mask[(row / p.heads) * p.mask_stride + k / 16] & (1u << (k % 16)))) {
        scores[row * p.keys + k] = -INFINITY;
        return;
    }
    const uint head = row % p.heads, kv = head / (p.heads / p.kv_heads);
    query += (ulong)row * p.head_width;
    keys += ((ulong)k * p.kv_heads + kv) * p.head_width;
    float4 low = 0, high = 0;
    for (uint c = 0; c < p.head_width; c += 8) {
        const float4 q0 = float4(query[c], query[c + 1], query[c + 2], query[c + 3]) * p.scale;
        const float4 q1 = float4(query[c + 4], query[c + 5], query[c + 6], query[c + 7]) * p.scale;
        const float4 k0 = float4(keys[c], keys[c + 1], keys[c + 2], keys[c + 3]);
        const float4 k1 = float4(keys[c + 4], keys[c + 5], keys[c + 6], keys[c + 7]);
        low = fma(q0, k0, low);
        high = fma(q1, k1, high);
    }
    const float4 sum = low + high;
    scores[(ulong)row * p.keys + k] = (sum.x + sum.y) + (sum.z + sum.w);
}
