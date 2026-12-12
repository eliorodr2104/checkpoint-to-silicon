#pragma once
// Packed affine tiles and simdgroup GEMM. Callers instantiate their own host names.
// Pad activation and result storage to a whole token tile. Rows are whole row tiles.
#define GROUP 64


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
