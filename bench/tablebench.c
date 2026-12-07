/* The table-format kernels (runtime/tech/table.c) against compact codes, on the 0.5B's shapes: 24
 * layers of q, k, v (896 -> 896, 128, 128), o (896 -> 896), gate, up (896 -> 4864) and down (4864 -> 896) in memory, one
 * stack per format (compact 4 and 3 bits, table t4 and t3), random codes. The runtime is included whole and run as it
 * runs: matrix phases on its pool (MODEL_THREADS), SME through its fused path.
 * - check: table_rows (table_tile, table_panel4) against a scalar model of its arithmetic (runtime/tech/table.c's
 *   formula in C, codes read through the payload layout), bit for bit, at 1 and 5 tokens, 3 and 4 bits.
 * - decode: GB/s of the whole stack per token (matrix phases, activation preparation included, no attention).
 * - prefill: ms of the stack's SME phases at 32, 64, 128 and 512 tokens (512: two blocks of 256), int16 or int8 operands as the
 *   schedule's SME_INT16 says; MODEL_SME_LUTI=0 gives the NEON TBL expansion instead of LUTI4.
 * Build (DIR: any lowered 0.5B, for schedule.h; the weights are not read):
 *   xcrun clang -O3 -mcpu=apple-m4 -ffp-contract=off -fblocks -I DIR -Dmain=runtime_main bench/tablebench.c \
 *     -Wl,-sectcreate,__MODEL,__weights,DIR/weights.bin -o tablebench && MODEL_THREADS=4 ./tablebench [REPEATS] */
#include "../runtime/native.c"
#undef main

enum { LAYERS = 24, W = 896, F = 4864, KV = 128, FORMATS = 4 };
static const unsigned formats[FORMATS] = {4, 3, WEIGHT_TABLE | 4, WEIGHT_TABLE | 3};
static const char *const names[FORMATS] = {"compact 4", "compact 3", "table t4", "table t3"};
static const unsigned shape[7][2] = {{W, W}, {KV, W}, {KV, W}, {W, W}, {F, W}, {F, W}, {W, F}};  // rows, cols

static double now_ms(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1e6; }
static uint64_t seed = 0x9e3779b97f4a7c15ULL;
static uint64_t next(void) { seed ^= seed << 13, seed ^= seed >> 7, seed ^= seed << 17; return seed; }

// A matrix in format bits with random codes: units 0.01, compact headers random, table levels ascending.
static struct weight make(unsigned bits, unsigned rows, unsigned cols)
{
    const size_t bytes = matrix_bytes(bits, rows, cols);
    unsigned char *m = aligned_alloc(16384, (bytes + 16383) / 16384 * 16384);
    check(m != NULL, "bench: out of memory");
    for (size_t i = 0; i < bytes; ++i) m[i] = (unsigned char)next();
    const _Float16 unit = (_Float16)0.01f;
    unsigned char *rows_at = m;
    if (bits & WEIGHT_TABLE) {
        for (unsigned k = 0; k < 16; ++k) m[k] = (unsigned char)(int8_t)(k < (1u << (bits & 15)) ? -120 + (int)(240 * k / ((1u << (bits & 15)) - 1)) : 0);
        rows_at += TABLE_PREFIX;
        for (unsigned p = 0; p < rows / TABLE_PANEL; ++p)
            for (unsigned r = 0; r < TABLE_PANEL; ++r) memcpy(rows_at + (size_t)p * TABLE_PANEL * quant_row_bytes(bits, cols) + 2 * r, &unit, 2);
    } else {
        const size_t tile = 4 * quant_row_bytes(bits, cols);
        for (unsigned t = 0; t < rows / 4; ++t)
            for (unsigned r = 0; r < 4; ++r) memcpy(rows_at + t * tile + 2 * r, &unit, 2);
    }
    return (struct weight){(size_t)((uintptr_t)rows_at - (uintptr_t)weight_start), bits};
}

// The code of row r, column c of a table-format matrix (quant.h's layout).
static unsigned code_of(struct weight w, unsigned cols, unsigned r, unsigned c)
{
    const unsigned bits = w.bits & 15, g = c / 64, j = c % 64, rr = r % 32;
    const unsigned char *codes = weight_base(w) + (size_t)(r / 32) * 32 * quant_row_bytes(w.bits, cols) + 64;
    if (bits == 4) {
        const unsigned e = 4 * rr + j % 4;
        return codes[(g * 16 + j / 4) * 64 + e / 2] >> 4 * (e % 2) & 15;
    }
    const unsigned char *t = codes + ((size_t)(rr / 4) * (cols / 64) + g) * 96;
#define FIELD(k) t[16 * ((k) / 4) + 4 * (rr % 4) + (k) % 4]
    return (FIELD(j % 16) >> (2 * (j / 16)) & 3) | (FIELD(16 + j % 8) >> (2 * (j / 16) + j / 8 % 2) & 1) << 2;
#undef FIELD
}

static unsigned check_kernels(void)
{
    static struct activations in;
    static float x[8 * F], y[8 * F];
    unsigned bad = 0;
    for (unsigned i = 0; i < 8 * F; ++i) x[i] = (float)((int64_t)(next() % 2001) - 1000) / 300;
    static const unsigned which[3] = {0, 4, 6};  // q, gate (4864 rows), down (4864 columns)
    for (unsigned f = 2; f < FORMATS; ++f)
        for (unsigned i = 0; i < 3; ++i) {
            const unsigned s = which[i], rows = shape[s][0], cols = shape[s][1], tokens[2] = {1, 5};
            const struct weight w = make(formats[f], rows, cols);
            const int8x16_t lv = table_levels(w);
            int8_t level[16];
            vst1q_s8(level, lv);
            const float middle = table_middle(lv, formats[f] & 15);
            for (unsigned k = 0; k < 2; ++k) {
                quant_prepare(&in, x, cols, tokens[k], false);
                table_rows(w, rows, &in, 0, tokens[k], y, 0, rows);
                table_rows(w, rows, &in, 0, tokens[k], y, 4, 36);  // a unit not on a panel: table_tile only
                for (unsigned t = 0; t < tokens[k]; ++t)
                    for (unsigned r = 0; r < rows; ++r) {
                        uint16_t h;
                        memcpy(&h, weight_base(w) + (size_t)(r / 32) * 32 * quant_row_bytes(w.bits, cols) + 2 * (r % 32), 2);
                        float acc = 0;
                        for (unsigned g = 0; g < cols / 64; ++g) {
                            int32_t sum = 0;
                            for (unsigned j = 0; j < 64; ++j) sum += level[code_of(w, cols, r, 64 * g + j)] * in.q[t][64 * g + j];
                            acc = fmaf((float)sum, in.scale[t][g], acc);
                            if (CENTERED_CORRECTION) acc = fmaf(middle, in.rest[t][g], acc);
                        }
                        const float want = acc * fp16(h);
                        bad += memcmp(&want, y + (size_t)t * rows + r, 4) != 0;
                    }
            }
        }
    return bad;
}

int main(int argc, char **argv)
{
    const unsigned repeats = argc > 1 ? (unsigned)atoi(argv[1]) : 20;
    const unsigned bad = check_kernels();
    printf("tablebench: table_rows against the scalar model: %u mismatches (3 and 4 bits, q / gate / down, 1 and 5 tokens)\n", bad);
    static struct weight stack[FORMATS][LAYERS][7];
    double bytes[FORMATS] = {0};
    for (unsigned f = 0; f < FORMATS; ++f)
        for (unsigned l = 0; l < LAYERS; ++l)
            for (unsigned m = 0; m < 7; ++m)
                stack[f][l][m] = make(formats[f], shape[m][0], shape[m][1]), bytes[f] += (double)matrix_bytes(formats[f], shape[m][0], shape[m][1]);
    float *x = malloc((size_t)256 * F * sizeof(float)), *y[3];
    for (int k = 0; k < 3; ++k) y[k] = malloc((size_t)256 * F * sizeof(float));
    for (size_t i = 0; i < (size_t)256 * F; ++i) x[i] = (float)((int64_t)(next() % 2001) - 1000) / 300;
    // Decode: one token through the stack, as block_step's matrix phases; best of repeats, after one warm pass.
    for (unsigned f = 0; f < FORMATS; ++f) {
        double best = INFINITY;
        for (unsigned rep = 0; rep <= repeats; ++rep) {
            const double t0 = now_ms();
            for (unsigned l = 0; l < LAYERS; ++l) {
                const struct weight *s = stack[f][l];
                quant_multiply_many(3, s, y, (unsigned[]){W, KV, KV}, x, W, 1, false, INPUT_QKV);
                quant_multiply_many(1, s + 3, y, (unsigned[]){W}, x, W, 1, false, INPUT_O);
                quant_multiply_many(2, s + 4, y, (unsigned[]){F, F}, x, W, 1, true, INPUT_GATE_UP);
                quant_multiply_many(1, s + 6, y, (unsigned[]){W}, y[0], F, 1, false, INPUT_DOWN);
            }
            if (rep) best = fmin(best, now_ms() - t0);
        }
        printf("tablebench: decode %-9s %6.1f MB  %6.3f ms  %6.1f GB/s\n", names[f], bytes[f] / 1e6, best, bytes[f] / best / 1e6);
    }
#if SME_PREFILL
    use_sme = true, sme_tokens = 32, sme_profiling = getenv("MODEL_PROFILE") != NULL;
    fused_luti = !getenv("MODEL_SME_LUTI") || strcmp(getenv("MODEL_SME_LUTI"), "0");
    static const unsigned lengths[4] = {32, 64, 128, 512};
    for (unsigned li = 0; li < 4; ++li)
        for (unsigned f = 0, tokens = lengths[li]; f < FORMATS; ++f) {
            double best = INFINITY;
            for (unsigned rep = 0; rep <= (repeats + 3) / 4 + (tokens < 128 ? 3 : 0); ++rep) {
                const double t0 = now_ms();
                for (unsigned done = 0; done < tokens; done += 256) {
                    const unsigned n = tokens - done < 256 ? tokens - done : 256;
                    for (unsigned l = 0; l < LAYERS; ++l) {
                        const struct weight *s = stack[f][l];
                        quant_multiply_many(3, s, y, (unsigned[]){W, KV, KV}, x, W, n, false, INPUT_QKV);
                        quant_multiply_many(1, s + 3, y, (unsigned[]){W}, x, W, n, false, INPUT_O);
                        quant_multiply_many(2, s + 4, y, (unsigned[]){F, F}, x, W, n, true, INPUT_GATE_UP);
                        quant_multiply_many(1, s + 6, y, (unsigned[]){W}, y[0], F, n, false, INPUT_DOWN);
                    }
                }
                if (rep) best = fmin(best, now_ms() - t0);
            }
            printf("tablebench: SME prefill %3u tokens %-9s %7.1f ms (SME_INT16 %d, LUTI4 %s)\n", tokens, names[f], best,
                   SME_INT16, fused_luti ? "on" : "off");
            if (sme_profiling) {  // stages over all repeats of this format
                mach_timebase_info_data_t base;
                mach_timebase_info(&base);
                printf("tablebench:   activations %.1f ms, fused units %.1f ms\n", sme_ticks[SME_CONVERT] * (double)base.numer / base.denom / 1e6,
                       sme_ticks[SME_GEMM] * (double)base.numer / base.denom / 1e6);
                memset(sme_ticks, 0, sizeof(sme_ticks));
            }
        }
#endif
    return bad != 0;
}
