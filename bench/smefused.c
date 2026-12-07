/* SME prefill conversion on a real payload: the panel path's whole-panel conversion (dequant_panel) against the fused
 * path's per-span conversion (dequant_groups) and int8 tables (table_groups), bit for bit and timed on one thread,
 * for every matrix of every layer, int8 and int16 operands. The runtime is included whole (its statics are reachable).
 * Build (DIR from `modelc lower`):
 *   xcrun clang -O3 -mcpu=apple-m4 -ffp-contract=off -fblocks -I DIR -Dmain=runtime_main bench/smefused.c \
 *     -Wl,-sectcreate,__MODEL,__weights,DIR/weights.bin -o smefused && ./smefused */
#include "../runtime/native.c"
#undef main

static double now_ms(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1e6; }

int main(void)
{
    static uint32_t whole[32 * MAX_COLS / 2], span[32 * SME_WIDE / 2];
    float scales[32], middles[32];
    double ms[3][2] = {{0}};  // panel, span, table x int8, int16
    unsigned long long weights[2] = {0}, table_weights = 0, panels = 0, bad = 0;
    double small = 0;  // per-span float time of the int8 weights the tables cover
    for (unsigned layer = 0; layer < MODEL_LAYERS; ++layer)
        for (unsigned which = 0; which < 4; ++which) {
            const struct ahead a = layer_phase(layer, which);
            for (unsigned k = 0; k < a.count; ++k) {
                const unsigned bits = a.weight[k].bits, cols = a.cols, rows = a.rows[k];
                const size_t stride = quant_row_bytes(bits, cols);
                for (unsigned narrow = 0; narrow < 2; ++narrow) {
                    struct sme_input in;
                    sme_shape(&in, cols, 1, narrow);
                    const unsigned groups = in.span / QUANT_GROUP, per = narrow ? 4 : 2;
                    for (unsigned panel = 0; panel < rows / 32; ++panel, ++panels) {
                        const unsigned char *base = weight_base(a.weight[k]) + (size_t)32 * panel * stride;
                        double t0 = now_ms();
#define ALL(b) dequant_panel(base, stride, b, narrow, cols, in.levels, whole, scales, middles)
                        switch (bits) { case 2: ALL(2); break; case 3: ALL(3); break; case 4: ALL(4); break;
                                        case 5: ALL(5); break; case 6: ALL(6); break; default: ALL(8); }
                        double t1 = now_ms();
                        ms[0][!narrow] += t1 - t0;
                        weights[!narrow] += 32ull * cols;
                        for (unsigned method = 1; method < 3; ++method) {
                            if (method == 2 && (!narrow || bits > 5)) continue;
                            struct panel_rows r;
                            double t = 0;
                            for (unsigned s = 0; s < in.spans; ++s) {
                                double u = now_ms();
#define ROWS(b) dequant_rows(base, stride, b, cols, in.levels, &r, scales, middles)
#define SPAN(b) (method == 1 ? dequant_groups(base, stride, b, narrow, s * groups, (s + 1) * groups, &r, span) \
                             : table_groups(base, stride, b, s * groups, (s + 1) * groups, &r, span))
                                if (s == 0) switch (bits) { case 2: ROWS(2); break; case 3: ROWS(3); break; case 4: ROWS(4); break;
                                                            case 5: ROWS(5); break; case 6: ROWS(6); break; default: ROWS(8); }
                                switch (bits) { case 2: SPAN(2); break; case 3: SPAN(3); break; case 4: SPAN(4); break;
                                                case 5: SPAN(5); break; case 6: SPAN(6); break; default: SPAN(8); }
                                t += now_ms() - u;
                                const size_t words = (size_t)32 * in.span / per;  // the span's words, contiguous in both
                                bad += memcmp(span, whole + s * words, words * 4) != 0;
                            }
                            ms[method][!narrow] += t;
                            if (method == 2) table_weights += 32ull * cols;
                            if (method == 1 && narrow && bits <= 5) small += t;
                        }
                    }
                }
            }
        }
    printf("%llu panels, %llu differ\n", panels, bad);
    for (unsigned w = 0; w < 2; ++w)
        printf("%s: panel %.1f ms, per span %.1f ms (%.2f ns/weight)%s", w ? "int16" : "int8 ", ms[0][w], ms[1][w],
               1e6 * ms[1][w] / weights[w], w ? "\n" : "");
    printf(", tables %.1f ms against %.1f for the %.0f%% of weights at <= 5 bits\n", ms[2][0], small, 100.0 * table_weights / weights[0]);
    return bad != 0;
}
