// A worker writes scores to local tiles. Only the k winners per partition cross the pool barrier.
#include "draft_rank.h"

enum { HEAD_PARTS = 4 * POOL_MAX, HEAD_TILE = 64 };
static struct {
    bool greedy;
    unsigned k, parts, rows;
    const unsigned *tiles;
    struct draft_rank partial[HEAD_PARTS][TILE_TOKENS], result[TILE_TOKENS];
    struct best winner[TILE_TOKENS];
    unsigned calls;
    double ms;
} compact_head;

static void rank_partition(const struct phase *p, unsigned part)
{
    struct draft_rank *local = compact_head.partial[part];
    const unsigned T = p->in->tokens, k = compact_head.k;
    const unsigned tiles = compact_head.rows / 4;
    unsigned at = (uint64_t)part * tiles / compact_head.parts;
    const unsigned end = (uint64_t)(part + 1) * tiles / compact_head.parts;
    const size_t stride = quant_row_bytes(head.bits, MODEL_WIDTH);
    for (unsigned t = 0; t < T; ++t) local[t].count = 0;
    while (at < end) {
        const unsigned base = compact_head.tiles ? compact_head.tiles[at] : at;
        unsigned n = 1;
        while (at + n < end && n < HEAD_TILE / 4 &&
               (!compact_head.tiles || compact_head.tiles[at+n] == base+n)) ++n;
        struct weight w = head;
#if MODEL_HEAD_Q3_AFTER
        if (4*base >= MODEL_HEAD_Q3_AFTER) {
            w.bits = 3;
            w.offset += MODEL_HEAD_Q3_AFTER * stride + (4*base-MODEL_HEAD_Q3_AFTER)*quant_row_bytes(3, MODEL_WIDTH);
        } else {
            if (4*(base+n) > MODEL_HEAD_Q3_AFTER) n = MODEL_HEAD_Q3_AFTER/4 - base;
            w.offset += 4 * base * stride;
        }
#else
        w.offset += 4 * base * stride;
#endif
        float y[TILE_TOKENS * HEAD_TILE];
        quant_rows_at(w, 4*n, p->in, 0, T, y, 0, 4*n);
        for (unsigned t = 0; t < T; ++t) {
            const float *row = y + t * 4*n;
            if (k == 1) {
                float32x4_t peak = vld1q_f32(row);
                for (unsigned j = 4; j < 4*n; j += 4) peak = vmaxq_f32(peak, vld1q_f32(row+j));
                float value = vmaxvq_f32(peak);
                if (local[t].count && value < local[t].top[0].value) continue;
                unsigned j = 0;
                while (j+1 < 4*n && row[j] != value) ++j;
#if MODEL_HEAD_LAYOUT
                for (unsigned i = j+1; i < 4*n; ++i)
                    if (row[i] == value && token_of(4*base+i) < token_of(4*base+j)) j = i;
#endif
                rank_offer(local+t, 1, (struct best){value, 4*base+j});
            } else {
                for (unsigned j = 0; j < 4*n; ++j)
                    rank_offer(local+t, k, (struct best){row[j], 4*base+j});
            }
        }
        at += n;
    }
}

static void compact_project(struct phase *p, float *logits)
{
    const double start = milliseconds();
    unsigned parts = 4 * (workers+1);
    if (parts > compact_head.rows / 4) parts = compact_head.rows / 4;
    compact_head.parts = parts;
    const unsigned T = p->in->tokens, k = compact_head.k;
    p->task_bytes = (size_t)compact_head.rows * quant_row_bytes(head.bits, MODEL_WIDTH);
    p->flops = 2.0 * compact_head.rows * MODEL_WIDTH * T;
    p->task = rank_partition;
    p->first[0] = parts;
    p->count = 0;
    run_pool(p);
    for (unsigned t = 0; t < T; ++t) {
        struct draft_rank *r = compact_head.result+t;
        r->count = 0;
        for (unsigned i = 0; i < parts; ++i) {
            const struct draft_rank *s = &compact_head.partial[i][t];
            for (unsigned j = 0; j < s->count; ++j) rank_offer(r, k, s->top[j]);
        }
        compact_head.winner[t] = r->top[0];
    }
    if (k == 1) {
        argmax = (struct argmax){logits, T, 1, compact_head.winner};
        ++compact_head.calls;
        compact_head.ms += milliseconds() - start;
    } else argmax.logits = NULL;
}
