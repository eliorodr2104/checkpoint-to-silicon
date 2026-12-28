// Causal block draft. Only confirmed target features enter the persistent KV ring.
#include "draft_policy.h"
static struct df_policy policy;

static struct {
    bool audit;
    unsigned picks[DRAFT_MAX][5], hits[DRAFT_MAX][5], samples[DRAFT_MAX];
    unsigned scale, top[DRAFT_MAX][16], judged, raw, selected, covered;
} selector;

static void df_audit(unsigned depth, unsigned accepted, const unsigned *draft, unsigned next)
{
    if (!selector.audit || policy.source != DF_NEURAL) return;
    // Positions beyond the first disagreement have a different conditioning prefix.
    for (unsigned i = 0; i < depth && i < policy.prefix && i <= accepted; ++i) {
        unsigned target = i < accepted ? draft[i] : next;
        ++selector.judged;
        ++selector.samples[i];
        for (unsigned j = 0; j < 5; ++j) selector.hits[i][j] += selector.picks[i][j] == target;
        selector.selected += i < accepted;
        selector.raw += selector.top[i][0] == target;
        for (unsigned j = 0; j < 16; ++j) selector.covered += selector.top[i][j] == target;
    }
}
enum { DF_KV = DF_K * DF_D, DF_RING = DF_WINDOW + DF_B };
static struct {
    bool active, half, fused, clusters, wrapped;
    unsigned rows;
    unsigned start, reads, committed, captured, proposed;
    unsigned prompt, pipeline, due, early_rows, io_rows, io_calls, io_pending;
    double ms, early_ms, io_ms, inject_ms, ffn_ms, readout_ms;
    struct scratch features, scales, cache, workspace, logits;
} df;

static void df_block(unsigned position)
{
    df.start = position;
    df.reads = df.due = 0;
}

static void df_stage(unsigned end);

static bool df_captures(void) { return df.active; }
static void df_capture(row_t *x, unsigned T)
{
    if (!df.active || (df.reads++ & 1))
        return;
    for (unsigned tap = 0; tap < DF_N; ++tap) {
        if (df_taps[tap] != df.reads / 2)
            continue;
        const unsigned end = df.start + T, n = end < DF_RING ? end : DF_RING;
        // The target tap ends on a group boundary. Pack it once, exactly as df_fc would.
        const size_t stride = DF_N * MODEL_WIDTH;
        int8_t *features = scratch_workspace(&df.features, n * stride, DF_RING * stride);
        float *scales = scratch_workspace(&df.scales, n * stride / 8, DF_RING * stride / 8);
        for (unsigned t = 0; t < T; ++t) {
            const size_t off = (df.start + t) % DF_RING * stride + tap * MODEL_WIDTH;
            g32_pack(x[t], MODEL_WIDTH / 32, features + off, scales + off / 32);
        }
        if (tap + 1 == DF_N) {
            df.captured = end;
            // A rejected verification can later lower captured without undoing a ring write.
            if (end > DF_WINDOW) df.wrapped = true;
            if (df.pipeline) df_stage(end);
        }
        break;
    }
}

struct df_workspace {
    int8_t packed[DF_B * MODEL_WIDTH];
    float scales[DF_B * MODEL_WIDTH / 32];
    row_t x[DF_B], norm[DF_B], conv[DF_B], q[DF_B], attention[DF_B], out[DF_B];
    float dyn[DF_B][MODEL_WIDTH / 4], k[DF_B][DF_KV], v[DF_B][DF_KV];
    float gate[DF_B][DF_F], up[DF_B][DF_F], sel[DF_B][DF_R];
};

static void df_norm(float *x, unsigned n, size_t weight, unsigned T, float *out)
{
    for (unsigned i = 0; i < T; ++i)
        tech_rms(x + i * n, n, vector_f32(weight), df_eps, out + i * n);
}

static void df_rope(float *x, unsigned heads, size_t norm, unsigned position, unsigned T)
{
    df_norm(x, DF_D, norm, T * heads, x);
    for (unsigned j = 0; j < DF_D / 2; ++j) {
        const double freq = pow(df_theta, -2.0 * j / DF_D);
        for (unsigned t = 0; t < T; ++t) {
            const double angle = (position + t) * freq;
            const float c = cos(angle), s = sin(angle);
            for (unsigned h = 0; h < heads; ++h) {
                float *a = x + (t * heads + h) * DF_D + j, b = a[DF_D / 2];
                a[DF_D / 2] = b * c + *a * s;
                *a = *a * c - b * s;
            }
        }
    }
}

#include "dflash_cache.h"

static struct df_workspace *df_reserve(unsigned at)
{
    const size_t stride = DF_L * 2 * DF_KV * (df.half ? sizeof(__fp16) : sizeof(float));
    scratch_workspace(&df.cache, (at < DF_WINDOW ? at : DF_WINDOW) * stride, DF_WINDOW * stride);
    return scratch_workspace(&df.workspace, sizeof(struct df_workspace), sizeof(struct df_workspace));
}

static void df_inject(struct df_workspace *w, unsigned at)
{
    unsigned first = at > DF_WINDOW ? at - DF_WINDOW : 0;
    if (df.committed > first)
        first = df.committed;
    while (first < at) {
        unsigned n = at - first < DF_B ? at - first : DF_B, slot = first % DF_RING;
        if (n > DF_RING - slot)
            n = DF_RING - slot;
        const size_t off = (size_t)slot * DF_N * MODEL_WIDTH;
        g32_packed_product(df_fc, df_fc_bits, MODEL_WIDTH, DF_N * MODEL_WIDTH, (int8_t *)df.features.base + off,
                           (float *)df.scales.base + off / 32, w->x[0], n);
        df_norm(w->x[0], MODEL_WIDTH, df_hidden, n, w->norm[0]);
        // All layers project the same confirmed state, so they share its activation scales and codes.
        g32_pack(w->norm[0], n * MODEL_WIDTH / 32, w->packed, w->scales);
        for (unsigned l = 0; l < DF_L; ++l) {
            const struct df_layer *p = df_layers + l;
            g32_packed_product(p->k, p->kb, DF_KV, MODEL_WIDTH, w->packed, w->scales, w->k[0], n);
            g32_packed_product(p->v, p->vb, DF_KV, MODEL_WIDTH, w->packed, w->scales, w->v[0], n);
            df_rope(w->k[0], DF_K, p->kn, first, n);
            for (unsigned t = 0; t < n; ++t) {
                df_store(df_plane(first + t, l, 0), w->k[t]);
                df_store(df_plane(first + t, l, 1), w->v[t]);
            }
        }
        first += n;
    }
    df.committed = at;
}

// Reserve before the next MoE visit leases slots. During verification only the anchor is certain.
static void df_stage(unsigned end)
{
    const bool prompt = df.start < df.prompt;
    if (!prompt && df.pipeline == 1) return;
    const unsigned due = prompt ? end : df.start + 1;
    const unsigned keep = prompt ? df.prompt : due;
    if (keep > DF_WINDOW && df.committed < keep - DF_WINDOW) df.committed = keep - DF_WINDOW;
    if (due <= df.committed) return;
    struct df_workspace *w = df_reserve(due);
    df.due = due;
    if (df.pipeline == 1) {
        const double start = milliseconds();
        df.early_rows += due - df.committed;
        df_inject(w, due);
        df.early_ms += milliseconds() - start;
    }
}

// Main thread only, between pool phases. Never grow scratch while an expert owns a slot.
static void df_ahead(_Atomic uint32_t *ready)
{
    if (!df.active || df.pipeline != 2 || df.committed >= df.due || !ready ||
        atomic_load_explicit(ready, memory_order_acquire)) return;
    const unsigned n = df.due - df.committed < DF_B ? df.due - df.committed : DF_B;
    const double start = milliseconds();
    df_inject((struct df_workspace *)df.workspace.base, df.committed + n);
    const double cost = milliseconds() - start;
    df.io_rows += n;
    df.io_ms += cost;
    ++df.io_calls;
    df.io_pending += !atomic_load_explicit(ready, memory_order_acquire);
    if (df.start < df.prompt) {
        df.early_rows += n;
        df.early_ms += cost;
    }
}

static void df_conv(struct df_workspace *w, size_t kernel, unsigned T, bool residual)
{
    const unsigned W = MODEL_WIDTH, G = W / 16;
    const float *base = vector_f32(kernel) + residual * 2 * W;
    row_t *src = residual ? w->out : w->norm;
    for (unsigned t = 0; t < T; ++t) {
        const float *dyn = w->dyn[t] + residual * 2 * G;
        for (unsigned j = 0; j < W; ++j) {
            float v = (dyn[j / 16] + base[j]) * src[t][j];
            if (t)
                v += (dyn[G + j / 16] + base[W + j]) * src[t - 1][j];
            if (residual)
                w->x[t][j] += v;
            else
                w->conv[t][j] = v;
        }
    }
}

struct df_attn {
    struct df_workspace *w;
    unsigned layer, at;
};
static void df_heads(void *context, unsigned first, unsigned end)
{
    const struct df_attn *a = context;
    struct df_workspace *w = a->w;
    for (unsigned i = first; i < end; ++i) {
        const unsigned t = i / DF_H, h = i % DF_H, k = h / (DF_H / DF_K) * DF_D, pos = a->at + t;
        const unsigned start = pos + 1 > DF_WINDOW ? pos + 1 - DF_WINDOW : 0;
        float tmp[DF_D], scores[DF_WINDOW], max = -INFINITY, sum = 0;
        const float *q = w->q[t] + h * DF_D;
        for (unsigned j = start; j <= pos; ++j) {
            const float *key = j < a->at ? df_head(j, a->layer, 0, k, tmp) : w->k[j - a->at] + k;
            scores[j - start] = tech_dot(q, key, DF_D) / sqrtf(DF_D);
            max = fmaxf(max, scores[j - start]);
        }
        float *y = w->attention[t] + h * DF_D;
        memset(y, 0, DF_D * sizeof(float));
        for (unsigned j = start; j <= pos; ++j) {
            const float *v = j < a->at ? df_head(j, a->layer, 1, k, tmp) : w->v[j - a->at] + k;
            const float prob = expf(scores[j - start] - max);
            sum += prob;
            for (unsigned c = 0; c < DF_D; c += 4)
                vst1q_f32(y + c, vfmaq_n_f32(vld1q_f32(y + c), vld1q_f32(v + c), prob));
        }
        for (unsigned c = 0; c < DF_D; ++c)
            y[c] /= sum;
    }
}

static void df_code(size_t offset, unsigned bits, unsigned id, float *out)
{
    const _Float16 *scale = (const _Float16 *)(weight_start + offset);
    const int8_t *codes = (const int8_t *)(scale + (size_t)MODEL_VOCAB * (DF_R / 32));
    for (unsigned i = 0; i < DF_R; i += 32) {
        size_t group = (size_t)id * (DF_R / 32) + i / 32;
        int8x16_t a, b;
        int8_t row[32];
        g32_unpack(codes + group * 4 * bits, bits, &a, &b);
        vst1q_s8(row, a);
        vst1q_s8(row + 16, b);
        for (unsigned j = 0; j < 32; ++j) out[i + j] = (float)scale[group] * row[j];
    }
}

static unsigned df_select(unsigned prev, const float *gate, const struct best *top, float *probability, unsigned *alternative, unsigned *picks)
{
    float cond[DF_R], code[DF_R], best = -INFINITY;
    df_code(df_prev, df_prev_bits, prev, cond);
    for (unsigned i = 0; i < DF_R; ++i)
        cond[i] *= gate[i];
    // Score the same candidates at each scale, with no extra target passes.
    float unscaled[DF_R], high[5] = {0};
    if (picks) memcpy(unscaled, cond, sizeof(cond));
    if (selector.scale != 100)
        for (unsigned i = 0; i < DF_R; ++i) cond[i] *= selector.scale * .01f;
    float scores[16], second = -INFINITY;
    unsigned selected = token_of(top[0].row), other = selected;
    for (unsigned i = 0; i < 16; ++i) {
        const unsigned id = token_of(top[i].row);
        df_code(df_next, df_next_bits, id, code);
        const float score = top[i].value + tech_dot(cond, code, DF_R);
        if (picks) {
            for (unsigned j = 0; j < 5; ++j) {
                float scaled[DF_R];
                for (unsigned k = 0; k < DF_R; ++k) scaled[k] = unscaled[k] * (j * .5f);
                const float value = top[i].value + tech_dot(scaled, code, DF_R);
                if (!i || value > high[j]) high[j] = value, picks[j] = id;
            }
        }
        scores[i] = score;
        if (score > best) {
            second = best, other = selected;
            best = score, selected = id;
        } else if (score > second) second = score, other = id;
    }
    if (probability) {
        float total = 0;
        for (unsigned i = 0; i < 16; ++i) total += expf(scores[i]-best);
        *probability = total > 0 ? 1/total : 0;
    }
    if (alternative) *alternative = other;
    return selected;
}

#if MODEL_HEAD_LAYOUT
#include "draft_vocab.h"
#endif

static unsigned df_propose(unsigned *ids, unsigned at, unsigned most, unsigned *draft, bool probe)
{
    const double start = milliseconds();
    if (df_take_branch(&policy, at, ids[at], draft)) return 1;
    unsigned neural = most;
    if (policy.suffix && most > 1) {
        unsigned match = 0, next;
        // A known suffix may supply the rest after just one neural token.
        if (lookup_draft(ids, at+1, &next, 1, &match) && match >= 3) neural = 1;
    }
    const unsigned W = MODEL_WIDTH, T = neural < DF_B ? neural + 1 : DF_B;
    check(df.captured >= at && df.committed <= at, "dflash: missing target features");
    struct df_workspace *w = df_reserve(at);
    df_inject(w, at);
    df.inject_ms += milliseconds() - start;
    for (unsigned t = 0; t < T; ++t)
        embed(t ? DF_MASK : ids[at], w->x[t]);
    for (unsigned l = 0; l < DF_L; ++l) {
        const struct df_layer *p = df_layers + l;
        df_norm(w->x[0], W, p->in, T, w->norm[0]);
        g32_product(p->ap, p->apb, W / 4, W, w->norm[0], w->dyn[0], T);
        df_conv(w, p->ac, T, false);
        g32_product(p->q, p->qb, W, W, w->conv[0], w->q[0], T);
        g32_product(p->k, p->kb, DF_KV, W, w->conv[0], w->k[0], T);
        g32_product(p->v, p->vb, DF_KV, W, w->conv[0], w->v[0], T);
        df_rope(w->q[0], DF_H, p->qn, at, T);
        df_rope(w->k[0], DF_K, p->kn, at, T);
        struct df_attn a = {w, l, at};
        span_run(df_heads, &a, T * DF_H, 2);
        g32_product(p->o, p->ob, W, W, w->attention[0], w->out[0], T);
        df_conv(w, p->ac, T, true);
        df_norm(w->x[0], W, p->post, T, w->norm[0]);
        g32_product(p->mp, p->mpb, W / 4, W, w->norm[0], w->dyn[0], T);
        df_conv(w, p->mc, T, false);
        const double ffn_start = milliseconds();
        if (g32_specialize) {
            g32_pack(w->conv[0], T * W / 32, w->packed, w->scales);
            g32_packed_product(p->gate, p->gb, DF_F, W, w->packed, w->scales, w->gate[0], T);
            g32_packed_product(p->up, p->ub, DF_F, W, w->packed, w->scales, w->up[0], T);
        } else {
            g32_product(p->gate, p->gb, DF_F, W, w->conv[0], w->gate[0], T);
            g32_product(p->up, p->ub, DF_F, W, w->conv[0], w->up[0], T);
        }
        for (unsigned t = 0; t < T; ++t)
            for (unsigned j = 0; j < DF_F; j += 4)
                vst1q_f32(w->gate[t] + j, vmulq_f32(tech_silu(vld1q_f32(w->gate[t] + j)), vld1q_f32(w->up[t] + j)));
        g32_product(p->down, p->db, W, DF_F, w->gate[0], w->out[0], T);
        df.ffn_ms += milliseconds() - ffn_start;
        df_conv(w, p->mc, T, true);
    }
    const double readout_start = milliseconds();
    df_norm(w->x[1], W, df_norm_weight, T - 1, w->norm[0]);
    g32_product(df_selector, df_selector_bits, DF_R, W, w->norm[0], w->sel[0], T - 1);
    const size_t row = MODEL_READOUT * sizeof(float);
    if (df.fused) {
        compact_head.k = 16;
        compact_head.tiles = NULL;
        compact_head.rows = MODEL_READOUT;
#if MODEL_HEAD_LAYOUT
        if (df.rows) draft_tiles(ids, at+1, w->norm, T-1);
#endif
        float *unused = NULL;
        unsigned rows = MODEL_READOUT;
        quant_multiply_many(1, &head, &unused, &rows, w->norm[0], W, T - 1, false, INPUT_READOUT);
        compact_head.k = 0;
    } else {
        float *logits = scratch_workspace(&df.logits, (T - 1) * row, (DF_B - 1) * row);
        const bool greedy = compact_head.greedy;
        compact_head.greedy = false;
        readout_capped(w->norm, T - 1, logits, 0);
        compact_head.greedy = greedy;
        argmax.logits = NULL;
        for (unsigned i = 0; i < T - 1; ++i) {
            struct draft_rank *r = compact_head.result+i;
            r->count = 0;
            for (unsigned j = 0; j < MODEL_READOUT; ++j)
                rank_offer(r, 16, (struct best){logits[i * MODEL_READOUT + j], j});
        }
    }
    if (selector.audit)
        for (unsigned i = 0; i < T-1; ++i)
            for (unsigned j = 0; j < 16; ++j)
                selector.top[i][j] = token_of(compact_head.result[i].top[j].row);
    policy.source = DF_NEURAL;
    policy.forked = false;
    for (unsigned i = 0; i < T - 1; ++i)
        draft[i] = df_select(i ? draft[i - 1] : ids[at], w->sel[i], compact_head.result[i].top,
                             policy.confidence || policy.tree ? &policy.probability[i] : NULL,
                             i || !policy.tree ? NULL : &policy.alternative, selector.audit ? selector.picks[i] : NULL);
    double cost[DRAFT_MAX+1];
    verify_costs(at, cost);
    const double elapsed = milliseconds() - start;
    policy.proposal = policy.proposal ? .75*policy.proposal + .25*elapsed : elapsed;
    unsigned n = df_depth(&policy, cost, T-1, probe);
    policy.prefix = n;
    if (policy.suffix && n) {
        // Extend an accepted-looking prefix only with a four-token match from earlier context.
        for (unsigned prefix = 1; prefix <= n && prefix < most; ++prefix) {
            unsigned tail[DRAFT_MAX], match = 0;
            memcpy(ids+at+1, draft, prefix*sizeof(*draft));
            unsigned extra = lookup_draft(ids, at+1+prefix, tail, most-prefix, &match);
            if (match == 4 && extra && prefix+extra >= n) {
                memcpy(draft+prefix, tail, extra*sizeof(*tail));
                ++policy.extensions;
                policy.extended += extra;
                policy.prefix = prefix;
                n = prefix+extra;
                break;
            }
        }
    }
    // A depth-two fork is useful only if the alternate could be followed by another position.
    if (policy.tree && n && T >= 3 && policy.probability[0] < .9f) {
        policy.child = df_select(policy.alternative, w->sel[1], compact_head.result[1].top, NULL, NULL, NULL);
        policy.forked = true;
        ++policy.branches;
    }
    df.readout_ms += milliseconds() - readout_start;
    df.proposed += T - 1;
    df.ms += milliseconds() - start;
    return n;
}
