// CPU text decoder. The generated schedule contains shapes and shard offsets, no checkpoint names for operations.
#include "tech/mapped_matrix.h"
#include "../src/common/sweep.h"
#include "../src/common/score.h"
#include "tech/deltanet.c"
#include <stdio.h>
#include <errno.h>
#include <mach/mach.h>
#include <mach-o/dyld.h>
#include <limits.h>
#include <sys/resource.h>
#include "tech/kv_spill.h"
#include "tech/serve_common.h"
#include "../src/frontend/tokenizer.h"

struct endpoints { struct matrix embedding, head; struct ref read, norm; };
struct ffn { struct matrix up, down; };
struct operation {
    char kind;
    struct ref read, write, retention, norm;
    struct matrix q, k, v, o, gate, beta, decay;
    struct ref a, dt, onorm, conv[3];
    struct matrix iq, ik, iw;
    struct ref iqnorm, iqbias, iknorm, ikbias;
    struct ffn shared;
    struct ref shortcut, pre, bias, lnorm;
    struct matrix reduce, expand;
    const struct ffn *experts;
};

#include "mapped_schedule.h"

// Verify on the dispatching thread before any worker receives a pointer.
static bool verified[sizeof(hot_hashes)/sizeof(*hot_hashes)];
static size_t verified_bytes;

static void verify_range(size_t offset, size_t bytes)
{
    check(offset <= hot_bytes && bytes <= hot_bytes-offset, "invalid packed range");
    for (size_t i = offset/HOT_BLOCK; i*HOT_BLOCK < offset+bytes; ++i) {
        if (verified[i]) continue;
        size_t start = i*HOT_BLOCK, left = hot_bytes-start;
        size_t n = left < HOT_BLOCK ? left : HOT_BLOCK;
        char digest[65];
        sha256_bytes(base[HOT_FILE]+start, n, digest);
        check(!strcmp(digest, hot_hashes[i]), "packed digest mismatch in block %zu", i);
        verified[i] = true;
        verified_bytes += n;
    }
}

static const uint8_t *address(struct ref r)
{
    if (r.file == HOT_FILE && verified_bytes < hot_bytes) verify_range(r.offset, r.bytes);
    return base[r.file]+r.offset;
}

struct state { float *memory, *ring; unsigned layer; };
static struct kv_spill store;
static unsigned prefetch, hints;
enum { FILES = sizeof(shards) / sizeof(*shards) };
enum { GROUP = 32, STRIDE = 2*DIM + IDIM };

struct ranked { float score; unsigned index; };

static int descending(const void *a, const void *b)
{
    const struct ranked *x = a, *y = b;
    if (x->score != y->score) return x->score > y->score ? -1 : 1;
    return (x->index > y->index) - (x->index < y->index);
}

static float sigmoid(float x) { return 1 / (1 + expf(-x)); }

static void rms(float *x, unsigned n, struct ref weight, unsigned start)
{
    float scale = 1 / sqrtf(tech_dot(x, x, n) / n + eps);
    for (unsigned i = 0; i < n; ++i) x[i] *= scale * bf(address(weight), start+i);
}

static void read_streams(const float *streams, struct ref read, struct ref norm, float *x)
{
    memset(x, 0, WIDTH*sizeof(float));
    for (unsigned j = 0; j < STREAMS; ++j) {
        float a = sigmoid(bf(address(read), j));
        for (unsigned i = 0; i < WIDTH; ++i) x[i] += a * streams[j*WIDTH+i];
    }
    rms(x, WIDTH, norm, 0);
}

static void write_streams(float *streams, const struct operation *op, const float *update)
{
    for (unsigned j = 0; j < STREAMS; ++j) {
        float retain = 1 - max_forget * sigmoid(-bf(address(op->retention), j));
        float a = 2 * sigmoid(bf(address(op->write), j));
        for (unsigned i = 0; i < WIDTH; ++i) streams[j*WIDTH+i] = retain * streams[j*WIDTH+i] + a * update[i];
    }
}

static void conv(float *x, unsigned n, struct ref weight, float *ring, unsigned pos)
{
    memcpy(ring + (pos % TAPS)*n, x, n*sizeof(float));
    for (unsigned c = 0; c < n; ++c) {
        float s = 0;
        for (unsigned j = 0; j < TAPS; ++j)
            s += bf(address(weight), c*TAPS+j) * ring[((pos+1+j)%TAPS)*n+c];
        x[c] = s * sigmoid(s);
    }
}

static void l2(float *x, float factor)
{
    float scale = factor / sqrtf(tech_dot(x, x, DK) + 1e-6f);
    for (unsigned j = 0; j < DK; ++j) x[j] *= scale;
}

static void delta_step(const struct operation *op, struct state *state, unsigned pos, float *q, float *k,
                       float *v, const float *z, const float *b, const float *a, float *out)
{
    conv(q, GH*DK, op->conv[0], state->ring, pos);
    conv(k, GH*STEPS*DK, op->conv[1], state->ring + TAPS*GH*DK, pos);
    conv(v, GH*STEPS*DV, op->conv[2], state->ring + TAPS*GH*DK*(1+STEPS), pos);
    for (unsigned h = 0; h < GH; ++h) {
        float dt = a[h] + bf(address(op->dt), h);
        float decay = expf(-expf(bf(address(op->a), h)) * (dt > 20 ? dt : log1pf(expf(dt))));
        l2(q + h*DK, 1 / sqrtf(DK));
        float *o = out + h*DV;
        for (unsigned s = 0; s < STEPS; ++s) {
            unsigned j = h*STEPS+s;
            l2(k + j*DK, 1);
            // One decay per token. Only the last update's read survives.
            step_head(q+h*DK, k+j*DK, v+j*DV, s ? 1 : decay, sigmoid(b[j]),
                      state->memory + h*DK*DV, false, DK, DV, o);
        }
        for (unsigned j = 0; j < DV; ++j) o[j] *= z[h*DV+j] * sigmoid(z[h*DV+j]);
        rms(o, DV, op->onorm, h*DV);
    }
}

static void delta_product(const struct operation *op, struct state *state, const float *x, float *y, unsigned pos, unsigned n)
{
    const size_t heads = (size_t)n*GH;
    static float local[MAX_BATCH*GH*(DK+STEPS*(DK+DV)+2*DV+STEPS+1)];
    float *q = n <= MAX_BATCH ? local : checked_malloc(heads*(DK+STEPS*(DK+DV)+2*DV+STEPS+1)*sizeof(float));
    float *k = q+heads*DK, *v = k+heads*STEPS*DK, *z = v+heads*STEPS*DV;
    float *out = z+heads*DV, *b = out+heads*DV, *a = b+heads*STEPS;
    mv_batch(op->q, x, q, n);
    mv_batch(op->k, x, k, n);
    mv_batch(op->v, x, v, n);
    mv_batch(op->gate, x, z, n);
    mv_batch(op->beta, x, b, n);
    mv_batch(op->decay, x, a, n);
    for (unsigned t = 0; t < n; ++t)
        delta_step(op, state, pos+t, q+t*GH*DK, k+t*GH*STEPS*DK, v+t*GH*STEPS*DV,
                   z+t*GH*DV, b+t*GH*STEPS, a+t*GH, out+t*GH*DV);
    mv_batch(op->o, out, y, n);
    if (q != local) free(q);
}

static void layer_norm(const float *x, float *y, unsigned n, struct ref weight, struct ref bias)
{
    float mean = 0;
    for (unsigned i = 0; i < n; ++i) mean += x[i];
    mean /= n;
    for (unsigned i = 0; i < n; ++i) y[i] = x[i] - mean;
    float inv = 1 / sqrtf(tech_dot(y, y, n) / n + ieps);
    for (unsigned i = 0; i < n; ++i) y[i] = y[i] * inv * bf(address(weight), i) + bf(address(bias), i);
}

// Only one lease is live at a time, even with a single hot page.
static const float *row(unsigned layer, unsigned t, struct kv_spill_lease *lease, unsigned *page)
{
    if (!lease->data || *page != t/GROUP) {
        kv_spill_release(&store, lease);
        *page = t/GROUP;
        check(kv_spill_acquire(&store, layer, *page, lease), "KV read failed: %s", strerror(errno));
    }
    return (const float *)lease->data + (t%GROUP)*STRIDE;
}

static void sparse_step(const struct operation *op, struct state *state, const float *x, unsigned pos,
                        const float *q, float *out)
{
    static float iq[IH*IDIM], iw[IH], norm[WIDTH], scores[WINDOW];
    struct kv_spill_lease lease = {0};
    unsigned page = pos/GROUP;
    check(kv_spill_write_acquire(&store, state->layer, page, &lease), "KV write failed: %s", strerror(errno));
    float *kv = (float *)lease.data + (pos%GROUP)*STRIDE;
    mv(op->k, x, kv);
    mv(op->v, x, kv+DIM);
    float *ik = kv+2*DIM;
    mv(op->ik, x, ik);
    layer_norm(ik, ik, IDIM, op->iknorm, op->ikbias);
    kv_spill_release(&store, &lease);
    struct ranked *rank = NULL;
    unsigned count = pos + 1;
    if (count > WINDOW) {
        layer_norm(x, norm, WIDTH, op->iqnorm, op->iqbias);
        mv(op->iq, norm, iq);
        mv(op->iw, x, iw);
        rank = checked_malloc(count*sizeof(*rank));
        for (unsigned t = 0; t < count; ++t) {
            const float *key = row(state->layer, t, &lease, &page) + 2*DIM;
            float score = 0;
            for (unsigned h = 0; h < IH; ++h)
                score += iw[h] * fmaxf(0, tech_dot(key, iq+h*IDIM, IDIM));
            rank[t] = (struct ranked){score,t};
        }
        qsort(rank, count, sizeof(*rank), descending);
        count = WINDOW;
    }
    static float selected[WINDOW][2*DIM];
    for (unsigned j = 0; j < count; ++j) {
        unsigned t = rank ? rank[j].index : j;
        memcpy(selected[j], row(state->layer, t, &lease, &page), sizeof(selected[j]));
    }
    kv_spill_release(&store, &lease);
    for (unsigned h = 0; h < HEADS; ++h) {
        float peak = -INFINITY, total = 0;
        for (unsigned j = 0; j < count; ++j) {
            scores[j] = tech_dot(q+h*DIM, selected[j], DIM) / sqrtf(DIM);
            peak = fmaxf(peak, scores[j]);
        }
        for (unsigned j = 0; j < count; ++j) total += (scores[j] = expf(scores[j]-peak));
        float *o = out+h*DIM;
        memset(o, 0, DIM*sizeof(float));
        for (unsigned j = 0; j < count; ++j) {
            const float *value = selected[j] + DIM;
            float a = scores[j] / total;
            for (unsigned i = 0; i < DIM; ++i) o[i] += a * value[i];
        }
    }
    free(rank);
}

static void sparse_mqa(const struct operation *op, struct state *state, const float *x, float *y, unsigned pos, unsigned n)
{
    static float local[2*MAX_BATCH*HEADS*DIM];
    float *q = n <= MAX_BATCH ? local : checked_malloc(2*(size_t)n*HEADS*DIM*sizeof(float));
    float *out = q+(size_t)n*HEADS*DIM;
    mv_batch(op->q, x, q, n);
    for (unsigned t = 0; t < n; ++t)
        sparse_step(op, state, x+t*WIDTH, pos+t, q+t*HEADS*DIM, out+t*HEADS*DIM);
    mv_batch(op->o, out, y, n);
    if (q != local) free(q);
}

static void feedforward(struct ffn f, const float *x, float *y, unsigned n)
{
    static float local[MAX_BATCH*(DENSE > HIDDEN ? DENSE : HIDDEN)];
    float *hidden = n <= MAX_BATCH ? local : checked_malloc((size_t)n*f.up.rows*sizeof(float));
    mv_batch(f.up, x, hidden, n);
    for (unsigned i = 0; i < n*f.up.rows; ++i) {
        float z = clamp_scale * tanhf(fmaxf(hidden[i], 0) / clamp_scale);
        hidden[i] = z*z;
    }
    mv_batch(f.down, hidden, y, n);
    if (hidden != local) free(hidden);
}

static void hint_range(struct ref r)
{
    uintptr_t begin = (uintptr_t)(base[r.file]+r.offset), first = begin & ~((uintptr_t)vm_page_size-1);
    if (!madvise((void *)first, page_bytes(begin-first+r.bytes), MADV_WILLNEED)) ++hints;
}

static void hint_expert(struct matrix m)
{
    hint_range(m.data);
    if (!m.bits) hint_range(m.scale);
}

// Size slots for the widest expert pair and admit repeated routes only.
static const size_t expert_bytes = (size_t)LATENT*HIDDEN/32*34;
static uint8_t *arena;
static unsigned *frequency, *owners;
static size_t slots, hits, loads;

static size_t slot_for(unsigned key)
{
    return ((uint64_t)key * 2654435761u) % slots;
}

static struct ffn resident(const struct operation *op, unsigned e, unsigned uses)
{
    struct ffn f = op->experts[e];
    unsigned key = (unsigned)(op-ops)*EXPERTS+e;
    if (!slots) return f;
    size_t slot = slot_for(key);
    if (frequency[key] <= UINT32_MAX-uses) frequency[key] += uses;
    bool hit = owners[slot] == key;
    if (hit) ++hits;
    else {
        if (frequency[key] < 2 ||
            (owners[slot] != UINT32_MAX && frequency[key] <= frequency[owners[slot]])) return f;
        owners[slot] = key;
        ++loads;
    }
    size_t offset = slot*expert_bytes;
    struct ref *parts[] = {&f.up.data, &f.up.scale, &f.down.data, &f.down.scale};
    for (unsigned j = 0; j < 4; ++j) {
        size_t bytes = parts[j]->bytes;
        if (!bytes) continue;
        check(bytes <= (slot+1)*expert_bytes-offset, "expert exceeds cache slot");
        if (!hit) memcpy(arena+offset, address(*parts[j]), bytes);
        *parts[j] = (struct ref){FILES, offset, bytes};
        offset += bytes;
    }
    return f;
}

struct route { unsigned id[TOP]; float weight[TOP]; };
static unsigned *route_counts;

static void select_experts(const struct operation *op, float *scores, struct route *route, unsigned *counts)
{
    struct ranked rank[EXPERTS];
    for (unsigned j = 0; j < EXPERTS; ++j) {
        scores[j] = sigmoid(scores[j]);
        float bias = f32(address(op->bias), j);
        check(isfinite(bias), "nonfinite router bias");
        rank[j] = (struct ranked){scores[j] + bias, j};
    }
    qsort(rank, EXPERTS, sizeof(*rank), descending);
    float total = 0;
    for (unsigned j = 0; j < TOP; ++j) total += scores[rank[j].index];
    check(total > 0, "empty routing distribution");
    for (unsigned j = 0; j < TOP; ++j) {
        unsigned e = rank[j].index;
        route->id[j] = e;
        route->weight[j] = route_scale * scores[e] / total;
        unsigned key = (unsigned)(op-ops)*EXPERTS+e;
        if (counts) ++counts[key];
        if (j < prefetch && (!slots || owners[slot_for(key)] != key)) {
            hint_expert(op->experts[e].up);
            hint_expert(op->experts[e].down);
        }
    }
}

static unsigned batch, merged;


static void routed(const struct operation *op, const float *shortcut, const struct route *route, float *y, unsigned n)
{
    // Keep serving on the small workspace. During scoring, group all assignments in the window.
    static float local[MAX_BATCH*((3+TOP)*LATENT+WIDTH)];
    static int small_links[MAX_BATCH*TOP];
    const size_t elements = (size_t)n*LATENT;
    float *input = n <= MAX_BATCH ? local : checked_malloc(((3+TOP)*elements+(size_t)n*WIDTH)*sizeof(float));
    float *gathered = input+elements, *value = gathered+elements, *outputs = value+elements;
    float *sum = input, *result = outputs+TOP*elements;
    mv_batch(op->reduce, shortcut, input, n);
    int first[EXPERTS], *link = n <= MAX_BATCH ? small_links : checked_malloc((size_t)n*TOP*sizeof(int));
    for (unsigned e = 0; e < EXPERTS; ++e) first[e] = -1;
    for (unsigned t = 0; t < n; ++t) {
        for (unsigned j = 0; j < TOP; ++j) {
            unsigned e = route[t].id[j], at = t*TOP+j;
            link[at] = first[e];
            first[e] = at;
        }
    }
    // Sweep experts in storage order, preserving serving's first-use order for small calls.
    for (unsigned at = 0; at < (n <= MAX_BATCH ? n*TOP : EXPERTS); ++at) {
        unsigned e = n <= MAX_BATCH ? route[at/TOP].id[at%TOP] : at;
        if (first[e] < 0 || (n <= MAX_BATCH && link[at] >= 0)) continue;
        unsigned count = 0;
        for (int i = first[e]; i >= 0; i = link[i])
            memcpy(gathered + count++*LATENT, input + i/TOP*LATENT, LATENT*sizeof(float));
        merged += count-1;
        feedforward(resident(op, e, count), gathered, value, count);
        count = 0;
        for (int i = first[e]; i >= 0; i = link[i])
            memcpy(outputs + (size_t)i*LATENT, value + count++*LATENT, LATENT*sizeof(float));
    }
    memset(sum, 0, elements*sizeof(float));
    for (unsigned t = 0; t < n; ++t) {
        for (unsigned j = 0; j < TOP; ++j) {
            const float *v = outputs + (size_t)(t*TOP+j)*LATENT;
            for (unsigned i = 0; i < LATENT; ++i) sum[t*LATENT+i] += route[t].weight[j] * v[i];
        }
        rms(sum+t*LATENT, LATENT, op->lnorm, 0);
    }
    mv_batch(op->expand, sum, result, n);
    for (unsigned i = 0; i < n*WIDTH; ++i) y[i] += result[i];
    if (input != local) free(input);
    if (link != small_links) free(link);
}

static unsigned number(const char *text, unsigned limit)
{
    char *end;
    errno = 0;
    unsigned long n = strtoul(text, &end, 10);
    check(!errno && end != text && !*end && n < limit && *text != '-', "invalid number: %s", text);
    return (unsigned)n;
}

static struct state states[LAYERS];
static unsigned *history, cached, saved;
static size_t carry, saved_bytes;
static float *checkpoint;

static void transfer(bool restore)
{
    if (!checkpoint) checkpoint = checked_malloc(carry);
    uint8_t *data = (uint8_t *)checkpoint;
    for (unsigned i = 0; i < LAYERS; ++i) if (ops[i].kind == 'M') {
        if (restore) memcpy(states[i].memory, data, saved_bytes);
        else memcpy(data, states[i].memory, saved_bytes);
        data += saved_bytes;
    }
}

static unsigned resume(const unsigned *ids, unsigned length)
{
    unsigned common = common_prompt(ids, length-1, history, cached);
    if (cached && common == cached) return cached;
    if (saved && common >= saved) {
        transfer(true);
        check(kv_spill_keep(&store, (saved+GROUP-1)/GROUP), "KV rewind failed");
        return saved;
    }
    for (unsigned i = 0; i < LAYERS; ++i)
        if (states[i].memory) memset(states[i].memory, 0, saved_bytes);
    if (cached) check(kv_spill_reset(&store), "KV reset failed");
    saved = 0;
    return 0;
}

static unsigned read_number(unsigned limit)
{
    char word[32];
    check(scanf("%31s", word) == 1, "incomplete request");
    return number(word, limit);
}

typedef float residual[STREAMS*WIDTH];

static void embed(const unsigned *ids, unsigned n, residual *streams)
{
    for (unsigned t = 0; t < n; ++t) {
        struct ref row = ends.embedding.data;
        row.bytes = 2*WIDTH;
        row.offset += (size_t)ids[t]*row.bytes;
        const uint8_t *embedding = address(row);
        for (unsigned i = 0; i < WIDTH; ++i) streams[t][i] = bf(embedding, i);
        for (unsigned s = 1; s < STREAMS; ++s) memcpy(streams[t]+s*WIDTH, streams[t], WIDTH*sizeof(float));
    }
}

// pos is the absolute offset in serving. In scoring each independent sequence starts at zero.
static void run_layer(unsigned i, residual *streams, float *x, float *y, float *shortcut, struct route *route,
                      unsigned n, unsigned pos, unsigned row_tokens)
{
    const struct operation *op = ops+i;
    bool routing = i+1 < LAYERS && ops[i+1].kind == 'E';
    for (unsigned t = 0; t < n; ++t) {
        if (routing) read_streams(streams[t], ops[i+1].shortcut, ops[i+1].pre, shortcut+t*WIDTH);
        read_streams(streams[t], op->read, op->norm, x+t*WIDTH);
    }
    if (routing) {
        static float local[MAX_BATCH*EXPERTS];
        float *scores = n <= MAX_BATCH ? local : checked_malloc((size_t)n*EXPERTS*sizeof(float));
        mv_batch(op[1].gate, shortcut, scores, n);
        for (unsigned t = 0; t < n; ++t) {
            unsigned *counts = route_counts;
            if (counts && row_tokens) counts += (size_t)(t/row_tokens)*LAYERS*EXPERTS;
            select_experts(op+1, scores+t*EXPERTS, route+t, counts);
        }
        if (scores != local) free(scores);
    }
    if (op->kind == 'M' || op->kind == '*') {
        unsigned span = row_tokens ? row_tokens : n;
        for (unsigned t = 0; t < n; t += span) {
            if (row_tokens) {
                if (op->kind == 'M') memset(states[i].memory, 0, saved_bytes);
                else check(kv_spill_reset(&store), "KV reset failed");
            }
            if (op->kind == 'M') delta_product(op, states+i, x+t*WIDTH, y+t*WIDTH, pos, span);
            else sparse_mqa(op, states+i, x+t*WIDTH, y+t*WIDTH, pos, span);
        }
    } else {
        check(op->kind == '-' || op->kind == 'E', "unknown operation");
        feedforward(op->shared, x, y, n);
        if (op->kind == 'E') routed(op, shortcut, route, y, n);
    }
    for (unsigned t = 0; t < n; ++t) write_streams(streams[t], op, y+t*WIDTH);
}

static void block(const unsigned *ids, unsigned pos, unsigned n, float *logits, unsigned *winner, bool all)
{
    static float streams[MAX_BATCH][STREAMS*WIDTH], x[MAX_BATCH*WIDTH], y[MAX_BATCH*WIDTH], shortcut[MAX_BATCH*WIDTH];
    struct route route[MAX_BATCH];
    embed(ids, n, streams);
    for (unsigned i = 0; i < LAYERS; ++i)
        run_layer(i, streams, x, y, shortcut, route, n, pos, 0);
    if (all) {
        for (unsigned t = 0; t < n; ++t) read_streams(streams[t], ends.read, ends.norm, x+t*WIDTH);
        mv_batch(ends.head, x, logits, n);
    } else if (logits || winner) {
        read_streams(streams[n-1], ends.read, ends.norm, x);
        if (winner) *winner = greedy_bf(ends.head, x);
        else mv(ends.head, x, logits);
    }
}

static void emit_score(double nll, unsigned tokens, unsigned *counts, unsigned row_number, const double *kl, unsigned agree)
{
    check(isfinite(nll), "nonfinite row loss");
    if (kl) {
        check(isfinite(*kl), "nonfinite row KL");
        printf("ROW %.17g %u %.17g %u\n", nll, tokens, *kl, agree);
    } else printf("ROW %.17g %u\n", nll, tokens);
    if (counts) {
        fputs("ROUTES", stdout);
        for (unsigned l = 0; l < LAYERS; ++l) if (ops[l].kind == 'E')
            for (unsigned e = 0; e < EXPERTS; ++e) printf(" %u", counts[l*EXPERTS+e]);
        putchar('\n');
    }
    fflush(stdout);
    if (getenv("MODEL_SCORE_PROGRESS")) fprintf(stderr, "score: row %u\n", row_number);
}

// The compiler sends fixed-length independent rows. Keep just one sweep window resident
// and tile the readout separately so the vocabulary never multiplies the window size.
static void score_windows(unsigned rows, bool profile, bool native)
{
    const char *group_size = native ? getenv("MODELC_SCORE_GROUP_ROWS") : NULL;
    const unsigned group = group_size ? number(group_size, UINT_MAX) : 0;
    check(!group_size || (group && !(rows%group)), "score: incomplete group");
    const char *read_top = native ? getenv("MODEL_SCORE_TOP") : NULL;
    const char *write_top = native ? NULL : getenv("MODELC_WRITE_TOP");
    const char *step = getenv("MODEL_SCORE_STEP");
    const bool decode = read_top && step && !strcmp(step, "1");
    FILE *top = NULL;
    if (read_top || write_top) {
        top = read_top ? fopen(read_top, "rb") : fopen(write_top, "wbx");
        check(top, "score: cannot open top tokens");
        uint32_t k;
        if (read_top) check(fread(&k, sizeof(k), 1, top) == 1 && k == REFERENCE_TOP, "score: invalid top count");
    }
    double group_nll = 0;
    size_t group_tokens = 0, hits = 0;
    unsigned length = read_number(CONTEXT+1);
    check(length >= 2 && length-1 <= SWEEP_TOKENS, "invalid score window length");
    const unsigned tokens = length-1;
    unsigned capacity = (unsigned)sweep_batch_rows(tokens);
    if (capacity > rows) capacity = rows;
    const size_t total = (size_t)capacity*tokens;
    unsigned *ids = checked_malloc((size_t)capacity*length*sizeof(unsigned));
    residual *streams = checked_malloc(total*sizeof(*streams));
    float *x = checked_malloc(3*total*WIDTH*sizeof(float)), *y = x+total*WIDTH, *shortcut = y+total*WIDTH;
    struct route *routes = checked_malloc(total*sizeof(*routes));
    size_t stride = (size_t)LAYERS*EXPERTS;
    if (profile) route_counts = checked_malloc(capacity*stride*sizeof(unsigned));
    size_t tile = (128u<<20)/(VOCAB*sizeof(float));
    if (tile > tokens) tile = tokens;
    if (decode) tile = 1;
    double *loss = checked_malloc(2*tile*sizeof(double)), *kl = loss+tile;
    size_t *best = checked_malloc(tile*sizeof(size_t));
    uint32_t *rank = top ? checked_malloc(tile*REFERENCE_TOP*sizeof(uint32_t)) : NULL;
    float *logp = top ? checked_malloc(tile*REFERENCE_TOP*sizeof(float)) : NULL;
    float *scores = checked_malloc(tile*VOCAB*sizeof(float));
    for (unsigned start = 0; start < rows;) {
        unsigned count = rows-start < capacity ? rows-start : capacity;
        if (profile) memset(route_counts, 0, count*stride*sizeof(unsigned));
        for (unsigned r = 0; r < count; ++r) {
            if (start+r) check(read_number(CONTEXT+1) == length, "score: unequal row lengths");
            unsigned *seq = ids+r*length;
            for (unsigned k = 0; k < length; ++k) seq[k] = read_number(VOCAB);
            embed(seq, tokens, streams+r*tokens);
        }
        struct layer_sweep sweep = {.layers=LAYERS, .rows=count, .batch=capacity};
        while (sweep_next(&sweep)) {
            unsigned l = (unsigned)sweep.layer;
            if (decode) {
                // Teacher forcing fixes the input IDs. Keep this layer hot while calling its actual one-token kernels.
                for (unsigned t = 0; t < count*tokens; ++t) {
                    unsigned pos = t%tokens;
                    run_layer(l, streams+t, x, y, shortcut+(size_t)t*WIDTH, routes+t, 1, pos, pos ? 0 : 1);
                }
            } else run_layer(l, streams, x, y, shortcut, routes, count*tokens, 0, tokens);
            if ((native || getenv("MODEL_SCORE_PROGRESS")) && (sweep.layer+1 == LAYERS || (sweep.layer+1)%8 == 0))
                fprintf(stderr, "score: rows %u-%u/%u, layer %zu/%u\n", start+1, start+count, rows, sweep.layer+1, LAYERS);
        }
        for (unsigned r = 0; !moments && r < count; ++r) {
            double nll = 0, divergence = 0;
            unsigned agree = 0;
            for (unsigned pos = 0; pos < tokens;) {
                unsigned n = tokens-pos < tile ? tokens-pos : (unsigned)tile;
                for (unsigned t = 0; t < n; ++t)
                    read_streams(streams[r*tokens+pos+t], ends.read, ends.norm, x+t*WIDTH);
                mv_batch(ends.head, x, scores, n);
                const unsigned *next = ids+r*length+pos+1;
                if (read_top) for (unsigned t = 0; t < n; ++t) {
                    size_t at = t*REFERENCE_TOP;
                    check(fread(rank+at, sizeof(*rank), REFERENCE_TOP, top) == REFERENCE_TOP &&
                          fread(logp+at, sizeof(*logp), REFERENCE_TOP, top) == REFERENCE_TOP, "score: truncated top tokens");
                    for (unsigned k = 0; k < REFERENCE_TOP; ++k)
                        check(rank[at+k] < VOCAB, "score: invalid top token");
                }
                struct score_job job = {scores, VOCAB, next, loss, best, write_top ? rank : NULL, write_top ? logp : NULL,
                                        read_top ? rank : NULL, read_top ? logp : NULL, kl, NULL};
                parallel_for(n, 1, &job, score_distributions);
                for (unsigned t = 0; t < n; ++t) {
                    nll += loss[t];
                    hits += best[t] == next[t];
                    if (read_top) {
                        divergence += kl[t];
                        agree += best[t] == rank[t*REFERENCE_TOP];
                    }
                    if (write_top) check(fwrite(rank+t*REFERENCE_TOP, sizeof(*rank), REFERENCE_TOP, top) == REFERENCE_TOP &&
                                         fwrite(logp+t*REFERENCE_TOP, sizeof(*logp), REFERENCE_TOP, top) == REFERENCE_TOP,
                                         "score: cannot write top tokens");
                }
                pos += n;
            }
            unsigned row_number = start+r+1;
            emit_score(nll, tokens, profile ? route_counts+r*stride : NULL, row_number, read_top ? &divergence : NULL, agree);
            group_nll += nll;
            group_tokens += tokens;
            if (native && (group ? row_number%group == 0 : row_number == rows)) {
                printf("SCORE %.17g %zu %zu\n", group_nll/group_tokens, group_tokens, hits);
                group_nll = 0;
                group_tokens = hits = 0;
            }
        }
        start += count;
    }
    char extra[2];
    check(scanf("%1s", extra) == EOF && !ferror(stdin), "score: unexpected input");
    if (read_top) check(fgetc(top) == EOF && !ferror(top), "score: extra top tokens");
    if (top) check(!fclose(top), "score: cannot close top tokens");
    free(loss);
    free(best);
    free(rank);
    free(logp);
    free(scores);
    free(routes);
    free(x);
    free(streams);
    free(ids);
}

// Streaming requests retain the actual incremental execution order.
static void score_rows(unsigned *ids)
{
    float *scores = checked_malloc((size_t)batch*VOCAB*sizeof(float));
    char word[32];
    unsigned rows = 0;
    while (scanf("%31s", word) == 1) {
        unsigned length = number(word, CONTEXT+1);
        check(length >= 2, "score needs at least two tokens");
        for (unsigned i = 0; i < length; ++i) ids[i] = read_number(VOCAB);
        resume(ids, 1);
        double nll = 0;
        for (unsigned pos = 0; pos+1 < length;) {
            unsigned n = length-1-pos < batch ? length-1-pos : batch;
            block(ids+pos, pos, n, scores, NULL, true);
            double loss[MAX_BATCH];
            size_t best[MAX_BATCH];
            struct score_job job = {.logits=scores, .V=VOCAB, .next=ids+pos+1, .nll=loss, .best=best};
            score_distributions(&job, 0, n);
            for (unsigned t = 0; t < n; ++t) nll += loss[t];
            pos += n;
        }
        cached = length-1;
        emit_score(nll, length-1, route_counts, ++rows, NULL, 0);
        if (route_counts) memset(route_counts, 0, (size_t)LAYERS*EXPERTS*sizeof(unsigned));
    }
    check(!ferror(stdin), "score input failed");
    free(scores);
}

static void request(unsigned *ids, unsigned length, unsigned count, bool serve, bool dump, struct tokenizer *codec)
{
    check(length && count && length <= CONTEXT-count+1, "invalid length or context exceeded");
    const char *reuse = serve ? getenv("MODEL_REUSE") : NULL;
    bool aligned = reuse && !strcmp(reuse, "aligned");
    bool keep = aligned || (reuse && !strcmp(reuse, "turn"));
    check(!reuse || keep || !strcmp(reuse, "0"), "MODEL_REUSE: expected 0, turn or aligned");
    unsigned cut = length-1;
    if (aligned) {
        const char *at = getenv("MODEL_ALIGNED_PREFIX");
        cut = at && strcmp(at, "auto") ? number(at, CONTEXT+1) : aligned_prompt_cut(length, GROUP);
        if (!cut) cut = length-1;
    }
    hints = merged = 0;
    hits = loads = 0;
    double start = seconds();
    unsigned reused = resume(ids, keep ? length : 1);
    if (keep && cut == reused && cut && saved != cut) {
        transfer(false);
        saved = cut;
    }
    if (keep) memcpy(history, ids, length*sizeof(*ids));
    const char *head = getenv("MODEL_HEAD_GREEDY");
    bool compact = head && number(head, 2) && !dump && !getenv("MODEL_DUMP_LOGITS") && ends.head.format == BF && !ends.head.bits;
    float *logits = compact ? NULL : checked_malloc(VOCAB*sizeof(float));
    unsigned next = 0;
    for (unsigned i = reused; i < length;) {
        unsigned end = i+batch < length ? i+batch : length;
        if (keep && i < cut && cut < end) end = cut;
        block(ids+i, i, end-i, end == length ? logits : NULL, end == length && compact ? &next : NULL, false);
        i = end;
        if (keep && i == cut && cut < length) {
            transfer(false);
            saved = cut;
        }
    }
    double prefilled = start;
    for (unsigned i = 0; i < count; ++i) {
        if (i) block(&next, length-1+i, 1, logits, compact ? &next : NULL, false);
        if (!i) {
            prefilled = seconds();
            if (serve && logits) write_prompt_logits(logits, length, VOCAB);
        }
        if (dump) check(fwrite(logits, sizeof(float), VOCAB, stdout) == VOCAB, "logits write failed");
        else {
            if (!compact) {
                next = 0;
                for (unsigned j = 1; j < VOCAB; ++j) if (logits[j] > logits[next]) next = j;
            }
            if (keep && i+1 < count) history[length+i] = next;
            if (codec) {
                size_t n;
                char *piece = tokenizer_decode(codec, &next, 1, &n);
                bool stop = !strcmp(piece, "</s>");
                if (!stop) fwrite(piece, 1, n, stdout);
                free(piece);
                if (stop) break;
            } else printf(serve ? "TOKEN %u\n" : "%u\n", next);
            fflush(stdout);
        }
    }
    cached = length+count-1;
    if (serve) {
        struct rusage usage;
        check(!getrusage(RUSAGE_SELF, &usage), "cannot measure RSS");
        printf("METRICS {\"prompt_tokens\":%u,\"reused_tokens\":%u,\"decode_steps\":%u,\"accepted_drafts\":0,"
               "\"prefill_ms\":%.6f,\"decode_ms\":%.6f,\"peak_rss_bytes\":%ld,\"kv_capacity_bytes\":%zu,"
               "\"kv_evictions\":%llu,\"checkpoint_bytes\":%zu,\"expert_page_hints\":%u,\"expert_merges\":%u,"
               "\"expert_hits\":%zu,\"expert_loads\":%zu,\"expert_cache_bytes\":%zu,\"verified_bytes\":%zu}\n",
               length,reused,count-1,(prefilled-start)*1000,(seconds()-prefilled)*1000,usage.ru_maxrss,
               kv_spill_memory_bytes(&store),(unsigned long long)store.stats.evictions,saved ? carry : 0,hints,merged,
               hits,loads,slots*expert_bytes,verified_bytes);
        fflush(stdout);
    }
    free(logits);
}

int main(int argc, char **argv)
{
    if (argc == 2 && !strcmp(argv[1], "info")) {
        printf("{\"backend\":\"mapped-text\",\"quality\":\"unverified\",\"vocab\":%u,\"layers\":%u,"
               "\"context\":%u,\"shards\":%u,\"turn_reuse\":true,\"kv_spill_fp32\":true,"
               "\"expert_prefetch\":true,\"dflash\":false,\"mtp\":false,\"dense_bits\":%u,\"hot_bytes\":%zu,"
               "\"standalone\":%s,\"q4_matrices\":%u,\"q8_matrices\":%u,"
               "\"layout_sha256\":\"%s\",\"expert_projections\":{\"ternary\":%u,\"q3\":%u,\"mx4\":%u}}\n",
               VOCAB, LAYERS, CONTEXT, STANDALONE ? 0 : FILES, dense_bits, hot_bytes,
               STANDALONE ? "true" : "false", Q4_MATRICES, Q8_MATRICES, layout_hash, TERNARY_EXPERTS, Q3_EXPERTS, MX4_EXPERTS);
        return 0;
    }
    bool serve = (argc == 2 || argc == 3) && !strcmp(argv[1], "serve");
    bool profile = argc == 3 && !strcmp(argv[1], "score-routes");
    bool score = profile || ((argc == 2 || argc == 3) && !strcmp(argv[1], "score"));
    bool dump = argc >= 4 && !strcmp(argv[1], "logits");
    bool text = argc == 5 && !strcmp(argv[1], "complete");
    check(score || dump || serve || text || (argc >= 5 && !strcmp(argv[1], "generate")),
          "usage: info | score MODEL_DIR | serve MODEL_DIR | logits MODEL_DIR ID... | generate MODEL_DIR COUNT ID... | complete MODEL_DIR COUNT TEXT");
    const char *dir = argc > 2 ? argv[2] : getenv("MODEL_DIR");
    check(STANDALONE || (dir && *dir), "provide the checkpoint directory");
    const uint8_t *addresses[HOT_FILE+1] = {0};
    base = addresses;
    struct mapped sidecar = {0};
    if (hot_bytes) {
        char path[PATH_MAX];
        uint32_t capacity = sizeof(path)-4;
        check(!_NSGetExecutablePath(path, &capacity), "cannot locate packed weights");
        sidecar = map_file(strcat(path, ".hot"));
        check(sidecar.size == hot_bytes, "packed size mismatch");
        addresses[HOT_FILE] = sidecar.data;
        const char *policy = getenv("MODEL_VERIFY");
        check(!policy || !strcmp(policy, "full") || !strcmp(policy, "lazy"), "MODEL_VERIFY: expected full or lazy");
        if (getenv("MODELC_NATIVE_ROWS") || !policy || !strcmp(policy, "full")) {
            for (size_t i = 0; i < hot_bytes; i += 1u<<28) {
                size_t n = hot_bytes-i < (1u<<28) ? hot_bytes-i : (1u<<28);
                verify_range(i, n);
                drop_range(sidecar, i, n);
            }
        }
    }
    const char *depth = getenv("MODEL_PREFETCH");
    prefetch = depth ? number(depth, TOP+1) : 0;
    const char *width = getenv("MODEL_BATCH");
    batch = width ? number(width, MAX_BATCH+1) : MAX_BATCH;
    check(batch, "MODEL_BATCH: expected 1 to 8");
    struct mapped files[FILES];
    const char *budget = getenv("MODEL_EXPERT_CACHE");
    if (budget && strcmp(budget, "0")) {
        slots = size_setting("MODEL_EXPERT_CACHE", budget, 1)/expert_bytes;
        size_t limit = 0;
        for (unsigned i = 0; i < LAYERS; ++i) if (ops[i].kind == 'E') limit += EXPERTS;
        if (slots > limit) slots = limit;
        if (slots) {
            arena = checked_malloc(slots*expert_bytes);
            addresses[FILES] = arena;
            frequency = calloc(LAYERS*EXPERTS, sizeof(*frequency));
            check(frequency, "expert counts allocation failed");
            owners = checked_malloc(slots*sizeof(*owners));
            memset(owners, 0xff, slots*sizeof(*owners));
        }
    }
    if (!STANDALONE) for (unsigned i = 0; i < FILES; ++i) {
        char *path = path_join(dir, shards[i].name), digest[65];
        files[i] = map_file(path);
        check(files[i].size == shards[i].size, "%s: changed shard size", path);
        addresses[i] = files[i].data;
        sha256_bytes(addresses[i], shards[i].header, digest);
        check(!strcmp(digest, shards[i].digest), "%s: changed shard layout", path);
        free(path);
    }
    for (unsigned i = 0; i < MAX_COLS; ++i) column_signs[i] = fit_signs[i%QUANT_GROUP];
    g32_specialize = true;
    for (unsigned i = 0; i < 256; ++i) fp8_table[i] = fp8_e4m3(i);
    unsigned attention = 0;
    saved_bytes = ((size_t)GH*DK*DV + (size_t)TAPS*GH*(DK+STEPS*(DK+DV)))*sizeof(float);
    for (unsigned i = 0; i < LAYERS; ++i) {
        if (ops[i].kind == 'M') {
            states[i].memory = calloc(1, saved_bytes);
            check(states[i].memory, "delta state allocation failed");
            states[i].ring = states[i].memory + GH*DK*DV;
            carry += saved_bytes;
        } else if (ops[i].kind == '*') states[i].layer = attention++;
    }
    const char *spill = getenv("MODEL_KV_SPILL"), *ram = getenv("MODEL_KV_SPILL_RAM");
    check(!ram || spill, "MODEL_KV_SPILL_RAM requires MODEL_KV_SPILL");
    size_t hot = !spill ? SIZE_MAX : ram ? size_setting("MODEL_KV_SPILL_RAM", ram, 1) : KV_SPILL_DEFAULT_HOT;
    check(kv_spill_open(&store, spill, attention, (CONTEXT+GROUP-1)/GROUP, GROUP*STRIDE*sizeof(float), hot),
          "KV store: %s", strerror(errno));
    unsigned *ids = NULL;
    struct tokenizer *codec = NULL;
    if (score) {
        const char *native = !profile ? getenv("MODELC_NATIVE_ROWS") : NULL;
        const char *setting = native ? native : getenv("MODEL_SCORE_ROWS");
        unsigned rows = setting ? number(setting, UINT_MAX) : 0;
        const char *fit = getenv("MODELC_FIT_MOMENTS");
        size_t entries = (size_t)FIT_COUNT*QUANT_GROUP*QUANT_GROUP;
        if (fit) {
            check(rows && !native && !profile && !hot_bytes && batch > 1 && entries, "invalid calibration invocation");
            moments = calloc(entries, sizeof(*moments));
            check(moments, "calibration allocation failed");
        }
        if (rows && (native || batch > 1)) score_windows(rows, profile, native != NULL);
        else {
            ids = checked_malloc(CONTEXT*sizeof(unsigned));
            if (profile) {
                route_counts = calloc((size_t)LAYERS*EXPERTS, sizeof(*route_counts));
                check(route_counts, "cannot allocate routing profile");
            }
            score_rows(ids);
        }
        if (moments) {
            FILE *f = fopen(fit, "wbx");
            check(f && fwrite(moments, sizeof(float), entries, f) == entries && !fclose(f), "cannot save calibration");
            free(moments);
        }
        free(route_counts);
    } else if (serve) {
        ids = checked_malloc(CONTEXT*sizeof(unsigned));
        history = checked_malloc(CONTEXT*sizeof(unsigned));
        char word[16];
        while (scanf("%15s", word) == 1) {
            check(!strcmp(word, "generate"), "serve: expected generate");
            unsigned count = read_number(CONTEXT+1);
            unsigned length = read_number(CONTEXT+1);
            for (unsigned i = 0; i < length; ++i) ids[i] = read_number(VOCAB);
            request(ids, length, count, true, false, NULL);
        }
    } else {
        unsigned count = dump ? 1 : number(argv[3], CONTEXT+1);
        unsigned start = dump ? 3 : 4, length = argc-start;
        if (text) {
            codec = tokenizer_open(dir);
            check(tokenizer_vocabulary(codec) == VOCAB, "tokenizer vocabulary mismatch");
            const struct tokenizer_segment segments[] = {{"<s>",3,true},{argv[4],strlen(argv[4]),false}};
            size_t n = tokenizer_encode_segments(codec, segments, 2, &ids);
            check(n <= CONTEXT, "prompt exceeds context");
            length = (unsigned)n;
        } else {
            ids = checked_malloc(length*sizeof(unsigned));
            for (unsigned i = 0; i < length; ++i) ids[i] = number(argv[start+i], VOCAB);
        }
        request(ids, length, count, false, dump, codec);
    }
    tokenizer_close(codec);
    for (unsigned i = 0; i < LAYERS; ++i) free(states[i].memory);
    kv_spill_close(&store);
    if (!STANDALONE) for (unsigned i = 0; i < FILES; ++i) unmap_file(files[i]);
    if (hot_bytes) unmap_file(sidecar);
    free(owners);
    free(frequency);
    free(arena);
    free(checkpoint);
    free(history);
    free(ids);
    return 0;
}
