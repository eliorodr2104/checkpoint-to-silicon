// The packed 4-bit DSpark sidecar and the fast draft kernels against the scalar BF16 proposal they replaced.
//   test_dspark_q4            a synthetic drafter (BF16 sidecar written, packed and mapped under build/)
//   test_dspark_q4 DIR        the drafter of DIR (config.json, BF16 mtp.safetensors) at its real shapes, with a synthetic
//                             target readout and target features: latency and size, not acceptance
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <dirent.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include "../src/common/util.h"
#include "../src/emit/draft_pack.h"
#include "../src/frontend/dspark.h"
#include "../src/reference/dspark_block.h"
#include "../src/reference/dspark_head.h"
#include "../src/reference/tech_dspark.h"

// ---- The scalar reference: the proposal as it ran before the tiled kernels, for a BF16 checkpoint. ----

enum { HEAD_TILE = 128 };

static float widen(uint16_t word)
{
    const uint32_t bits = (uint32_t)word << 16;
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static float dot(const uint16_t *x, const uint16_t *y, size_t n)
{
    float sum = 0;
    for (size_t i = 0; i < n; ++i) sum = fmaf(widen(x[i]), widen(y[i]), sum);
    return sum;
}

static void linear(const uint16_t *weights, const uint16_t *input, size_t rows, size_t cols, uint16_t *out)
{
    for (size_t r = 0; r < rows; ++r) out[r] = bfloat16_bits(dot(weights + r * cols, input, cols));
}

// Fused residual RMSNorm reads the FP32 sum before rounding it for the next residual update.
static void norm(uint16_t *x, uint16_t *residual, const uint16_t *gain, size_t n, float eps, float *work)
{
    float squares = 0;
    for (size_t i = 0; i < n; ++i) {
        float value = widen(x[i]);
        if (residual) {
            value += widen(residual[i]);
            residual[i] = bfloat16_bits(value);
        }
        work[i] = value;
        squares = fmaf(value, value, squares);
    }
    const float inv = 1.0f / sqrtf(squares / (float)n + eps);
    for (size_t i = 0; i < n; ++i) x[i] = bfloat16_bits(work[i] * inv * widen(gain[i]));
}

static void frequency(const struct dspark_checkpoint *m, float *inv)
{
    for (size_t i = 0; i < m->head_dim / 2; ++i) inv[i] = 1.0f / powf(m->theta, (float)(2 * i) / m->head_dim);
}

static void rope_row(const float *inv, size_t dim, size_t position, float *row)
{
    for (size_t i = 0; i < dim / 2; ++i) {
        const float angle = (float)position * inv[i];
        row[i] = cosf(angle), row[dim / 2 + i] = sinf(angle);
    }
}

static void normalize_rotate(uint16_t *x, size_t heads, size_t dim, const uint16_t *gain, float eps,
                             const float *row, float *work)
{
    for (size_t h = 0; h < heads; ++h) {
        uint16_t *head = x + h * dim;
        norm(head, NULL, gain, dim, eps, work);
        for (size_t i = 0; i < dim / 2; ++i) {
            const size_t j = dim / 2 + i;
            const float a = widen(head[i]), b = widen(head[j]), c = row[i], s = row[j];
            head[i] = bfloat16_bits(a * c - b * s);
            head[j] = bfloat16_bits(b * c + a * s);
        }
    }
}

static void attend(const struct dspark_checkpoint *m, const struct dspark_context_kv *past, size_t history,
                   const uint16_t *query, const uint16_t *keys, const uint16_t *values,
                   float *score, float *sum, uint16_t *mixed)
{
    const size_t D = m->head_dim, K = (size_t)m->kv_heads * D, group = m->heads / m->kv_heads;
    const size_t start = past->count - history, n = history + m->block;
    const float scale = 1.0f / sqrtf((float)D);
    for (size_t h = 0; h < m->heads; ++h) {
        const size_t at = h / group * D;
        float peak = -INFINITY, total = 0;
        for (size_t i = 0; i < n; ++i) {
            const uint16_t *k = i < history ? past->keys + (start + i) * K : keys + (i - history) * K;
            score[i] = dot(query + h * D, k + at, D) * scale;
            peak = fmaxf(peak, score[i]);
        }
        memset(sum, 0, D * sizeof(*sum));
        for (size_t i = 0; i < n; ++i) {
            const float weight = expf(score[i] - peak);
            total += weight;
            const float rounded = widen(bfloat16_bits(weight));
            const uint16_t *v = i < history ? past->values + (start + i) * K : values + (i - history) * K;
            for (size_t j = 0; j < D; ++j) sum[j] = fmaf(rounded, widen(v[at + j]), sum[j]);
        }
        for (size_t j = 0; j < D; ++j) mixed[h * D + j] = bfloat16_bits(sum[j] / total);
    }
}

static void scalar_block(const struct dspark_checkpoint *m, const uint16_t *anchor, size_t position,
                         const struct dspark_context_kv *context, uint16_t *hidden)
{
    const size_t W = m->width, D = m->head_dim, H = m->hidden, B = m->block;
    const size_t Q = (size_t)m->heads * D, K = (size_t)m->kv_heads * D;
    const size_t wide = W > D ? W : D;
    float *scratch = checked_malloc((wide + (B + 1) * D + position + B) * sizeof(*scratch));
    float *inv = scratch + wide, *rope = inv + D, *score = rope + B * D;
    uint16_t *buffers = checked_malloc((B * (W + Q + 2 * K) + 2 * H + Q) * sizeof(*buffers));
    uint16_t *residual = buffers, *q = residual + B * W, *k = q + B * Q, *v = k + B * K;
    uint16_t *mixed = v + B * K, *gate = mixed + Q, *up = gate + H;
    frequency(m, inv);
    for (size_t t = 0; t < B; ++t) {
        memcpy(hidden + t * W, t ? m->mask : anchor, W * sizeof(*hidden));
        rope_row(inv, D, position + t, rope + t * D);
    }
    memcpy(residual, hidden, B * W * sizeof(*residual));
    for (unsigned l = 0; l < m->layers; ++l) {
        const struct dspark_layer *w = m->layer + l;
        const struct dspark_context_kv *past = context + l;
        const size_t history = w->context_window && w->context_window < position ? w->context_window : position;
        for (size_t t = 0; t < B; ++t) {
            uint16_t *x = hidden + t * W;
            norm(x, l ? residual + t * W : NULL, w->input_norm, W, m->eps, scratch);
            linear(w->q, x, Q, W, q + t * Q);
            linear(w->k, x, K, W, k + t * K);
            linear(w->v, x, K, W, v + t * K);
            normalize_rotate(q + t * Q, m->heads, D, w->q_norm, m->eps, rope + t * D, scratch);
            normalize_rotate(k + t * K, m->kv_heads, D, w->k_norm, m->eps, rope + t * D, scratch);
        }
        for (size_t t = 0; t < B; ++t) {
            uint16_t *x = hidden + t * W;
            attend(m, past, history, q + t * Q, k, v, score, scratch, mixed);
            linear(w->o, mixed, W, Q, x);
            norm(x, residual + t * W, w->post_norm, W, m->eps, scratch);
            linear(w->gate, x, H, W, gate);
            linear(w->up, x, H, W, up);
            for (size_t j = 0; j < H; ++j) {
                const float f = widen(gate[j]);
                gate[j] = bfloat16_bits(f / (1.0f + expf(-f)) * widen(up[j]));
            }
            linear(w->down, gate, W, H, x);
        }
    }
    for (size_t t = 0; t < B; ++t) norm(hidden + t * W, residual + t * W, m->norm, W, m->eps, scratch);
    free(buffers), free(scratch);
}

static void scalar_suggest(const struct dspark_checkpoint *d, const uint16_t *readout, const uint16_t *folded,
                    const uint16_t *bias, const uint16_t *hidden, const uint16_t *last_features, uint32_t anchor,
                    unsigned steps, uint32_t *proposals)
{
    const size_t W = d->width, R = d->rank, V = d->vocab;
    float *weights = checked_malloc(((HEAD_TILE + (size_t)steps) * W + (size_t)steps * HEAD_TILE + 3 * R) * sizeof(*weights));
    float *input = weights + HEAD_TILE * W, *scores = input + (size_t)steps * W, *context = scores + (size_t)steps * HEAD_TILE;
    uint16_t *base = checked_malloc((((size_t)steps + 1) * V + W + 3 * R) * sizeof(*base));
    uint16_t *logits = base + (size_t)steps * V, *mixed = logits + V, *latent = mixed + W;
    uint16_t *state[2] = {latent + R, latent + 2 * R};
    memset(state[0], 0, R * sizeof(**state));
    for (size_t i = 0; i < (size_t)steps * W; ++i) input[i] = widen(hidden[W + i]);
    for (size_t from = 0; from < V; from += HEAD_TILE) {
        const size_t n = V - from < HEAD_TILE ? V - from : HEAD_TILE;
        for (size_t i = 0; i < n * W; ++i) weights[i] = widen(readout[from * W + i]);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)steps, (int)n, (int)W, 1, input, (int)W,
                    weights, (int)W, 0, scores, (int)n);
        for (size_t t = 0; t < steps; ++t)
            for (size_t i = 0; i < n; ++i) base[t * V + from + i] = bfloat16_bits(scores[t * n + i]);
    }
    dspark_mix(last_features, d->fuse + (size_t)d->layers * d->taps, d->markov_norm, d->taps, W, d->eps, mixed);
    uint32_t prev = anchor;
    for (size_t t = 0; t < steps; ++t) {
        dspark_markov_context(d->projection, d->projection_bias, hidden + (t + 1) * W, mixed, R, W, context);
        dspark_markov_step(d->projection, context, state[t % 2], d->previous + (size_t)prev * R, R, W, state[(t + 1) % 2], latent);
        dspark_markov_logits(base + t * V, folded, bias, latent, V, R, d->cap, logits);
        float peak = -INFINITY;
        prev = UINT32_MAX;
        for (uint32_t id = 0; id < V; ++id) {
            const float value = widen(logits[id]);
            if (value > peak) peak = value, prev = id;
        }
        proposals[t] = prev;
    }
    free(base), free(weights);
}

// ---- Fixture ----

static uint64_t seed = 88172645463325252u;
static float uniform(void)
{
    seed ^= seed << 13, seed ^= seed >> 7, seed ^= seed << 17;
    return (float)(seed >> 40) * 0x1p-24f;
}

static float gaussian(void) { return sqrtf(-2 * logf(uniform() + 0x1p-25f)) * cosf(6.2831853f * uniform()); }

static uint16_t *random_words(size_t n, float mean, float spread)
{
    uint16_t *out = checked_malloc(n * sizeof(*out));
    for (size_t i = 0; i < n; ++i) out[i] = bfloat16_bits(mean + spread * gaussian());
    return out;
}

static void tensor(FILE *header, FILE *data, const char *name, size_t rows, size_t cols, float mean, float spread)
{
    const size_t n = rows * (cols ? cols : 1), at = (size_t)ftell(data);
    uint16_t *w = random_words(n, mean, spread);
    fprintf(header, "%s\"%s\":{\"dtype\":\"BF16\",\"shape\":[%zu", at ? "," : "{", name, rows);
    if (cols) fprintf(header, ",%zu", cols);
    fprintf(header, "],\"data_offsets\":[%zu,%zu]}", at, at + 2 * n);
    check(fwrite(w, 2, n, data) == n, "fixture: write failed");
    free(w);
}

enum { W = 256, F = 1024, HEADS = 8, KV = 4, D = 32, R = 64, LAYERS = 3, TAPS = 4, V = 8000, PADDED = 8064, BLOCK = 8 };

static void write_synthetic(const char *dir)
{
    char *path = path_join(dir, "config.json");
    FILE *f = fopen(path, "w");
    check(f, "fixture: cannot write %s", path);
    fprintf(f, "{\"text_config\":{\"hidden_size\":%d,\"num_hidden_layers\":4,\"vocab_size\":%d,\"unpadded_vocab_size\":%d,"
            "\"final_logit_softcapping\":30,\"loop_config\":{\"core_start\":1,\"core_end\":3,\"num_passes\":2,\"is_varloop\":false}},"
            "\"mtp_config\":{\"hidden_size\":%d,\"num_hidden_layers\":%d,\"num_attention_heads\":%d,\"num_key_value_heads\":%d,"
            "\"head_dim\":%d,\"intermediate_size\":%d,\"max_position_embeddings\":4096,\"block_size\":%d,\"markov_rank\":%d,"
            "\"torch_dtype\":\"bfloat16\",\"markov_head_type\":\"rnn_hidden\",\"q_bias\":false,\"o_bias\":false,"
            "\"rms_norm_eps\":1e-6,\"rope_theta\":1000000,\"local_layer_ids\":[0,2],\"sliding_window_size\":64,"
            "\"target_layer_ids\":[0,1,3,6]}}", W, PADDED, V, W, LAYERS, HEADS, KV, D, F, BLOCK, R);
    check(fclose(f) == 0, "fixture: write failed");
    free(path);

    char *text = NULL;
    size_t length = 0;
    FILE *header = open_memstream(&text, &length), *data = tmpfile();
    check(header && data, "fixture: cannot allocate");
    const float wide = 1 / sqrtf(W);
    tensor(header, data, "fuse_weight", LAYERS + 1, TAPS, 0, 0.5f);
    tensor(header, data, "mask_embed", W, 0, 0, 1);
    tensor(header, data, "norm.weight", W, 0, 1, 0.1f);
    tensor(header, data, "markov_head.dflare_norm.weight", W, 0, 1, 0.1f);
    tensor(header, data, "markov_head.markov_w1.weight", PADDED, R, 0, 1);
    tensor(header, data, "markov_head.rnn_proj.weight", 3 * R, 2 * (W + R), 0, 1 / sqrtf(2 * (W + R)));
    tensor(header, data, "markov_head.rnn_proj.bias", 3 * R, 0, 0, 0.1f);
    tensor(header, data, "markov_head.hidden_out.weight", W, R, 0, 1 / sqrtf(R));
    tensor(header, data, "markov_head.hidden_out.bias", W, 0, 0, 0.1f);
    for (int l = 0; l < LAYERS; ++l) {
        const struct { const char *name; size_t rows, cols; float mean, spread; } t[] = {
            {"dflare_norm", W, 0, 1, 0.1f}, {"input_layernorm", W, 0, 1, 0.1f}, {"post_attention_layernorm", W, 0, 1, 0.1f},
            {"self_attn.q_norm", D, 0, 1.5f, 0.1f}, {"self_attn.k_norm", D, 0, 1.5f, 0.1f}, {"self_attn.k_norm_ctx", D, 0, 1.5f, 0.1f},
            {"self_attn.q_proj", HEADS * D, W, 0, wide}, {"self_attn.k_proj", KV * D, W, 0, wide}, {"self_attn.v_proj", KV * D, W, 0, wide},
            {"self_attn.o_proj", W, HEADS * D, 0, 1 / sqrtf(HEADS * D)}, {"self_attn.k_proj_ctx", KV * D, W, 0, wide},
            {"self_attn.v_proj_ctx", KV * D, W, 0, wide}, {"mlp.gate_proj", F, W, 0, wide}, {"mlp.up_proj", F, W, 0, wide},
            {"mlp.down_proj", W, F, 0, 1 / sqrtf(F)},
        };
        for (size_t i = 0; i < sizeof(t) / sizeof(*t); ++i) {
            char name[96];
            snprintf(name, sizeof(name), "layers.%d.%s.weight", l, t[i].name);
            tensor(header, data, name, t[i].rows, t[i].cols, t[i].mean, t[i].spread);
        }
    }
    fputc('}', header);
    check(fclose(header) == 0, "fixture: write failed");
    const size_t bytes = (size_t)ftell(data);
    uint8_t *payload = checked_malloc(bytes);
    rewind(data);
    check(fread(payload, 1, bytes, data) == bytes, "fixture: read failed");
    fclose(data);
    path = path_join(dir, "mtp.safetensors");
    f = fopen(path, "wb");
    check(f, "fixture: cannot write %s", path);
    const uint64_t padded = (length + 7) / 8 * 8;
    fwrite(&padded, 8, 1, f), fprintf(f, "%-*s", (int)padded, text), fwrite(payload, 1, bytes, f);
    check(fclose(f) == 0, "fixture: write failed");
    free(path), free(text), free(payload);
}

// ---- Checks ----

struct proposal { uint16_t *hidden; uint32_t token[64]; double ms; };
enum mode { SCALAR, FAST };

static struct proposal propose(const struct dspark_checkpoint *d, enum mode mode, const uint16_t *readout, const uint16_t *fold,
                               const uint16_t *features, const uint16_t *anchor, size_t history, uint32_t token)
{
    const size_t K = (size_t)d->kv_heads * d->head_dim, stride = (size_t)d->taps * d->width;
    struct dspark_context_kv context[16];
    check(d->layers <= 16 && d->block <= 64, "test: drafter too large");
    for (unsigned l = 0; l < d->layers; ++l) {
        uint16_t *kv = checked_malloc(2 * history * K * sizeof(*kv));
        dspark_build_context_kv(d, l, features, history, 0, kv, kv + history * K);
        context[l] = (struct dspark_context_kv){kv, kv + history * K, history};
    }
    struct proposal p = {.hidden = checked_malloc((size_t)d->block * d->width * sizeof(uint16_t))};
    const uint16_t *last = features + (history - 1) * stride, *bias = fold + (size_t)d->vocab * d->rank;
    const double start = seconds();
    if (mode == SCALAR) {
        scalar_block(d, anchor, history, context, p.hidden);
        scalar_suggest(d, readout, fold, bias, p.hidden, last, token, d->block - 1, p.token);
    } else {
        dspark_block_forward(d, anchor, history, context, p.hidden);
        dspark_suggest(d, readout, fold, bias, p.hidden, last, token, NULL, d->block - 1, p.token);
    }
    p.ms = (seconds() - start) * 1e3;
    for (unsigned l = 0; l < d->layers; ++l) free((void *)context[l].keys);
    return p;
}

struct error { double worst, square, norm, peak; };
static void compare(struct error *e, const uint16_t *a, const uint16_t *b, size_t n)
{
    for (size_t i = 0; i < n; ++i) {
        const double x = widen(a[i]), miss = fabs(x - widen(b[i]));
        e->worst = fmax(e->worst, miss), e->peak = fmax(e->peak, fabs(x)), e->square += miss * miss, e->norm += x * x;
    }
}
static double relative(const struct error *e) { return sqrt(e->square / e->norm); }

static int ascending(const void *a, const void *b) { return (*(const double *)a > *(const double *)b) - (*(const double *)a < *(const double *)b); }
static double median(double *x, size_t n) { return qsort(x, n, sizeof(*x), ascending), x[n / 2]; }

// The packed decoder against its format, one matrix product against the scalar one, and the packed weights' error.
static void check_matrix(const struct dspark_checkpoint *bf16, const struct dspark_checkpoint *q4)
{
    const size_t cols = bf16->width, rows = bf16->hidden, tokens = 3;
    float *a = checked_malloc(2 * rows * cols * sizeof(*a)), *b = a + rows * cols;
    dspark_widen(false, bf16->layer[0].gate, cols, 0, rows, a);
    dspark_widen(true, q4->layer[0].gate, cols, 0, rows, b);
    const uint8_t *row = (const uint8_t *)q4->layer[0].gate + (rows - 1) * (cols / 64 * 36);
    double square = 0, norm = 0;
    for (size_t j = 0; j < cols; ++j) {
        const uint8_t *group = row + j / 64 * 36;
        _Float16 head[2];
        memcpy(head, group, 4);
        const unsigned code = group[4 + j % 32] >> (j % 64 < 32 ? 0 : 4) & 15;
        check(b[(rows - 1) * cols + j] == fmaf((float)code, (float)head[1], (float)head[0]), "packed decode differs at column %zu", j);
    }
    for (size_t i = 0; i < rows * cols; ++i) square += (double)(a[i] - b[i]) * (a[i] - b[i]), norm += (double)a[i] * a[i];
    check(sqrt(square / norm) < 0.10, "packed weights: relative error %.4f", sqrt(square / norm));

    uint16_t *x = random_words(tokens * cols, 0, 1), *y = checked_malloc(2 * tokens * rows * sizeof(*y)), *z = y + tokens * rows;
    dspark_linear(false, bf16->layer[0].gate, x, tokens, rows, cols, y);
    for (size_t t = 0; t < tokens; ++t) linear(bf16->layer[0].gate, x + t * cols, rows, cols, z + t * rows);
    struct error fast = {0}, packed = {0};
    compare(&fast, z, y, tokens * rows);
    dspark_linear(true, q4->layer[0].gate, x, tokens, rows, cols, y);
    compare(&packed, z, y, tokens * rows);
    check(relative(&fast) < 1e-4 && relative(&packed) < 0.12, "product error: BF16 %g, Q4 %g", relative(&fast), relative(&packed));
    serial_apply = true;  // one worker gives the same bits
    dspark_linear(true, q4->layer[0].gate, x, tokens, rows, cols, z);
    serial_apply = false;
    check(!memcmp(y, z, tokens * rows * sizeof(*y)), "the product depends on the number of workers");
    printf("one projection   Q4 weights rel. RMS %.4f | product vs scalar BF16: fast BF16 rel. RMS %.2g, Q4 %.4f\n",
           sqrt(square / norm), relative(&fast), relative(&packed));
    free(a), free(x), free(y);
}

// Element (r, c) read from the format's own description (dspark.h), sharing no code with dspark_widen.
static double element(bool packed, const uint16_t *weights, size_t cols, size_t r, size_t c)
{
    if (!packed) return widen(weights[r * cols + c]);
    const uint8_t *group = (const uint8_t *)weights + (r * (cols / 64) + c / 64) * 36;
    _Float16 head[2];
    memcpy(head, group, sizeof(head));
    const unsigned byte = group[4 + c % 32];
    return (double)head[0] + (double)head[1] * (c % 64 < 32 ? byte & 15 : byte >> 4);
}

static double bf16(double x) { return widen(bfloat16_bits((float)x)); }

static void rms_norm(double *x, const uint16_t *gain, size_t n, double eps)
{
    double squares = 0;
    for (size_t i = 0; i < n; ++i) squares += x[i] * x[i];
    for (size_t i = 0; i < n; ++i) x[i] = bf16(x[i] / sqrt(squares / (double)n + eps) * widen(gain[i]));
}

// Context K/V against the definition in FP64, one token and one row at a time, rounded to BF16 where the drafter rounds.
static void check_context(const struct dspark_checkpoint *d, size_t count, size_t position)
{
    const size_t w = d->width, dim = d->head_dim, K = (size_t)d->kv_heads * dim, taps = d->taps;
    uint16_t *features = random_words(count * taps * w, 0, 1), *kv = checked_malloc(2 * count * K * sizeof(*kv));
    uint16_t *oracle = checked_malloc(2 * count * K * sizeof(*oracle));
    double *mixed = checked_malloc((w + K + taps) * sizeof(*mixed)), *key = mixed + w, *alpha = key + K;
    struct error keys = {0}, values = {0};
    for (unsigned l = 0; l < d->layers; ++l) {
        const struct dspark_layer *layer = d->layer + l;
        double mass = 0;
        for (size_t i = 0; i < taps; ++i) mass += exp(widen(layer->fuse[i]));
        for (size_t i = 0; i < taps; ++i) alpha[i] = bf16(exp(widen(layer->fuse[i])) / mass);
        for (size_t t = 0; t < count; ++t) {
            for (size_t c = 0; c < w; ++c) {
                mixed[c] = 0;
                for (size_t i = 0; i < taps; ++i) mixed[c] += alpha[i] * widen(features[(t * taps + i) * w + c]);
            }
            rms_norm(mixed, layer->dflare_norm, w, d->eps);
            for (size_t r = 0; r < K; ++r) {
                double k = 0, v = 0;
                for (size_t c = 0; c < w; ++c) {
                    k += element(d->packed, layer->k_ctx, w, r, c) * mixed[c];
                    v += element(d->packed, layer->v_ctx, w, r, c) * mixed[c];
                }
                key[r] = bf16(k), oracle[(count + t) * K + r] = bfloat16_bits((float)v);
            }
            for (size_t h = 0; h < K; h += dim) {
                rms_norm(key + h, layer->k_ctx_norm, dim, d->eps);
                for (size_t i = 0; i < dim / 2; ++i) {
                    const double angle = (double)(position + t) * pow(d->theta, -2.0 * (double)i / (double)dim);
                    const double a = key[h + i], b = key[h + dim / 2 + i];
                    oracle[t * K + h + i] = bfloat16_bits((float)(a * cos(angle) - b * sin(angle)));
                    oracle[t * K + h + dim / 2 + i] = bfloat16_bits((float)(b * cos(angle) + a * sin(angle)));
                }
            }
        }
        dspark_build_context_kv(d, l, features, count, position, kv, kv + count * K);
        compare(&keys, oracle, kv, count * K), compare(&values, oracle + count * K, kv + count * K, count * K);
    }
    printf("context K/V      %s vs FP64 oracle, %zu tokens from %zu: keys rel. RMS %.2g (max %.2g), values %.2g (max %.2g)\n",
           d->packed ? "Q4" : "BF16", count, position, relative(&keys), keys.worst, relative(&values), values.worst);
    // A BF16 unit is 2^-8 of the value; a kernel that differs only in summation order moves a few results by one.
    check(relative(&keys) < 2e-3 && relative(&values) < 1e-3, "context K/V differ from the oracle");
    free(features), free(kv), free(oracle), free(mixed);
}

// body() in a child must fail with `message`; its own diagnostics stay out of the test's output.
static void rejects(const char *label, const char *message, void (*body)(void *), void *context)
{
    int ends[2], status;
    char text[1024];
    size_t n = 0;
    check(!pipe(ends), "test: pipe failed");
    fflush(NULL);
    const pid_t child = fork();
    check(child >= 0, "test: fork failed");
    if (!child) {
        dup2(ends[1], STDERR_FILENO), close(ends[0]), close(ends[1]);
        body(context);
        _exit(0);
    }
    close(ends[1]);
    for (ssize_t got; n < sizeof(text) - 1 && (got = read(ends[0], text + n, sizeof(text) - 1 - n)) > 0;) n += (size_t)got;
    text[n] = '\0';
    close(ends[0]);
    check(waitpid(child, &status, 0) == child, "test: waitpid failed");
    check(WIFEXITED(status) && WEXITSTATUS(status) == 1 && strstr(text, message), "%s: expected \"%s\", got status %d: %s",
          label, message, status, text);
}

struct paths { const char *directory, *file; };
static void open_sidecar(void *context)
{
    const struct paths *p = context;
    struct dspark_checkpoint d;
    dspark_checkpoint_open(&d, p->directory, p->file);
}
static void pack_sidecar(void *context)
{
    const struct paths *p = context;
    serial_apply = true;  // dispatch workers do not survive a fork
    draft_pack(p->directory, p->file, 4);
}

static void write_sidecar(const char *path, uint64_t length, const char *header, const uint8_t *payload, size_t bytes)
{
    FILE *f = fopen(path, "wb");
    const size_t n = strlen(header);
    check(f && fwrite(&length, 8, 1, f) == 1 && fwrite(header, 1, n, f) == n && fwrite(payload, 1, bytes, f) == bytes && !fclose(f),
          "test: cannot write %s", path);
}

// Every malformed Q4 sidecar stops at open, before a kernel can read past a tensor.
static void check_malformed(const char *directory, const char *sidecar)
{
    size_t size;
    char *raw = read_text(sidecar, &size), *path = path_join(directory, "bad.safetensors");
    uint64_t length;
    memcpy(&length, raw, 8);
    const uint8_t *payload = (const uint8_t *)raw + 8 + length;
    const size_t bytes = size - 8 - length;
    char *header = checked_malloc(length + 1);
    memcpy(header, raw + 8, length), header[length] = '\0';
    struct paths bad = {directory, path};
#define GATE "\"layers.0.mlp.gate_proj.weight.q4g64\":{\"dtype\":\"U8\",\"shape\":[1024,144]"
    const struct { const char *label, *from, *to; long extra; const char *message; } cases[] = {
        {"truncated payload", "", "", -1, "data outside the file"},
        {"trailing payload", "", "", 4, "unclaimed bytes"},
        {"offset past the file", "\"data_offsets\":[0,32]", "\"data_offsets\":[0,9007199254740992]", 0, "data outside the file"},
        {"reversed offsets", "\"data_offsets\":[0,32]", "\"data_offsets\":[32,0]", 0, "data outside the file"},
        {"overflowing shape", GATE, "\"layers.0.mlp.gate_proj.weight.q4g64\":{\"dtype\":\"U8\",\"shape\":[9223372036854775808,144]", 0,
         "shape size overflow"},
        {"shape and size differ", GATE, "\"layers.0.mlp.gate_proj.weight.q4g64\":{\"dtype\":\"U8\",\"shape\":[1024,143]", 0,
         "size does not match shape"},
        {"wrong group width", GATE, "\"layers.0.mlp.gate_proj.weight.q4g64\":{\"dtype\":\"U8\",\"shape\":[144,1024]", 0,
         "wrong packed shape"},
        {"wrong dtype", GATE, "\"layers.0.mlp.gate_proj.weight.q4g64\":{\"dtype\":\"I8\",\"shape\":[1024,144]", 0, "wrong packed shape"},
        {"missing tensor", "layers.1.self_attn.q_proj.weight.q4g64", "layers.1.self_attn.q_proj.weight.q4g32", 0, "wrong packed shape"},
        {"duplicate tensor", "layers.0.mlp.up_proj.weight.q4g64", "layers.0.mlp.gate_proj.weight.q4g64", 0, "duplicate tensor"},
        {"unknown tensor", "{\"fuse_weight\"", "{\"extra\":{\"dtype\":\"U8\",\"shape\":[0],\"data_offsets\":[0,0]},\"fuse_weight\"", 0,
         "expected 54 tensors, got 55"},
    };
#undef GATE
    const size_t count = sizeof(cases) / sizeof(*cases);
    uint8_t *longer = calloc(1, bytes + 8);
    check(longer, "out of memory");
    memcpy(longer, payload, bytes);
    for (size_t i = 0; i < count; ++i) {
        const char *at = strstr(header, cases[i].from);
        check(at, "test: %s: nothing to replace", cases[i].label);
        char *changed = checked_malloc(length + strlen(cases[i].to) + 2);
        sprintf(changed, "%.*s%s%s", (int)(at - header), header, cases[i].to, at + strlen(cases[i].from));
        if (strlen(changed) % 2) strcat(changed, " ");  // the tensors' alignment is not under test
        write_sidecar(path, strlen(changed), changed, longer, (size_t)((long)bytes + cases[i].extra));
        rejects(cases[i].label, cases[i].message, open_sidecar, &bad);
        free(changed);
    }
    // One tensor's range moved onto its neighbour's, the sizes still adding up.
    const char *names[] = {"\"layers.0.mlp.gate_proj.weight.q4g64\"", "\"layers.0.mlp.up_proj.weight.q4g64\""};
    char *range[2];
    for (int i = 0; i < 2; ++i) range[i] = strstr(strstr(header, names[i]), "\"data_offsets\":[") + 16;
    const size_t digits = strcspn(range[0], "]");
    check(digits == strcspn(range[1], "]"), "test: the ranges differ in length");
    memcpy(range[1], range[0], digits);
    write_sidecar(path, length, header, payload, bytes);
    rejects("overlapping tensors", "overlaps", open_sidecar, &bad);
    write_sidecar(path, UINT64_MAX, header, payload, bytes);
    rejects("overflowing header length", "past the end", open_sidecar, &bad);
    write_sidecar(path, length, "", payload, 100);
    rejects("truncated header", "past the end", open_sidecar, &bad);
    check(!truncate(path, 5), "test: truncate failed");
    rejects("truncated length", "too short", open_sidecar, &bad);
    unlink(path);
    printf("malformed Q4     %zu sidecars rejected at open\n", count + 4);
    free(longer), free(header), free(path), free(raw);
}

// A pack that fails leaves neither its output nor a partial file, and never touches an existing one.
static void check_failed_pack(const char *source, const char *packed, const char *sidecar)
{
    struct stat before, after;
    check(!stat(sidecar, &before), "test: missing pack");
    rejects("existing output", "must not exist", pack_sidecar, &(struct paths){source, sidecar});
    check(!stat(sidecar, &after) && before.st_ino == after.st_ino && before.st_size == after.st_size, "a refused pack changed its output");

    char *weights = path_join(source, "mtp.safetensors"), *output = path_join(packed, "failed.safetensors");
    FILE *f = fopen(weights, "r+b");
    uint16_t last, nan = 0x7fc0;  // in the last tensor, once the file is mostly written
    check(f && !fseek(f, -2, SEEK_END) && fread(&last, 2, 1, f) == 1 && !fseek(f, -2, SEEK_END) && fwrite(&nan, 2, 1, f) == 1 && !fflush(f),
          "test: cannot change %s", weights);
    rejects("non-finite weight", "non-finite value", pack_sidecar, &(struct paths){source, output});
    check(!fseek(f, -2, SEEK_END) && fwrite(&last, 2, 1, f) == 1 && !fclose(f), "test: cannot restore %s", weights);
    DIR *directory = opendir(packed);
    check(directory, "test: opendir failed");
    for (const struct dirent *e; (e = readdir(directory));)
        check(!strstr(e->d_name, "failed") && !strstr(e->d_name, ".part."), "a failed pack left %s", e->d_name);
    closedir(directory);
    puts("failed pack      no output and no partial file left");
    free(weights), free(output);
}

int main(int argc, char **argv)
{
    check(argc <= 2, "usage: test_dspark_q4 [DIR]");
    char root[] = "build/dspark-q4.XXXXXX";
    check(mkdtemp(root), "test: cannot create a directory under build/");
    temp_dir_remove_on_signal(root);
    const char *source = argc == 2 ? argv[1] : root;
    char *packed = path_join(root, "q4"), *sidecar = path_join(packed, "mtp.safetensors");
    if (argc == 1) write_synthetic(root);
    check(mkdir(packed, 0700) == 0, "test: mkdir failed");
    char *from = path_join(source, "config.json"), *to = path_join(packed, "config.json");
    size_t size;
    char *config = read_text(from, &size);
    FILE *f = fopen(to, "w");
    check(f && fwrite(config, 1, size, f) == size && fclose(f) == 0, "test: cannot copy config.json");
    double start = seconds();
    draft_pack(source, sidecar, 4);
    printf("packed in %.2f s\n", seconds() - start);

    struct dspark_checkpoint bf16, q4;
    dspark_checkpoint_open(&bf16, source, NULL);
    dspark_checkpoint_open(&q4, packed, NULL);
    check(!bf16.packed && q4.packed, "test: wrong sidecar formats");
    const double ratio = (double)bf16.sidecar_bytes / (double)q4.sidecar_bytes;
    printf("sidecar          BF16 %zu bytes, Q4 %zu bytes (%.2fx smaller)\n", bf16.sidecar_bytes, q4.sidecar_bytes, ratio);
    check(ratio > 3, "test: compression ratio %.2f", ratio);
    check_matrix(&bf16, &q4);
    const uint64_t before = seed;  // the agreement counts below are for one fixed sequence
    // 130 tokens cross two of the kernel's 64-token blocks.
    check_context(&bf16, argc == 2 ? 2 : 130, 37), check_context(&q4, argc == 2 ? 2 : 130, 37);
    seed = before;
    if (argc == 1) check_malformed(packed, sidecar), check_failed_pack(root, packed, sidecar);

    const size_t w = bf16.width, v = bf16.vocab, r = bf16.rank, B = bf16.block, steps = B - 1, history = argc == 2 ? 512 : 100;
    const size_t trials = argc == 2 ? 12 : 200, scalar_trials = argc == 2 ? 3 : 20;
    uint16_t *readout = random_words(v * w, 0, 3 / sqrtf((float)w)), *fold[2];
    const struct dspark_checkpoint *model[] = {&bf16, &q4};
    for (int i = 0; i < 2; ++i) {
        fold[i] = checked_malloc(v * (r + 1) * sizeof(uint16_t));
        dspark_fold_readout(model[i], readout, fold[i], fold[i] + v * r);
    }
    check(!memcmp(fold[0], fold[1], v * (r + 1) * sizeof(uint16_t)), "test: the folded readout must not change");
    struct error fast_error = {0}, q4_error = {0};
    size_t same = 0, first = 0, chain = 0;
    double *ms = checked_malloc(3 * trials * sizeof(*ms));
    for (size_t i = 0; i < trials; ++i) {
        uint16_t *features = random_words(history * bf16.taps * w, 0, 1), *anchor = random_words(w, 0, 1);
        const uint32_t token = (uint32_t)(i * 7919 % v);
        struct proposal a = propose(&bf16, FAST, readout, fold[0], features, anchor, history, token);
        struct proposal b = propose(&q4, FAST, readout, fold[1], features, anchor, history, token);
        ms[trials + i] = a.ms, ms[2 * trials + i] = b.ms;
        if (i < scalar_trials) {
            struct proposal s = propose(&bf16, SCALAR, readout, fold[0], features, anchor, history, token);
            compare(&fast_error, s.hidden, a.hidden, B * w);
            for (size_t t = 0; t < steps; ++t) same += s.token[t] == a.token[t];
            ms[i] = s.ms;
            free(s.hidden);
        }
        compare(&q4_error, a.hidden, b.hidden, B * w);
        first += a.token[0] == b.token[0];
        for (size_t t = 0; t < steps; ++t) chain += a.token[t] == b.token[t];
        free(a.hidden), free(b.hidden), free(features), free(anchor);
    }
    const double scalar_ms = median(ms, scalar_trials), bf16_ms = median(ms + trials, trials), q4_ms = median(ms + 2 * trials, trials);
    printf("draft states     fast BF16 vs scalar: max abs %.3g, rel. RMS %.2g | Q4 vs BF16: max abs %.3g (peak %.3g), rel. RMS %.4f\n",
           fast_error.worst, relative(&fast_error), q4_error.worst, q4_error.peak, relative(&q4_error));
    printf("top-1            fast BF16 vs scalar %zu/%zu | Q4 vs BF16: first token %zu/%zu, whole chain %zu/%zu\n", same,
           scalar_trials * steps, first, trials, chain, trials * steps);
    printf("proposal         %zu tokens, history %zu, median ms: scalar BF16 %.2f, fast BF16 %.2f (%.0fx), Q4 %.2f (%.0fx)\n", steps,
           history, scalar_ms, bf16_ms, scalar_ms / bf16_ms, q4_ms, scalar_ms / q4_ms);
    check(relative(&fast_error) < 0.01, "fast BF16 draft states differ from the scalar reference");
    if (argc == 1) check(same * 100 >= scalar_trials * steps * 99 && relative(&q4_error) < 0.3 && first * 2 > trials, "agreement too low");

    free(ms), free(fold[0]), free(fold[1]), free(readout), free(config);
    dspark_checkpoint_close(&bf16), dspark_checkpoint_close(&q4);
    unlink(sidecar), unlink(to), rmdir(packed);
    if (argc == 1) {
        char *a = path_join(root, "mtp.safetensors"), *b = path_join(root, "config.json");
        unlink(a), unlink(b), free(a), free(b);
    }
    check(rmdir(root) == 0, "test: temporary files left in %s", root);
    temp_dir_forget(root);
    free(from), free(to), free(packed), free(sidecar);
    puts("test_dspark_q4: ok");
    return 0;
}
