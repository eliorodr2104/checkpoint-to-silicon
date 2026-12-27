// DSpark speculative generation. Included before forward.h so the generated driver can capture a visit's input.
#if MODEL_DSPARK
#include "../../src/common/util.h"
#undef check
#include "../../src/frontend/dspark.h"
#include "../../src/reference/dspark_block.h"
#include "../../src/reference/dspark_head.h"

struct mtp_layer_cache { uint16_t *keys, *values; unsigned slots; bool ring; };
static struct {
    struct dspark_checkpoint draft;
    const uint16_t *readout;
    uint16_t *fold, *bias, *features, *last, *hidden;
    struct mtp_layer_cache *cache;
    struct dspark_context_kv *past;
    bool *keep;
    bool reported_missing, trial;
    double context_ms;
    size_t weight_bytes, fold_bytes, meta_bytes, kv_bytes, feature_bytes, keep_bytes;
    size_t kv_width;
    unsigned capacity, committed, next_tap, pending;
} mtp;

static void dspark_anchor(unsigned id, row_t *x);  // the generated target's embedding and prologue norm

static size_t mtp_sum(size_t a, size_t b)
{
    size_t result;
    check(!__builtin_add_overflow(a, b, &result), "DSpark: workspace size overflow");
    return result;
}

static size_t mtp_product(size_t a, size_t b)
{
    size_t result;
    check(!__builtin_mul_overflow(a, b, &result), "DSpark: workspace size overflow");
    return result;
}

static bool mtp_wanted(const char *directory)
{
    if (mtp.readout) return true;
    char *path = path_join(directory, "mtp.safetensors");
    const bool exists = access(path, R_OK) == 0;
    if (!exists) {
        check(errno == ENOENT, "DSpark: cannot read mtp.safetensors");
        if (!mtp.reported_missing) fprintf(stderr, "DSpark: %s is absent; using prompt lookup drafts\n", path);
    }
    mtp.reported_missing = !exists;
    free(path);
    return exists;
}

static void mtp_open(const char *directory)
{
    if (mtp.readout) return;
    // The draft kernels run on dispatch workers, whose one cap is MODELC_THREADS. It is read at the first product, below.
    if (SETTING("THREADS")) {
        number(SETTING("THREADS"), POOL_MAX, "invalid MODEL_THREADS");
        check(!setenv("MODELC_THREADS", SETTING("THREADS"), 1), "DSpark: cannot cap the draft threads");
    }
    struct dspark_checkpoint *d = &mtp.draft;
    dspark_checkpoint_open(d, directory, NULL);
    check(d->width == MODEL_WIDTH && d->vocab == MODEL_VOCAB && d->padded_vocab == MODEL_DSPARK_PADDED
              && d->cap == MODEL_DSPARK_CAP && d->taps == MODEL_DSPARK_TAPS && d->block == MODEL_DSPARK_BLOCK
              && d->context == MODEL_DSPARK_CONTEXT
              && !memcmp(d->visit, model_dspark_visits, sizeof(model_dspark_visits)),
          "DSpark: incompatible target width, vocabulary, softcap or visit sequence");
    mtp.readout = dspark_checkpoint_head(d, directory, MODEL_DSPARK_HEAD);
    mtp.weight_bytes = mtp_sum(d->sidecar_bytes, d->head_bytes);
    memory_charge(mtp.weight_bytes);
    mtp.fold_bytes = mtp_product(mtp_product(d->vocab, (size_t)d->rank + 1), sizeof(*mtp.fold));
    mtp.fold = temporary_workspace(mtp.fold_bytes);
    check(mtp.fold, "DSpark: cannot allocate folded readout");
    mtp.bias = mtp.fold + (size_t)d->vocab * d->rank;
    const size_t fold_work = dspark_fold_workspace(d);
    memory_charge(fold_work);
    dspark_fold_readout(d, mtp.readout, mtp.fold, mtp.bias);
    memory_uncharge(fold_work);
    if (MODEL_READOUT < MODEL_VOCAB) {
        mtp.keep_bytes = (size_t)MODEL_VOCAB * sizeof(*mtp.keep);
        mtp.keep = temporary_workspace(mtp.keep_bytes);
        check(mtp.keep, "DSpark: cannot allocate readout mask");
        for (unsigned id = 0; id < MODEL_VOCAB; ++id) mtp.keep[id] = row_of(id) < MODEL_READOUT;
    }
    mtp.kv_width = mtp_product(d->kv_heads, d->head_dim);
    if (SETTING("VERBOSE"))
        fprintf(stderr, "DSpark: %zu bytes of %s draft weights, %zu bytes of BF16 readout, %zu bytes of folded correction\n",
                d->sidecar_bytes, d->packed ? "Q4" : "BF16", d->head_bytes, mtp.fold_bytes);
}

static void mtp_request_begin(const char *directory, unsigned format, unsigned capacity)
{
    check(format == KV_FP16, "MODEL_MTP_DIR: DSpark target verification requires MODEL_KV=0");
    mtp_open(directory);
    mtp.context_ms = 0;
    const struct dspark_checkpoint *d = &mtp.draft;
    check(capacity && !mtp.capacity, "DSpark: invalid or already active draft request");
    if (capacity > d->context) capacity = d->context;
    const size_t stage = mtp_product(mtp_product(BLOCK + 1, d->taps), MODEL_WIDTH);
    mtp.feature_bytes = mtp_product(mtp_sum(stage, mtp_product(d->block, MODEL_WIDTH)), sizeof(*mtp.features));
    mtp.features = temporary_workspace(mtp.feature_bytes);
    check(mtp.features, "DSpark: cannot allocate feature workspace");
    mtp.last = mtp.features + (size_t)BLOCK * d->taps * MODEL_WIDTH;
    mtp.hidden = mtp.features + stage;
    mtp.meta_bytes = d->layers * sizeof(*mtp.cache);
    mtp.cache = temporary_workspace(mtp.meta_bytes);
    mtp.past = temporary_workspace(d->layers * sizeof(*mtp.past));
    check(mtp.cache && mtp.past, "DSpark: cannot allocate context metadata");
    size_t words = 0;
    for (unsigned l = 0; l < d->layers; ++l) {
        const unsigned window = d->layer[l].context_window;
        struct mtp_layer_cache *c = mtp.cache + l;
        c->ring = window && window < capacity;
        c->slots = c->ring ? window : capacity;
        words = mtp_sum(words, mtp_product((size_t)c->slots * (c->ring ? 4 : 2), mtp.kv_width));
    }
    mtp.kv_bytes = mtp_product(words, sizeof(uint16_t));
    uint16_t *space = temporary_workspace(mtp.kv_bytes);
    check(space, "DSpark: cannot allocate context K/V");
    for (unsigned l = 0; l < d->layers; ++l) {
        struct mtp_layer_cache *c = mtp.cache + l;
        const size_t span = (size_t)c->slots * (c->ring ? 2 : 1) * mtp.kv_width;
        c->keys = space, c->values = space + span, space += 2 * span;
    }
    mtp.capacity = capacity;
    if (SETTING("VERBOSE")) fprintf(stderr, "DSpark: %zu bytes of request context K/V\n", mtp.kv_bytes);
}

static bool mtp_capture_active(void) { return mtp.capacity != 0; }

static void mtp_capture_visit(unsigned visit, const row_t *rows, unsigned T)
{
    const struct dspark_checkpoint *d = &mtp.draft;
    if (mtp.next_tap == d->taps || d->visit[mtp.next_tap] != visit) return;
    for (unsigned t = 0; t < T; ++t) {
        uint16_t *out = mtp.features + ((size_t)t * d->taps + mtp.next_tap) * MODEL_WIDTH;
        for (unsigned c = 0; c < MODEL_WIDTH; ++c) out[c] = bfloat16_bits(rows[t][c]);
    }
    ++mtp.next_tap;
}

static void mtp_commit(unsigned position, unsigned count)
{
    const double started = milliseconds();
    const struct dspark_checkpoint *d = &mtp.draft;
    const size_t stride = (size_t)d->taps * MODEL_WIDTH, K = mtp.kv_width;
    check(position == mtp.committed && position < mtp.capacity && count && count <= mtp.pending && count <= mtp.capacity - position,
          "DSpark: invalid target tap commit");
    const size_t context_work = dspark_context_workspace(d, count);
    memory_charge(context_work);
    for (unsigned l = 0; l < d->layers; ++l) {
        const struct mtp_layer_cache *c = mtp.cache + l;
        for (unsigned t = 0; t < count;) {
            const unsigned at = c->ring ? (position + t) % c->slots : position + t;
            const unsigned n = count - t < c->slots - at ? count - t : c->slots - at;
            uint16_t *key = c->keys + (size_t)at * K, *value = c->values + (size_t)at * K;
            dspark_build_context_kv(d, l, mtp.features + (size_t)t * stride, n, position + t, key, value);
            if (c->ring) {  // the mirror exposes a contiguous suffix even when it crosses the ring wrap
                memcpy(key + (size_t)c->slots * K, key, (size_t)n * K * sizeof(*key));
                memcpy(value + (size_t)c->slots * K, value, (size_t)n * K * sizeof(*value));
            }
            t += n;
        }
    }
    memory_uncharge(context_work);
    memcpy(mtp.last, mtp.features + (size_t)(count - 1) * stride, stride * sizeof(*mtp.last));
    mtp.committed += count;
    mtp.pending = 0;
    mtp.context_ms += milliseconds() - started;
}

static void mtp_capture_finish(unsigned position, unsigned T)
{
    check(mtp.next_tap == mtp.draft.taps && !mtp.pending, "DSpark: incomplete target visit capture");
    mtp.next_tap = 0;
    mtp.pending = T;
    if (!mtp.trial) mtp_commit(position, T);
}

static unsigned mtp_depth(unsigned position, unsigned most)
{
    if (position >= MODEL_DSPARK_CONTEXT || MODEL_DSPARK_BLOCK > MODEL_DSPARK_CONTEXT - position) return 0;
    if (most >= MODEL_DSPARK_BLOCK) most = MODEL_DSPARK_BLOCK - 1;
    if (most > MODEL_RESTART_MARGIN) most = MODEL_RESTART_MARGIN;
#if SME_PREFILL
    // Keep verification on the same side of the CPU kernel's arithmetic transition as a one-token step.
    if (use_sme && sme_tokens > 1 && most + 1 >= sme_tokens) most = sme_tokens - 2;
#endif
    return most;
}

static void mtp_propose(unsigned anchor, unsigned position, unsigned most, unsigned *out)
{
    const struct dspark_checkpoint *d = &mtp.draft;
    const size_t K = mtp.kv_width;
    check(position && position == mtp.committed && !mtp.pending, "DSpark: target context is not committed");
    for (unsigned l = 0; l < d->layers; ++l) {
        const struct mtp_layer_cache *c = mtp.cache + l;
        const unsigned n = position < c->slots ? position : c->slots;
        const size_t start = c->ring ? (position - n) % c->slots : 0;
        mtp.past[l] = (struct dspark_context_kv){c->keys + start * K, c->values + start * K, n};
    }
    row_t input;
    uint16_t embedded[MODEL_WIDTH];
    dspark_anchor(anchor, &input);
    for (unsigned c = 0; c < MODEL_WIDTH; ++c) embedded[c] = bfloat16_bits(input[c]);
    const size_t W = d->width, D = d->head_dim, B = d->block, Q = (size_t)d->heads * D;
    const size_t linear_max = MAX_2(dspark_linear_workspace(B, d->hidden, W), dspark_linear_workspace(B, W, d->hidden));
    const size_t block_work = (MAX_2(W, D) + (B + 1) * D + position + B) * sizeof(float)
                            + (B * (W + Q + 2 * K) + 2 * d->hidden + Q) * sizeof(uint16_t) + linear_max;
    const size_t head_work = dspark_suggest_workspace(d, most), work = MAX_2(block_work, head_work);
    memory_charge(work);
    dspark_block_forward(d, embedded, position, mtp.past, mtp.hidden);
    dspark_suggest(d, mtp.readout, mtp.fold, mtp.bias, mtp.hidden, mtp.last, anchor, mtp.keep, most, out);
    memory_uncharge(work);
}

static void mtp_request_end(void)
{
    if (!mtp.capacity) return;
    temporary_workspace_free(mtp.cache[0].keys, mtp.kv_bytes);
    temporary_workspace_free(mtp.past, mtp.draft.layers * sizeof(*mtp.past));
    temporary_workspace_free(mtp.cache, mtp.meta_bytes);
    temporary_workspace_free(mtp.features, mtp.feature_bytes);
    mtp.capacity = mtp.committed = mtp.next_tap = mtp.pending = 0;
    mtp.trial = false;
}

static void mtp_close(void)
{
    if (!mtp.readout) return;
    temporary_workspace_free(mtp.fold, mtp.fold_bytes);
    temporary_workspace_free(mtp.keep, mtp.keep_bytes);
    memory_uncharge(mtp.weight_bytes);
    dspark_checkpoint_close(&mtp.draft);
    mtp.readout = NULL;
    mtp.fold = mtp.bias = NULL;
    mtp.keep = NULL;
    mtp.weight_bytes = mtp.fold_bytes = mtp.keep_bytes = 0;
}
#else
static bool mtp_capture_active(void) { return false; }
#endif
