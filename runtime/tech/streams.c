// Streams residual (technology streams): the carry is MODEL_STREAMS copies of the width per token, [T][streams][width],
// every stream starting as the embedding. A read mixes the streams by sigmoid(logit) and RMSNorms the mix with its
// weight; a write scales stream j by 1 - forget sigmoid(-retention_j) and adds 2 sigmoid(write_j) y. The arithmetic of
// src/reference/interpret.c (interpret_stream_read/write) in that order; the norm is rms_row (norm.c). Included by native.c.

struct stream_c { unsigned streams; float eps, forget; };  // the vectors: stream_read_w, stream_write_w (native.c)

static float sigmoid_f32(float x) { return 1 / (1 + expf(-x)); }

// Every pass is per token, so token ranges of it in the pool give the bits of one loop (span_run), as the hyper carry's.
struct stream_pass {
    const float *weight, *keep, *norm, *in;  // weight: the read's mix or the write's gain, per stream
    float *S, *out, eps;
    unsigned streams;
};

static void stream_run(void (*run)(void *, unsigned, unsigned), struct stream_pass pass, unsigned T)
{
    const struct kscope outer = kscope_set(K_BLOCK_RESIDUAL, 0);
    span_run(run, &pass, T, SPREAD_TOKENS);
    kscope = outer;
}

static void stream_begin_span(void *context, unsigned first, unsigned last)
{
    const struct stream_pass *c = context;
    for (size_t t = first; t < last; ++t)
        for (unsigned j = 0; j < c->streams; ++j)
            memcpy(c->S + (t * c->streams + j) * MODEL_WIDTH, c->in + t * MODEL_WIDTH, sizeof(row_t));
}

static float *streams_begin(const row_t *embedded, unsigned T)
{
    static struct scratch carry;
    const size_t row = (size_t)MODEL_STREAMS * MODEL_WIDTH * sizeof(float);
    float *S = scratch_workspace(&carry, T * row, BLOCK * row);
    stream_run(stream_begin_span, (struct stream_pass){.in = embedded[0], .S = S, .streams = MODEL_STREAMS}, T);
    return S;
}

static void stream_read_span(void *context, unsigned first, unsigned last)
{
    const struct stream_pass *c = context;
    for (size_t t = first; t < last; ++t) {
        const float *s = c->S + t * c->streams * MODEL_WIDTH;
        float *y = c->out + t * MODEL_WIDTH;
        for (unsigned i = 0; i < MODEL_WIDTH; i += 4) {
            float32x4_t sum = vdupq_n_f32(0);
            for (unsigned j = 0; j < c->streams; ++j) sum = vfmaq_n_f32(sum, vld1q_f32(s + (size_t)j * MODEL_WIDTH + i), c->weight[j]);
            vst1q_f32(y + i, sum);
        }
        rms_row(y, MODEL_WIDTH, c->eps, c->norm, y);
    }
}

// Rows [first, first + T) of the carry into out[0..T).
static void stream_read(const struct stream_c *c, const struct stream_read_w *w, float *S, unsigned first, unsigned T,
                        row_t *out)
{
    const float *logit = vector_f32(w->logit);
    float weight[MODEL_STREAMS];
    for (unsigned j = 0; j < c->streams; ++j) weight[j] = sigmoid_f32(logit[j]);
    stream_run(stream_read_span, (struct stream_pass){.weight = weight, .norm = vector_f32(w->norm), .out = out[0], .eps = c->eps,
                                                      .S = S + (size_t)first * c->streams * MODEL_WIDTH, .streams = c->streams}, T);
}

static void stream_write_span(void *context, unsigned first, unsigned last)
{
    const struct stream_pass *c = context;
    for (size_t t = first; t < last; ++t)
        for (unsigned j = 0; j < c->streams; ++j) {
            float *s = c->S + (t * c->streams + j) * MODEL_WIDTH;
            const float *y = c->in + t * MODEL_WIDTH;
            for (unsigned i = 0; i < MODEL_WIDTH; i += 4)
                vst1q_f32(s + i, vfmaq_n_f32(vmulq_n_f32(vld1q_f32(s + i), c->keep[j]), vld1q_f32(y + i), c->weight[j]));
        }
}

static void stream_write(const struct stream_c *c, const struct stream_write_w *w, float *S, const row_t *y, unsigned T)
{
    const float *write = vector_f32(w->logit), *retention = vector_f32(w->retention);
    float keep[MODEL_STREAMS], gain[MODEL_STREAMS];
    for (unsigned j = 0; j < c->streams; ++j) keep[j] = 1 - c->forget * sigmoid_f32(-retention[j]), gain[j] = 2 * sigmoid_f32(write[j]);
    stream_run(stream_write_span, (struct stream_pass){.weight = gain, .keep = keep, .in = y[0], .S = S, .streams = c->streams}, T);
}
