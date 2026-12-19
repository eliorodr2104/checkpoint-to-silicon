// Streams residual (technology streams): the carry is MODEL_STREAMS copies of the width per token, [T][streams][width],
// every stream starting as the embedding. A read mixes the streams by sigmoid(logit) and RMSNorms the mix with its
// weight; a write scales stream j by 1 - forget sigmoid(-retention_j) and adds 2 sigmoid(write_j) y. The arithmetic of
// src/reference/interpret.c (interpret_stream_read/write) in that order; the norm is rms_row (norm.c). Included by native.c.

struct stream_c { unsigned streams; float eps, forget; };  // the vectors: stream_read_w, stream_write_w (native.c)

static float sigmoid_f32(float x) { return 1 / (1 + expf(-x)); }

static float *streams_begin(const row_t *embedded, unsigned T)
{
    static struct scratch carry;
    const size_t row = (size_t)MODEL_STREAMS * MODEL_WIDTH * sizeof(float);
    float *S = scratch_workspace(&carry, T * row, BLOCK * row);
    for (unsigned t = 0; t < T; ++t)
        for (unsigned j = 0; j < MODEL_STREAMS; ++j) memcpy(S + ((size_t)t * MODEL_STREAMS + j) * MODEL_WIDTH, embedded[t], sizeof(row_t));
    return S;
}

// Rows [first, first + T) of the carry into out[0..T).
static void stream_read(const struct stream_c *c, const struct stream_read_w *w, const float *S, unsigned first, unsigned T,
                        row_t *out)
{
    const float *logit = vector_f32(w->logit), *norm = vector_f32(w->norm);
    float weight[MODEL_STREAMS];
    for (unsigned j = 0; j < c->streams; ++j) weight[j] = sigmoid_f32(logit[j]);
    for (unsigned t = 0; t < T; ++t) {
        const float *s = S + (size_t)(first + t) * c->streams * MODEL_WIDTH;
        float *y = out[t];
        for (unsigned i = 0; i < MODEL_WIDTH; i += 4) {
            float32x4_t sum = vdupq_n_f32(0);
            for (unsigned j = 0; j < c->streams; ++j) sum = vfmaq_n_f32(sum, vld1q_f32(s + (size_t)j * MODEL_WIDTH + i), weight[j]);
            vst1q_f32(y + i, sum);
        }
        rms_row(y, MODEL_WIDTH, c->eps, norm, y);
    }
}

static void stream_write(const struct stream_c *c, const struct stream_write_w *w, float *S, const row_t *y, unsigned T)
{
    const float *write = vector_f32(w->logit), *retention = vector_f32(w->retention);
    float keep[MODEL_STREAMS], gain[MODEL_STREAMS];
    for (unsigned j = 0; j < c->streams; ++j) keep[j] = 1 - c->forget * sigmoid_f32(-retention[j]), gain[j] = 2 * sigmoid_f32(write[j]);
    for (unsigned t = 0; t < T; ++t)
        for (unsigned j = 0; j < c->streams; ++j) {
            float *s = S + ((size_t)t * c->streams + j) * MODEL_WIDTH;
            for (unsigned i = 0; i < MODEL_WIDTH; i += 4)
                vst1q_f32(s + i, vfmaq_n_f32(vmulq_n_f32(vld1q_f32(s + i), keep[j]), vld1q_f32(y[t] + i), gain[j]));
        }
}
