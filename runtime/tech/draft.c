// Speculative drafts from the checkpoint's own multi-token-prediction head ("model.draft", written by `c2si draft-pack`).
// The head is one more full-attention layer: from the main model's last hidden streams H(t) and the embedding of the token
// that follows (x(t+1)) it predicts x(t+2). Every main pass leaves the final streams of its rows in a ring (hyper_write's
// hook below); a draft step fuses stream and embedding (fc_hidden, fc_embedding), runs the layer with its own K/V of the
// last MODEL_MTP_WINDOW positions and its own MoE, and reads out through the main head. Deeper drafts feed the head's own
// output streams and the token it just drafted. Plain FP32 NEON on the main thread and the BF16 pool; the head's experts
// are int4 groups of 32 read from the mapped file. Included by native.c after the generated forward.

#if defined(MODEL_RUN) && MODEL_DELTANET_STATES && MODEL_HYPER_STREAMS && !MODEL_RING_STATES && MODEL_CONV_FLOATS == 1

enum { DRAFT_RING = 512, DRAFT_CHUNK = 32 };

static struct draft_engine {
    bool open, failed;
    const unsigned char *map;
    size_t size;
    unsigned W, S, rank, heads, kvh, D, rot, E, top, F, SF, bits, window;
    float eps, freq[64];
    struct hyper_p ph[3];  // attention mixer, MLP mixer, final merge
    const uint16_t *fc_e, *fc_h, *mix_down, *mix_up, *h_down[2], *h_up[2], *h_inj[2], *q, *k, *v, *o, *router, *sg, *su, *sd, *seg;
    const float *n_e, *n_h, *mix_norm, *h_norm[2], *qn, *kn;
    const unsigned char *ex[3];
    size_t ex_each[3];
    float *ring, *K, *V, *H, *Hn, *Hc, *e, *en, *fe, *x, *inj, *qg, *mixed, *y, *y2, *logits, *scores;
    unsigned pos, T, writes, ring_end, kv_end;
    unsigned long steps, proposed, commit_rows;
    double ms, phase[10];  // fuse, attention mixer + K/V, attention, MoE, readout, commit
} dr;

static void draft_block(unsigned position, unsigned T)
{
    if (!dr.open) return;
    if (!position) dr.kv_end = 0;
    dr.pos = position, dr.T = T, dr.writes = 0;
}

// The last hyper_write of a block pass leaves every row's final streams in H.
static void draft_written(const float *H, unsigned T)
{
    if (!dr.open || ++dr.writes != 2 * MODEL_LAYERS) return;
    const size_t C = (size_t)dr.S * dr.W;
    for (unsigned t = T > DRAFT_RING ? T - DRAFT_RING : 0; t < T; ++t)
        memcpy(dr.ring + (size_t)((dr.pos + t) % DRAFT_RING) * C, H + t * C, C * sizeof(float));
    dr.ring_end = dr.pos + T;
}

static const char *draft_text(const char *key)  // the value of "param key" in the header
{
    char needle[96];
    snprintf(needle, sizeof(needle), "\nparam %s ", key);
    const char *at = strstr((const char *)dr.map, needle);
    return at ? at + strlen(needle) : NULL;
}

static double draft_param(const char *key)
{
    const char *v = draft_text(key);
    check(v, "draft: the draft file lacks a parameter");
    return strtod(v, NULL);
}

static const unsigned char *draft_tensor(const char *name, const char *dtype, unsigned rows, unsigned cols, size_t *each)
{
    char needle[96];
    snprintf(needle, sizeof(needle), "\ntensor %s %s ", name, dtype);
    const char *at = strstr((const char *)dr.map, needle);
    check(at, "draft: the draft file lacks a tensor");
    unsigned long r, c, offset, bytes;
    check(sscanf(at + strlen(needle), "%lu %lu %lu %lu", &r, &c, &offset, &bytes) == 4 && offset + bytes <= dr.size,
          "draft: malformed tensor line");
    check(each ? r == (unsigned long)rows * dr.E && c == cols : r == rows && c == cols, "draft: unexpected tensor shape");
    if (each) *each = bytes / dr.E;
    return dr.map + offset;
}

#define DRAFT_B16(n, r, c) ((const uint16_t *)draft_tensor(n, "bf16", r, c, NULL))
#define DRAFT_F32(n, r) ((const float *)draft_tensor(n, "f32", r, 1, NULL))

static bool draft_open(void)
{
    if (dr.open || dr.failed) return dr.open;
    dr.failed = true;
    const char *setting = SETTING("MTP");
    char path[PATH_MAX + 16];
    uint32_t size = PATH_MAX;
    if (strcmp(setting, "1")) snprintf(path, sizeof(path), "%s", setting);
    else {
        check(_NSGetExecutablePath(path, &size) == 0 && strlen(path) + 8 <= sizeof(path), "cannot find the executable's path");
        strcat(path, ".draft");
    }
    const int fd = open(path, O_RDONLY);
    check(fd >= 0, "MODEL_MTP: cannot open the draft file (c2si draft-pack)");
    dr.size = (size_t)lseek(fd, 0, SEEK_END);
    void *map = mmap(NULL, dr.size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    check(map != MAP_FAILED && !strncmp(map, "c2si-draft-v1\n", 14), "MODEL_MTP: not a draft file");
    // The file page cache gives way to the main model's expert reads (the head's pages were evicted between steps): keep the
    // head in anonymous memory, charged against MODEL_MEMORY like any other resident state.
    void *copy = mmap(NULL, dr.size, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    check(copy != MAP_FAILED, "draft: cannot copy the file");
    memcpy(copy, map, dr.size);
    munmap(map, dr.size);
    map = copy;
    dr.map = map;
    dr.W = (unsigned)draft_param("width"), dr.S = (unsigned)draft_param("streams"), dr.eps = (float)draft_param("norm_eps");
    dr.bits = (unsigned)draft_param("expert_bits");
    check(dr.W == MODEL_WIDTH && dr.S == MODEL_HYPER_STREAMS && (unsigned)draft_param("vocab") == MODEL_VOCAB &&
              (dr.bits == 4 || dr.bits == 8),
          "MODEL_MTP: the draft file belongs to another model");
    dr.heads = (unsigned)draft_param("attn.heads"), dr.kvh = (unsigned)draft_param("attn.kv_heads");
    dr.D = (unsigned)draft_param("attn.head_dim"), dr.rot = (unsigned)draft_param("attn.rotary");
    check(!(unsigned)draft_param("attn.dense_limit") && dr.rot <= 64 && dr.D % 16 == 0 && dr.heads % dr.kvh == 0, "draft: unsupported attention");
    for (unsigned i = 0; i < dr.rot / 2; ++i) {
        char key[32];
        snprintf(key, sizeof(key), "attn.freq%u", i);
        dr.freq[i] = (float)draft_param(key);
    }
    dr.rank = (unsigned)draft_param("hyper.rank");
    dr.E = (unsigned)draft_param("mlp.experts"), dr.top = (unsigned)draft_param("mlp.top_k");
    dr.F = (unsigned)draft_param("mlp.hidden"), dr.SF = (unsigned)draft_param("mlp.shared_hidden");
    check(dr.top <= 8 && dr.S == 4, "draft: unsupported MoE");
    for (unsigned i = 0; i < 3; ++i)
        dr.ph[i] = (struct hyper_p){dr.S, dr.W, dr.rank, (float)draft_param(i == 0 ? "hyper.eps" : i == 1 ? "mlp_hyper.eps" : "hyper.eps")};
    const unsigned W = dr.W, C = dr.S * dr.W, Q = dr.heads * dr.D, KV = dr.kvh * dr.D;
    dr.fc_e = DRAFT_B16("fc_embedding", W, W), dr.fc_h = DRAFT_B16("fc_hidden", W, W);
    dr.n_e = DRAFT_F32("norm_embedding", W), dr.n_h = DRAFT_F32("norm_hidden", C);
    dr.mix_norm = DRAFT_F32("mix.norm", C), dr.mix_down = DRAFT_B16("mix.down", dr.rank, C), dr.mix_up = DRAFT_B16("mix.up", C, dr.rank);
    dr.h_norm[0] = DRAFT_F32("hyper.norm", C), dr.h_down[0] = DRAFT_B16("hyper.down", dr.rank, C);
    dr.h_up[0] = DRAFT_B16("hyper.up", C, dr.rank), dr.h_inj[0] = DRAFT_B16("hyper.inject", dr.S, C);
    dr.h_norm[1] = DRAFT_F32("mlp_hyper.norm", C), dr.h_down[1] = DRAFT_B16("mlp_hyper.down", dr.rank, C);
    dr.h_up[1] = DRAFT_B16("mlp_hyper.up", C, dr.rank), dr.h_inj[1] = DRAFT_B16("mlp_hyper.inject", dr.S, C);
    dr.q = DRAFT_B16("attn.q", 2 * Q, W), dr.k = DRAFT_B16("attn.k", KV, W), dr.v = DRAFT_B16("attn.v", KV, W);
    dr.o = DRAFT_B16("attn.o", W, Q), dr.qn = DRAFT_F32("attn.q_norm", dr.D), dr.kn = DRAFT_F32("attn.k_norm", dr.D);
    dr.router = DRAFT_B16("mlp.router", dr.E, W), dr.sg = DRAFT_B16("mlp.shared_gate", dr.SF, W);
    dr.su = DRAFT_B16("mlp.shared_up", dr.SF, W), dr.sd = DRAFT_B16("mlp.shared_down", W, dr.SF);
    dr.seg = DRAFT_B16("mlp.shared_expert_gate", 1, W);
    const char *dtype = dr.bits == 4 ? "q4g32" : "q8g32";
    dr.ex[0] = draft_tensor("mlp.gate", dtype, dr.F, W, &dr.ex_each[0]);
    dr.ex[1] = draft_tensor("mlp.up", dtype, dr.F, W, &dr.ex_each[1]);
    dr.ex[2] = draft_tensor("mlp.down", dtype, W, dr.F, &dr.ex_each[2]);
    const char *window = SETTING("MTP_WINDOW");
    dr.window = window ? number(window, DRAFT_RING - 16, "MODEL_MTP_WINDOW") : 256;
    check(dr.window >= 1, "MODEL_MTP_WINDOW must be positive");
    const size_t floats = (size_t)DRAFT_RING * C + 2 * (size_t)DRAFT_RING * KV + (size_t)DRAFT_CHUNK * (3 * C + 9 * W + 3 * Q) +
                          dr.E + 2 * 8 * dr.F + 8 * W + MODEL_READOUT + dr.heads * DRAFT_RING;
    float *mem = aligned_alloc(16384, (floats * sizeof(float) + 16383) & ~(size_t)16383);
    check(mem, "draft: out of memory");
    memset(mem, 0, floats * sizeof(float));
    dr.ring = mem, dr.K = dr.ring + (size_t)DRAFT_RING * C, dr.V = dr.K + (size_t)DRAFT_RING * KV;
    dr.H = dr.V + (size_t)DRAFT_RING * KV, dr.Hn = dr.H + (size_t)DRAFT_CHUNK * C, dr.Hc = dr.Hn + (size_t)DRAFT_CHUNK * C;
    dr.e = dr.Hc + (size_t)DRAFT_CHUNK * C, dr.en = dr.e + (size_t)DRAFT_CHUNK * W, dr.fe = dr.en + (size_t)DRAFT_CHUNK * W;
    dr.x = dr.fe + (size_t)DRAFT_CHUNK * W, dr.inj = dr.x + (size_t)DRAFT_CHUNK * W, dr.qg = dr.inj + (size_t)DRAFT_CHUNK * 4 * W;
    dr.mixed = dr.qg + (size_t)DRAFT_CHUNK * 2 * Q, dr.y = dr.mixed + (size_t)DRAFT_CHUNK * Q, dr.y2 = dr.y + (size_t)DRAFT_CHUNK * W;
    dr.logits = dr.y2 + dr.E + 2 * 8 * dr.F + 8 * W, dr.scores = dr.logits + MODEL_READOUT;
    memory_charge(dr.size + (size_t)floats * sizeof(float));
    dr.failed = false, dr.open = true;
    hyper_after_write = draft_written;
    return true;
}

// The hyper-connection read of T rows of streams with the head's own weights (hyper_read_rows with pointers).
static void draft_read(const struct hyper_p *p, const float *norm, const uint16_t *down, const uint16_t *up, const uint16_t *inject,
                       const float *H, unsigned T, float *x, float *inj)
{
    static struct scratch workspace;
    const unsigned C = p->streams * p->width;
    float *Hn = scratch_workspace(&workspace, (size_t)T * (2 * C + p->rank) * sizeof(float),
                                  (size_t)DRAFT_CHUNK * (2 * C + p->rank) * sizeof(float));
    float *mix = Hn + (size_t)T * C, *dn = mix + (size_t)T * C;
    hyper_norm(p, norm, H, T, Hn);
    struct bf16_job jobs[2] = {{down, Hn, dn, p->rank}, {inject, Hn, inj, p->streams}};
    bf16_neon(inject ? 2 : 1, jobs, C, T);
    hyper_mid(p, dn, T);
    const struct bf16_job upward = {up, dn, mix, C};
    bf16_neon(1, &upward, p->rank, T);
    hyper_read(p, Hn, mix, T, x, inj);
}

// Streams of the main model (or the head's own) and the tokens that follow them, fused: Hc = fc_hidden(norm H) + fc_embedding(norm e).
static void draft_fuse(unsigned T, const float *Hin, const unsigned *next)
{
    const unsigned W = dr.W, C = dr.S * dr.W;
    hyper_norm(&dr.ph[0], dr.n_h, Hin, T, dr.Hn);
    for (unsigned t = 0; t < T; ++t) {
        embed(next[t], dr.e + (size_t)t * W);
        tech_rms(dr.e + (size_t)t * W, W, dr.n_e, dr.eps, dr.en + (size_t)t * W);
    }
    const struct bf16_job rows = {dr.fc_h, dr.Hn, dr.Hc, W}, embedded = {dr.fc_e, dr.en, dr.fe, W};
    bf16_neon(1, &rows, W, T * dr.S);
    bf16_neon(1, &embedded, W, T);
    for (unsigned t = 0; t < T; ++t)
        for (unsigned s = 0; s < dr.S; ++s) {
            float *h = dr.Hc + ((size_t)t * dr.S + s) * W;
            for (unsigned i = 0; i < W; i += 4) vst1q_f32(h + i, vaddq_f32(vld1q_f32(h + i), vld1q_f32(dr.fe + (size_t)t * W + i)));
        }
    (void)C;
}

static void draft_rope(float *head, unsigned position)
{
    for (unsigned i = 0; i < dr.rot / 2; ++i) {
        const double angle = (double)position * dr.freq[i];
        const float c = (float)cos(angle), s = (float)sin(angle), a = head[i], b = head[i + dr.rot / 2];
        head[i] = a * c - b * s, head[i + dr.rot / 2] = b * c + a * s;
    }
}

// K and V of T rows (positions first..) from the attention mixer's read x, into their ring slots.
static void draft_store(unsigned T, unsigned first, const float *x)
{
    const unsigned W = dr.W, KV = dr.kvh * dr.D;
    float *k = dr.mixed, *v = dr.mixed + (size_t)DRAFT_CHUNK * KV;
    const struct bf16_job jobs[2] = {{dr.k, x, k, KV}, {dr.v, x, v, KV}};
    bf16_neon(2, jobs, W, T);
    for (unsigned t = 0; t < T; ++t) {
        float *slot_k = dr.K + (size_t)((first + t) % DRAFT_RING) * KV, *slot_v = dr.V + (size_t)((first + t) % DRAFT_RING) * KV;
        for (unsigned h = 0; h < dr.kvh; ++h) {
            float *head = slot_k + h * dr.D;
            tech_rms(k + (size_t)t * KV + h * dr.D, dr.D, dr.kn, dr.eps, head);
            draft_rope(head, first + t);
        }
        memcpy(slot_v, v + (size_t)t * KV, KV * sizeof(float));
    }
}

static inline float draft_sigmoid(float x) { return 1 / (1 + expf(-x)); }

// Attention of one row at `position` over the last window positions (K/V in the ring, the row's own already stored).
static void draft_attend(const float *x, unsigned position, float *out)
{
    const unsigned W = dr.W, D = dr.D, Q = dr.heads * D, KV = dr.kvh * D, group = dr.heads / dr.kvh;
    const struct bf16_job job = {dr.q, x, dr.qg, 2 * Q};
    bf16_neon(1, &job, W, 1);
    const unsigned first = position + 1 > dr.window ? position + 1 - dr.window : 0, n = position + 1 - first;
    const float scale = 1 / sqrtf((float)D);
    for (unsigned h = 0; h < dr.heads; ++h) {
        float *q = dr.qg + (size_t)h * 2 * D, *gate = q + D, *mixed = dr.mixed + (size_t)h * D, *s = dr.scores + (size_t)h * DRAFT_RING;
        tech_rms(q, D, dr.qn, dr.eps, q);
        draft_rope(q, position);
        const unsigned kv = h / group;
        float peak = -INFINITY;
        for (unsigned j = 0; j < n; ++j) {
            s[j] = tech_dot(q, dr.K + (size_t)((first + j) % DRAFT_RING) * KV + kv * D, D) * scale;
            peak = fmaxf(peak, s[j]);
        }
        float sum = 0;
        for (unsigned j = 0; j < n; ++j) sum += s[j] = expf(s[j] - peak);
        memset(mixed, 0, D * sizeof(float));
        for (unsigned j = 0; j < n; ++j) {
            const float w = s[j] / sum, *v = dr.V + (size_t)((first + j) % DRAFT_RING) * KV + kv * D;
            for (unsigned i = 0; i < D; i += 4) vst1q_f32(mixed + i, vfmaq_n_f32(vld1q_f32(mixed + i), vld1q_f32(v + i), w));
        }
        for (unsigned i = 0; i < D; ++i) mixed[i] *= draft_sigmoid(gate[i]);
    }
    const struct bf16_job output = {dr.o, dr.mixed, out, W};
    bf16_neon(1, &output, Q, 1);
}

// y += s * (the row's weights in one expert's matrix) x: groups of 32 with an FP16 scale, 4-bit codes (byte j: element j low,
// element j + 16 high) or 8-bit.
static void draft_matvec(const unsigned char *matrix, unsigned rows, unsigned cols, const float *x, float *y, unsigned first, unsigned end)
{
    const unsigned groups = cols / 32;
    const uint16_t *scale = (const uint16_t *)matrix;
    const unsigned char *codes = matrix + (size_t)rows * groups * sizeof(uint16_t);
    for (unsigned r = first; r < end; ++r) {
        float sum = 0;
        for (unsigned g = 0; g < groups; ++g) {
            _Float16 h;
            memcpy(&h, scale + (size_t)r * groups + g, sizeof(h));
            const float *xs = x + g * 32;
            int8x16_t a, b;
            if (dr.bits == 4) {
                const uint8x16_t byte = vld1q_u8(codes + (size_t)r * cols / 2 + g * 16);
                a = vshrq_n_s8(vreinterpretq_s8_u8(vshlq_n_u8(byte, 4)), 4), b = vshrq_n_s8(vreinterpretq_s8_u8(byte), 4);
            } else a = vld1q_s8((const int8_t *)codes + (size_t)r * cols + g * 32), b = vld1q_s8((const int8_t *)codes + (size_t)r * cols + g * 32 + 16);
            float32x4_t acc = vdupq_n_f32(0);
            const int16x8_t w[4] = {vmovl_s8(vget_low_s8(a)), vmovl_high_s8(a), vmovl_s8(vget_low_s8(b)), vmovl_high_s8(b)};
            for (unsigned i = 0; i < 4; ++i) {
                acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(w[i]))), vld1q_f32(xs + 8 * i));
                acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_high_s16(w[i])), vld1q_f32(xs + 8 * i + 4));
            }
            sum += (float)h * vaddvq_f32(acc);
        }
        y[r - first] = sum;
    }
}

// The chosen experts on the pool: gate and up of every expert in 64-row units, then down.
enum { DRAFT_UNIT = 64 };
static struct { const float *x; float *hidden, *out; unsigned chosen[8]; } dx;

static void draft_gate_up_task(const struct phase *p, unsigned u)
{
    (void)p;
    const unsigned chunks = dr.F / DRAFT_UNIT, i = u / (2 * chunks), which = u / chunks % 2, c = u % chunks, e = dx.chosen[i];
    float *y = dx.hidden + ((size_t)2 * i + which) * dr.F + c * DRAFT_UNIT;
    draft_matvec(dr.ex[which] + (size_t)e * dr.ex_each[which], dr.F, dr.W, dx.x, y, c * DRAFT_UNIT, (c + 1) * DRAFT_UNIT);
}

static void draft_down_task(const struct phase *p, unsigned u)
{
    (void)p;
    const unsigned chunks = dr.W / DRAFT_UNIT, i = u / chunks, c = u % chunks, e = dx.chosen[i];
    draft_matvec(dr.ex[2] + (size_t)e * dr.ex_each[2], dr.W, dr.F, dx.hidden + (size_t)2 * i * dr.F, dx.out + (size_t)i * dr.W + c * DRAFT_UNIT,
                 c * DRAFT_UNIT, (c + 1) * DRAFT_UNIT);
}

static void draft_pool(void (*task)(const struct phase *, unsigned), unsigned units)
{
    struct phase *p = next_phase();
    *p = (struct phase){.task = task, .first = {units}};
    run_pool(p);
}

// The routed experts (softmax, top-k renormalized) and the gated shared expert on one row.
static void draft_moe(const float *x, float *out)
{
    const unsigned W = dr.W, F = dr.F, SF = dr.SF;
    float *score = dr.y2, *hidden = score + dr.E, *routed = hidden + 2 * 8 * F;
    double t0 = milliseconds(), t1;
#define MAP(i) (t1 = milliseconds(), dr.phase[6 + i] += t1 - t0, t0 = t1)
    const struct bf16_job route = {dr.router, x, score, dr.E};
    bf16_neon(1, &route, W, 1);
    float peak = -INFINITY, total = 0, weight[8], sum = 0;
    for (unsigned e = 0; e < dr.E; ++e) peak = fmaxf(peak, score[e]);
    for (unsigned e = 0; e < dr.E; ++e) total += score[e] = expf(score[e] - peak);
    MAP(0);
    dx.x = x, dx.hidden = hidden, dx.out = routed;
    for (unsigned k = 0; k < dr.top; ++k) {
        unsigned best = 0;
        for (unsigned e = 1; e < dr.E; ++e) if (score[e] > score[best]) best = e;
        dx.chosen[k] = best, sum += weight[k] = score[best] / total, score[best] = -1;
    }
    draft_pool(draft_gate_up_task, dr.top * 2 * (F / DRAFT_UNIT));
    for (unsigned i = 0; i < dr.top; ++i) {
        float *gate = hidden + (size_t)2 * i * F, *up = gate + F;
        for (unsigned j = 0; j < F; ++j) gate[j] = gate[j] / (1 + expf(-gate[j])) * up[j];
    }
    draft_pool(draft_down_task, dr.top * (W / DRAFT_UNIT));
    MAP(1);
    float *shared = dr.mixed, *gate = shared, *up = shared + SF;
    struct bf16_job jobs[2] = {{dr.sg, x, gate, SF}, {dr.su, x, up, SF}};
    bf16_neon(2, jobs, W, 1);
    for (unsigned j = 0; j < SF; ++j) gate[j] = gate[j] / (1 + expf(-gate[j])) * up[j];
    float gate_logit;
    const struct bf16_job tail[2] = {{dr.sd, gate, out, W}, {dr.seg, x, &gate_logit, 1}};
    bf16_neon(1, tail, SF, 1);
    bf16_neon(1, tail + 1, W, 1);
    MAP(2);
    const float scale = draft_sigmoid(gate_logit);
    for (unsigned i = 0; i < W; ++i) {
        float s = 0;
        for (unsigned k = 0; k < dr.top; ++k) s += weight[k] / sum * routed[k * W + i];
        out[i] = s + scale * out[i];
    }
}

// Heads' K/V of the positions the main passes have settled and the head has not: (H(q), ids[q + 1]) for q in [kv_end, last).
static void draft_commit(const unsigned *ids, unsigned last)
{
    const unsigned C = dr.S * dr.W;
    unsigned q = dr.kv_end;
    if (last > dr.window + 1 && q < last - dr.window - 1) q = last - dr.window - 1;
    for (; q < last; q += DRAFT_CHUNK) {
        const unsigned n = last - q < DRAFT_CHUNK ? last - q : DRAFT_CHUNK;
        for (unsigned t = 0; t < n; ++t) memcpy(dr.H + (size_t)t * C, dr.ring + (size_t)((q + t) % DRAFT_RING) * C, C * sizeof(float));
        draft_fuse(n, dr.H, ids + q + 1);
        draft_read(dr.ph + 0, dr.h_norm[0], dr.h_down[0], dr.h_up[0], dr.h_inj[0], dr.Hc, n, dr.x, dr.inj);
        draft_store(n, q, dr.x);
        dr.commit_rows += n;
    }
    if (last > dr.kv_end) dr.kv_end = last;
}

// The head on one row: streams Hin at `position` and the token after it. Leaves its output streams in Hc, returns the argmax.
static unsigned draft_step(const float *Hin, unsigned position, unsigned next)
{
    float row[MODEL_HYPER_STREAMS * MODEL_WIDTH];
    memcpy(row, Hin, sizeof(row));
    double t0 = milliseconds(), t1;
#define LAP(i) (t1 = milliseconds(), dr.phase[i] += t1 - t0, t0 = t1)
    draft_fuse(1, row, &next);
    LAP(0);
    draft_read(dr.ph + 0, dr.h_norm[0], dr.h_down[0], dr.h_up[0], dr.h_inj[0], dr.Hc, 1, dr.x, dr.inj);
    draft_store(1, position, dr.x);
    LAP(1);
    draft_attend(dr.x, position, dr.y);
    hyper_write(dr.ph + 0, dr.Hc, dr.y, dr.inj, 1);
    LAP(2);
    draft_read(dr.ph + 1, dr.h_norm[1], dr.h_down[1], dr.h_up[1], dr.h_inj[1], dr.Hc, 1, dr.x, dr.inj);
    draft_moe(dr.x, dr.y);
    hyper_write(dr.ph + 1, dr.Hc, dr.y, dr.inj, 1);
    LAP(3);
    draft_read(dr.ph + 2, dr.mix_norm, dr.mix_down, dr.mix_up, NULL, dr.Hc, 1, dr.x, NULL);
    readout_capped((float (*)[MODEL_WIDTH])dr.x, 1, dr.logits, 0);
    const unsigned token = best_token(dr.logits);
    argmax.logits = NULL;
    LAP(4);
#undef LAP
    return token;
}

// `next` is committed at position `at` (ids[0..at] are settled). Up to `most` drafts for at + 1.., or fewer when the head's
// inputs are missing (a pass that did not leave its streams).
static unsigned draft_propose(const unsigned *ids, unsigned at, unsigned most, unsigned *draft)
{
    if (!draft_open() || !at || dr.ring_end < at) return 0;
    const double started = milliseconds();
    const unsigned C = dr.S * dr.W;
    draft_commit(ids, at - 1);
    dr.phase[5] += milliseconds() - started;
    unsigned token = ids[at];
    const float *H = dr.ring + (size_t)((at - 1) % DRAFT_RING) * C;
    for (unsigned k = 0; k < most; ++k) {
        token = draft[k] = draft_step(H, at - 1 + k, token);
        H = dr.Hc;
        if (!k) dr.kv_end = at;  // the first row's K/V came from settled inputs
    }
    dr.steps += 1, dr.proposed += most, dr.ms += milliseconds() - started;
    return most;
}

#else  // no hyper-connection carry to read from
static void draft_block(unsigned position, unsigned T) { (void)position, (void)T; }
static void draft_written(const float *H, unsigned T) { (void)H, (void)T; }
static bool draft_open(void) { return false; }
static unsigned draft_propose(const unsigned *ids, unsigned at, unsigned most, unsigned *draft)
{
    (void)ids, (void)at, (void)most, (void)draft;
    return 0;
}
#endif
