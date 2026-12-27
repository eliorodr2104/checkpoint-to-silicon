#include "draft_pack.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "../common/util.h"
#include "../frontend/dspark.h"
#include "../ir/model.h"
#include "../quant/quant.h"
#include "../reference/reference.h"

enum { GROUP = 32, PAGE = 16384, MAX_TENSORS = 64 };

struct entry { char name[64]; const char *dtype; size_t rows, columns, bytes, offset; void *data; };
struct pack { struct entry entry[MAX_TENSORS]; unsigned count; };

static struct entry *add(struct pack *p, const char *name, const char *dtype, size_t rows, size_t columns, size_t bytes, void *data)
{
    check(p->count < MAX_TENSORS, "draft-pack: too many tensors");
    struct entry *e = p->entry + p->count++;
    snprintf(e->name, sizeof(e->name), "%s", name);
    *e = (struct entry){.dtype = dtype, .rows = rows, .columns = columns, .bytes = bytes, .data = data};
    snprintf(e->name, sizeof(e->name), "%s", name);
    return e;
}

static uint16_t half_bits(float x)
{
    _Float16 h = (_Float16)x;
    uint16_t bits;
    memcpy(&bits, &h, sizeof(bits));
    return bits;
}

// The tensor as stored (BF16 words), or as FP32 with `offset` added (norm weights: stored 1 + w).
static void add_tensor(struct pack *p, const char *name, const struct tensor *t, float offset, bool force_float)
{
    const size_t n = tensor_elements(t), columns = t->rank > 1 ? t->shape[1] : 1;
    if (!force_float && offset == 0 && t->dtype == DTYPE_BF16) {
        add(p, name, "bf16", t->shape[0], columns, n * sizeof(uint16_t), (void *)t->data);
        return;
    }
    float *f = checked_malloc(n * sizeof(float));
    reference_widen(t, 0, n, f);
    for (size_t i = 0; i < n; ++i) f[i] += offset;
    add(p, name, "f32", t->shape[0], columns, n * sizeof(float), f);
}

// Experimental second quantization of cold rows. Keep original offsets of all subsequent tensors.
void draft_head_pack3(uint8_t *dst, const float *block, unsigned n, unsigned W)
{
    check(n && n % 4 == 0 && W && W <= 8192 && W % QUANT_GROUP == 0, "draft vocabulary: invalid Q3 shape");
    float *units = header_units(block, n, W, 3);
    const size_t groups = (size_t)n * W / QUANT_GROUP;
    float *offset = checked_malloc(2 * groups * sizeof(float)), *scale = offset + groups;
    uint8_t *codes = checked_malloc((size_t)n * W);
    for (size_t g = 0; g < groups; ++g) {
        const float *x = block + g*QUANT_GROUP;
        float lo = x[0], hi = x[0];
        for (unsigned j = 1; j < QUANT_GROUP; ++j) lo = fminf(lo, x[j]), hi = fmaxf(hi, x[j]);
        offset[g] = lo;
        scale[g] = (hi-lo)/7;
        header_round(units[g*QUANT_GROUP/W], offset+g, scale+g, true);
        for (unsigned j = 0; j < QUANT_GROUP; ++j)
            codes[g*QUANT_GROUP+j] = (uint8_t)fminf(7, fmaxf(0, nearbyintf((x[j]-offset[g])/scale[g])));
    }
    pack_matrix(codes, units, offset, scale, n, W, 3, dst);
    free(codes);
    free(offset);
    free(units);
}

double draft_error(const float *sample, size_t count, unsigned bits)
{
    check(count && !(count % GROUP), "draft: incomplete groups");
    size_t bytes;
    void *packed = draft_quantize(sample, count/GROUP, GROUP, bits, &bytes);
    const float top = (1 << (bits-1))-1;
    double norm = 0, error = 0;
    for (size_t j = 0; j < count; ++j) {
        _Float16 h;
        memcpy(&h, (const char *)packed + 2*(j/GROUP), 2);
        const float scale = h, x = sample[j];
        const double d = fabsf(x) - scale * fminf(top, nearbyintf(fabsf(x)/scale));
        norm += (double)x*x;
        error += d*d;
    }
    free(packed);
    return norm ? error/norm : 0;
}

// Use the very same fitted scales as the encoder, including half rounding.
unsigned draft_width(const float *weights, size_t count, double tolerance)
{
    check(count && !(count % GROUP) && tolerance >= 0 && tolerance <= 1, "draft: invalid calibration");
    const unsigned widths[] = {2, 3, 4};
    const size_t groups = count/GROUP, take = groups < 4096 ? groups : 4096;
    float *sample = checked_malloc(take*GROUP*sizeof(float));
    for (size_t g = 0; g < take; ++g)
        memcpy(sample+g*GROUP, weights+(g*groups/take)*GROUP, GROUP*sizeof(float));
    unsigned chosen = 8;
    for (unsigned i = 0; i < 3; ++i) {
        if (draft_error(sample, take*GROUP, widths[i]) <= tolerance*tolerance) {
            chosen = widths[i];
            break;
        }
    }
    free(sample);
    return chosen;
}

// Rows x columns floats to group-wise symmetric integers: per row and group of 32 an FP16 scale, then the codes (4 bits:
// 16 bytes per group, byte j holding element j in its low nibble and element j + 16 in its high one).
void *draft_quantize(const float *w, size_t rows, size_t columns, unsigned bits, size_t *bytes)
{
    check((bits == 2 || bits == 3 || bits == 4 || bits == 8) && rows && columns && !(columns % GROUP) && rows <= SIZE_MAX / 8 / columns,
          "draft-pack: invalid group32 shape or bit width");
    const size_t groups = columns / GROUP, scales = rows * groups * sizeof(uint16_t), codes = rows * columns * bits / 8;
    uint8_t *out = checked_malloc(scales + codes);
    uint16_t *scale = (uint16_t *)out;
    uint8_t *q = out + scales;
    const int top = (1 << (bits - 1)) - 1;
    for (size_t r = 0; r < rows; ++r)
        for (size_t g = 0; g < groups; ++g) {
            const float *x = w + r * columns + g * GROUP;
            float peak = 0;
            for (int i = 0; i < GROUP; ++i) peak = fmaxf(peak, fabsf(x[i]));
            float step = peak ? peak / top : 1;
            // Refit the small signed alphabet to the group, including clipped outliers.
            if (bits < 4 && peak) {
                for (unsigned pass = 0; pass < 4; ++pass) {
                    double dot = 0, norm = 0;
                    for (int i = 0; i < GROUP; ++i) {
                        float v = nearbyintf(fminf(fabsf(x[i]) / step, top));
                        dot += (double)v * fabsf(x[i]);
                        norm += v * v;
                    }
                    if (!norm) break;
                    step = (float)(dot / norm);
                }
            }
            // Some selector groups are smaller than the minimum positive half.
            const uint16_t sb = half_bits(fmaxf(step, 0x1p-24f));
            _Float16 h;
            memcpy(&h, &sb, sizeof(h));
            const float s = (float)h;
            check(isfinite(s) && s > 0, "draft-pack: unrepresentable scale");
            scale[r * groups + g] = sb;
            for (int i = 0; i < GROUP; ++i) {
                check(isfinite(x[i]), "draft-pack: non-finite value");
                int v = (int)lrintf(x[i] / s);
                v = v > top ? top : v < -top ? -top : v;
                const size_t at = r * columns + g * GROUP + i;
                if (bits == 8) q[at] = (uint8_t)(int8_t)v;
                else if (bits < 4) {
                    // Four 8-lane slices of low pairs, plus one bit per lane for Q3.
                    uint8_t *block = q + (at - i) / GROUP * (bits * 4);
                    if (!i) memset(block, 0, bits * 4);
                    block[i % 8] |= (v & 3) << (2 * (i / 8));
                    if (bits == 3 && v < 0) block[8 + i / 8] |= 1u << (i % 8);
                } else if (i < GROUP / 2) q[(at - i) / 2 + i] = (uint8_t)(v & 15);  // a group's byte j: element j low, j + 16 high
                else q[(at - i) / 2 + i - GROUP / 2] |= (uint8_t)((v & 15) << 4);
            }
        }
    *bytes = scales + codes;
    return out;
}

static void add_experts(struct pack *p, const char *prefix, const struct tensor *gate_up, const struct tensor *down, unsigned bits)
{
    const size_t E = gate_up->shape[0], F = gate_up->shape[1] / 2, W = gate_up->shape[2];
    check(down->shape[0] == E && down->shape[1] == W && down->shape[2] == F, "draft-pack: expert shapes");
    const char *dtype = bits == 4 ? "q4g32" : "q8g32";
    float *w = checked_malloc(F * W * sizeof(float));
    // One tensor per projection, the experts one after the other (each expert's matrix bytes alike).
    for (int which = 0; which < 3; ++which) {
        const size_t rows = which == 2 ? W : F, columns = which == 2 ? F : W;
        size_t each = 0, total = 0;
        uint8_t *all = NULL;
        for (size_t e = 0; e < E; ++e) {
            const size_t first = (which == 2 ? e : 2 * e + (size_t)which) * rows * columns;
            reference_widen(which == 2 ? down : gate_up, first, rows * columns, w);
            size_t bytes;
            void *q = draft_quantize(w, rows, columns, bits, &bytes);
            if (!all) each = bytes, all = checked_malloc(each * E);
            check(bytes == each, "draft-pack: uneven expert bytes");
            memcpy(all + total, q, bytes), total += bytes;
            free(q);
        }
        char name[64];
        snprintf(name, sizeof(name), "%s.%s", prefix, which == 0 ? "gate" : which == 1 ? "up" : "down");
        add(p, name, dtype, rows * E, columns, total, all);
    }
    free(w);
}

// One group of a packed DSpark row (dspark.h). Clipping the range trades the outliers' error for a finer step: of 16 ranges
// around the centre, the one with the least squared error under the rounded FP16 header.
static void dspark_group(const float *x, uint8_t *out)
{
    float lo = x[0], hi = x[0];
    for (int i = 0; i < DSPARK_GROUP; ++i) {
        check(isfinite(x[i]), "draft-pack: non-finite value");
        lo = fminf(lo, x[i]), hi = fmaxf(hi, x[i]);
    }
    const float centre = (lo + hi) / 2, radius = (hi - lo) / 2;
    float least = INFINITY;
    uint8_t best[DSPARK_GROUP] = {0};
    uint16_t head[2] = {half_bits(centre), 0};
    for (int k = 0; k < 16; ++k) {
        const float r = radius * (1 - k / 40.0f);
        const float offset = (float)(_Float16)(centre - r), scale = (float)(_Float16)fmaxf(2 * r / 15, 0x1p-24f);
        check(isfinite(offset) && isfinite(scale), "draft-pack: unrepresentable group");
        float error = 0;
        uint8_t code[DSPARK_GROUP];
        for (int i = 0; i < DSPARK_GROUP; ++i) {
            const float q = fminf(15, fmaxf(0, nearbyintf((x[i] - offset) / scale))), miss = x[i] - (offset + q * scale);
            code[i] = (uint8_t)q, error += miss * miss;
        }
        if (error < least) {
            least = error, head[0] = half_bits(offset), head[1] = half_bits(scale);
            memcpy(best, code, sizeof(best));
        }
    }
    memcpy(out, head, sizeof(head));
    for (int j = 0; j < DSPARK_GROUP / 2; ++j) out[4 + j] = (uint8_t)(best[j] | best[j + DSPARK_GROUP / 2] << 4);
}

// A pack appears under its name whole or not at all: it is written to OUTPUT.part.XXXXXX and renamed once on disk.
static char *staged;
static void discard_pack(void) { if (staged) unlink(staged); }

static FILE *pack_open(const char *output)
{
    staged = checked_malloc(strlen(output) + sizeof(".part.XXXXXX"));
    sprintf(staged, "%s.part.XXXXXX", output);
    const int fd = mkstemp(staged);
    check(fd >= 0, "draft-pack: cannot create %s: %s", staged, strerror(errno));
    check(!atexit(discard_pack), "draft-pack: cannot register cleanup");
    FILE *f = fdopen(fd, "wb");  // keep mkstemp's 0600 mode private until pack_publish sets the final mode
    check(f, "draft-pack: cannot write %s", staged);
    return f;
}

static void pack_publish(FILE *f, const char *output, unsigned flags)
{
    const mode_t mask = umask(0);
    umask(mask);
    mode_t mode = 0666 & ~mask;
    if (!flags) {
        struct stat existing;
        if (!lstat(output, &existing) && S_ISREG(existing.st_mode)) mode = existing.st_mode & 0777;
    }
    const bool written = !fflush(f) && !fchmod(fileno(f), mode) && !fsync(fileno(f));
    check(!fclose(f) && written, "draft-pack: cannot write %s", output);
    check(!renamex_np(staged, output, flags), "draft-pack: cannot publish %s: %s", output, strerror(errno));
    free(staged), staged = NULL;
}

struct dspark_rows { const struct tensor *t; uint8_t *out; };
static void dspark_rows(const void *context, size_t begin, size_t end)
{
    const struct dspark_rows *p = context;
    const size_t cols = p->t->shape[1], groups = cols / DSPARK_GROUP;
    float x[DSPARK_GROUP];
    for (size_t g = begin * groups; g < end * groups; ++g) {
        reference_widen(p->t, g * DSPARK_GROUP, DSPARK_GROUP, x);
        dspark_group(x, p->out + g * DSPARK_GROUP_BYTES);
    }
}

static void dspark_pack(const char *directory, const char *output)
{
    struct stat status;
    check(lstat(output, &status) && errno == ENOENT, "draft-pack: cannot create %s (it must not exist)", output);
    struct dspark_checkpoint d;
    dspark_checkpoint_open(&d, directory, NULL);
    check(!d.packed, "draft-pack: the DSpark sidecar is already packed");
    const struct model *m = d.storage;
    size_t room = 16, n = 0, at = 0;
    for (size_t i = 0; i < m->tensor_count; ++i) room += strlen(m->tensors[i].name) + 160;
    char *header = checked_malloc(room);
    for (size_t i = 0; i < m->tensor_count; ++i) {
        const struct tensor *t = m->tensors + i;
        const bool packed = dspark_packable(t->name);
        check(!packed || t->shape[1] % DSPARK_GROUP == 0, "draft-pack: %s: columns are not a multiple of %d", t->name, DSPARK_GROUP);
        const size_t cols = t->rank < 2 ? 0 : packed ? t->shape[1] / DSPARK_GROUP * DSPARK_GROUP_BYTES : t->shape[1];
        const size_t bytes = packed ? t->shape[0] * cols : t->bytes;
        n += (size_t)snprintf(header + n, room - n, "%s\"%s%s\":{\"dtype\":\"%s\",\"shape\":[%zu", i ? "," : "{", t->name,
                              packed ? DSPARK_PACKED : "", packed ? "U8" : "BF16", (size_t)t->shape[0]);
        if (cols) n += (size_t)snprintf(header + n, room - n, ",%zu", cols);
        n += (size_t)snprintf(header + n, room - n, "],\"data_offsets\":[%zu,%zu]}", at, at + bytes);
        at += bytes;
    }
    n += (size_t)snprintf(header + n, room - n, "}");
    while (n % 8) header[n++] = ' ';
    const uint64_t length = n;
    FILE *f = pack_open(output);
    check(fwrite(&length, sizeof(length), 1, f) == 1 && fwrite(header, 1, n, f) == n, "draft-pack: write failed");
    for (size_t i = 0; i < m->tensor_count; ++i) {
        const struct tensor *t = m->tensors + i;
        if (!dspark_packable(t->name)) {
            check(fwrite(t->data, 1, t->bytes, f) == t->bytes, "draft-pack: write failed");
            continue;
        }
        const size_t bytes = t->shape[0] * (t->shape[1] / DSPARK_GROUP) * DSPARK_GROUP_BYTES;
        const struct dspark_rows job = {t, checked_malloc(bytes)};
        parallel_for(t->shape[0], 64, &job, dspark_rows);
        check(fwrite(job.out, 1, bytes, f) == bytes, "draft-pack: write failed");
        free(job.out);
    }
    pack_publish(f, output, RENAME_EXCL);
    fprintf(stderr, "draft-pack: DSpark sidecar, %zu tensors, %zu to %zu bytes\n", m->tensor_count, d.sidecar_bytes, 8 + n + at);
    free(header);
    dspark_checkpoint_close(&d);
}

void draft_pack(const char *directory, const char *output, unsigned bits)
{
    check(bits == 4 || bits == 8, "draft-pack: expert bits must be 4 or 8");
    struct dspark_checkpoint drafter;
    if (dspark_config_open(&drafter, directory)) {
        dspark_checkpoint_close(&drafter);
        check(bits == 4, "draft-pack: DSpark sidecars pack at 4 bits");
        dspark_pack(directory, output);
        return;
    }
    struct model m;
    model_open(&m, directory);
    const struct composition *c = m.composition;
    check(c->draft.present && c->residual.kind == RESIDUAL_HYPER, "draft-pack: the checkpoint has no draft head");
    struct pack p = {0};
    char params[2048];
    size_t n = 0;
#define PARAM(...) n += (size_t)snprintf(params + n, sizeof(params) - n, __VA_ARGS__)
    PARAM("param width %u\nparam vocab %u\nparam streams %u\nparam norm_eps %.9g\nparam expert_bits %u\n", c->width, c->vocab,
          c->residual.streams, m.norm_eps, bits);
    const struct block *b = c->blocks + c->draft.block;
    for (unsigned i = 0; i < b->count; ++i) {
        const struct op *o = b->ops + i;
        if (o->tech == TECH_HYPER_READ)
            PARAM("param %s.rank %u\nparam %s.eps %.9g\n", o->label, o->p.hyper.rank, o->label, o->p.hyper.eps);
        else if (o->tech == TECH_ATTENTION) {
            const struct attention_p *a = &o->p.attention;
            check(a->rope == ROPE_PLAIN && a->inputs == 1 && !a->window && a->q_gate_packed && a->qk_norm_offset
                      && !a->taps && !a->d_rel && !a->log_floor && !a->qk_clip && !a->value_norm,
                  "draft-pack: unsupported draft attention");
            PARAM("param %s.heads %u\nparam %s.kv_heads %u\nparam %s.head_dim %u\nparam %s.rotary %u\nparam %s.eps %.9g\n"
                  "param %s.dense_limit %u\n",
                  o->label, a->heads, o->label, a->kv_heads, o->label, a->head_dim, o->label, rotary_dimensions(a), o->label, a->eps,
                  o->label, a->index_heads ? a->index_budget : 0);
            for (unsigned k = 0; k < rotary_dimensions(a) / 2; ++k) PARAM("param %s.freq%u %.9g\n", o->label, k, rope_frequency(a, k));
        } else if (o->tech == TECH_MOE) {
            const struct moe_p *e = &o->p.moe;
            check(e->score == SCORE_SOFTMAX && e->renormalize && !e->gate_cap && !e->up_cap && e->scale == 1 && e->shared_hidden
                      && e->shared_gate_required,
                  "draft-pack: unsupported draft MoE");
            PARAM("param %s.experts %u\nparam %s.top_k %u\nparam %s.hidden %u\nparam %s.shared_hidden %u\n", o->label, e->experts,
                  o->label, e->top_k, o->label, e->hidden, o->label, e->shared_hidden);
        }
    }
    check(n < sizeof(params), "draft-pack: parameter text overflow");
    // Fusion and merge.
    static const char *const roles[DRAFT_ROLES] = {"fc_embedding", "fc_hidden", "norm_embedding", "norm_hidden", "mix.norm",
                                                  "mix.down", "mix.up"};
    for (int r = 0; r < DRAFT_ROLES; ++r) {
        const struct tensor *t = c->draft.model[r].tensor;
        const bool norm = r == DRAFT_NORM_EMBEDDING || r == DRAFT_NORM_HIDDEN || r == DRAFT_MIX_NORM;
        add_tensor(&p, roles[r], t, norm ? 1.f : 0.f, norm);
    }
    for (unsigned i = 0; i < b->count; ++i) {
        const struct op *o = b->ops + i;
        if (o->tech != TECH_HYPER_READ && o->tech != TECH_ATTENTION && o->tech != TECH_MOE) continue;
        for (enum slot s = slot_first[o->tech]; s < slot_first[o->tech + 1]; ++s) {
            const struct binding *bind = op_binding(c, o, (int)c->layers, s);
            if (!bind->tensor || (s >= SLOT_QSA_QK && s <= SLOT_QSA_K_NORM)) continue;
            char name[64];
            snprintf(name, sizeof(name), "%s.%s", o->label, slot_label(s));
            if (s == SLOT_EXPERT_GATE_UP || s == SLOT_EXPERT_DOWN) continue;
            const bool norm = s == SLOT_HYPER_NORM || (o->tech == TECH_ATTENTION && (s == SLOT_Q_NORM || s == SLOT_K_NORM));
            add_tensor(&p, name, bind->tensor, norm ? 1.f : 0.f, norm);
        }
        if (o->tech == TECH_MOE) {
            const struct tensor *gu = op_binding(c, o, (int)c->layers, SLOT_EXPERT_GATE_UP)->tensor;
            const struct tensor *down = op_binding(c, o, (int)c->layers, SLOT_EXPERT_DOWN)->tensor;
            check(gu && down && gu->dtype == DTYPE_BF16, "draft-pack: expected stacked BF16 experts");
            add_experts(&p, o->label, gu, down, bits);
        }
    }
    // Layout, header and file.
    char *header = checked_malloc(PAGE * 4);
    size_t h = (size_t)snprintf(header, PAGE * 4, "c2si-draft-v1\n%s", params);
    size_t offset = 0;
    for (unsigned i = 0; i < p.count; ++i) offset += 0;  // offsets after the header size is known
    char *lines = checked_malloc(PAGE * 4);
    size_t header_bytes = PAGE;
    for (;;) {  // the header length depends on the offsets and the offsets on its length
        size_t at = header_bytes, l = 0;
        for (unsigned i = 0; i < p.count; ++i) {
            struct entry *e = p.entry + i;
            e->offset = at;
            l += (size_t)snprintf(lines + l, PAGE * 4 - l, "tensor %s %s %zu %zu %zu %zu\n", e->name, e->dtype, e->rows, e->columns,
                                  e->offset, e->bytes);
            at += (e->bytes + PAGE - 1) / PAGE * PAGE;
        }
        const size_t need = (h + l + 4 + PAGE - 1) / PAGE * PAGE;
        if (need == header_bytes) {
            memcpy(header + h, lines, l), h += l;
            memcpy(header + h, "end\n", 4), h += 4;
            break;
        }
        header_bytes = need;
    }
    (void)offset;
    FILE *f = pack_open(output);
    char *page = calloc(1, PAGE);
    check(page, "out of memory");
    check(fwrite(header, 1, h, f) == h, "draft-pack: write failed");
    for (size_t i = h; i < header_bytes; ++i) check(fputc(0, f) != EOF, "draft-pack: write failed");
    for (unsigned i = 0; i < p.count; ++i) {
        const struct entry *e = p.entry + i;
        check(fwrite(e->data, 1, e->bytes, f) == e->bytes, "draft-pack: write failed");
        const size_t pad = (PAGE - e->bytes % PAGE) % PAGE;
        check(fwrite(page, 1, pad, f) == pad, "draft-pack: write failed");
    }
    pack_publish(f, output, 0);
    fprintf(stderr, "draft-pack: %u tensors, experts at %u bits\n", p.count, bits);
    free(page), free(lines), free(header);
    model_close(&m);
}
