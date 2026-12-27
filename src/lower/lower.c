#include "lower.h"
#include "expert_order.h"
#include "expert_schedule.h"
#include "norm_emit.h"
#include "quant_emit.h"

#include <CommonCrypto/CommonDigest.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/fcntl.h>

#include "../common/util.h"
#include "../quant/quant.h"

_Static_assert(QUANT_TABLE == NEON_TABLE_FLAG, "lowered NEON table tag");


// Appends at a 4-byte boundary; returns the operand's offset.
size_t append(struct payload *p, const void *data, size_t bytes)
{
    static const uint8_t zeros[4] = {0};
    const size_t pad = (4 - p->position % 4) % 4;
    check(fwrite(zeros, 1, pad, p->file) == pad && fwrite(data, 1, bytes, p->file) == bytes, "lower: write failed");
    p->position += pad;
    const size_t offset = p->position;
    p->position += bytes;
    return offset;
}

static size_t append_fp16(struct payload *p, const float *v, size_t count)
{
    _Float16 *h = checked_malloc(count * sizeof(_Float16));
    for (size_t i = 0; i < count; ++i) {
        h[i] = (_Float16)v[i];
        check(isfinite((float)h[i]), "lower: vector value %g does not fit FP16", v[i]);
    }
    const size_t offset = append(p, h, count * sizeof(_Float16));
    free(h);
    return offset;
}

void signs(FILE *out, const char *upper, const char *lower, size_t n)
{
    struct rotation r = rotation_make(n);
    fprintf(out, "#define MODEL_ROTATION_BLOCK_%s %zu\nstatic const signed char rotation_%s[] = {", upper, r.block, lower);
    for (size_t i = 0; i < n; ++i) fprintf(out, "%s%d", i ? "," : "", (int)r.signs[i]);
    fputs("};\n", out);
    rotation_free(&r);
}

// The composition's expert collection: per stored layer the matrix of the quantized list that holds its MoE op's experts
// (calibrate_collection: the op's first entry; SIZE_MAX: a layer without experts, all of its entries pruned), and their
// shape. One collection today: every MoE op of the trunk, one shape, so the table is layers x experts (lower checks it;
// an MTP head's experts would be a second collection). op NULL: no MoE op at all.
// width: the experts' input and output width (a latent MoE's latent); matrices: 3 (gate, up, down) or 2 (up, down).
struct collection { const struct op *op; size_t *matrix; unsigned layers, experts, hidden, width, matrices; };
static struct collection collection_of(const struct composition *c)
{
    struct collection k = {NULL, checked_malloc(c->layers * sizeof(size_t)), c->layers, 0, 0, 0, 0};
    for (unsigned l = 0; l < c->layers; ++l) {
        const struct op *o;
        k.matrix[l] = calibrate_collection(c, l, &o);
        if (k.matrix[l] == SIZE_MAX) continue;
        check(!k.op || (o->p.moe.experts == k.op->p.moe.experts && o->p.moe.hidden == k.op->p.moe.hidden
                        && o->p.moe.latent == k.op->p.moe.latent && o->p.moe.activation == k.op->p.moe.activation),
              "lower: MoE ops of two shapes are two expert collections, not in the runtime yet");
        k.op = o;
    }
    if (k.op) {
        const struct moe_p *p = &k.op->p.moe;
        k.experts = p->experts, k.hidden = (p->hidden + QUANT_GROUP - 1) / QUANT_GROUP * QUANT_GROUP;
        k.width = p->latent ? p->latent : c->width, k.matrices = p->activation == ACT_SWIGLU ? 3 : 2;
    }
    return k;
}

// The MoE technology's constants: the buffers' bounds (the largest expert count and top-k of any MoE op) and one
// struct moe_c of an op (runtime/native.c), of the collection model_collections[0].
static void emit_moe_bounds(FILE *out, const struct composition *c)
{
    unsigned experts = 0, top = 0;
    for (unsigned b = 0; b < c->block_count; ++b)
        for (unsigned i = 0; i < c->blocks[b].count; ++i) {
            const struct op *o = c->blocks[b].ops + i;
            if (o->tech != TECH_MOE) continue;
            experts = o->p.moe.experts > experts ? o->p.moe.experts : experts;
            top = o->p.moe.top_k > top ? o->p.moe.top_k : top;
        }
    fprintf(out, "#define MODEL_EXPERTS %u\n#define MODEL_EXPERTS_PER_TOKEN %u\n", experts, top);
}

void emit_moe(FILE *out, const char *name, const struct moe_p *e, bool bf16_router, bool round_inputs)
{
    fprintf(out, "static const struct moe_c %s = {model_collections, %u, %s, %s, %.9ef, %.9ef, %.9ef, %u, %s, %.9ef, %.9ef, %s};\n", name,
            e->top_k, e->score == SCORE_SIGMOID ? "true" : "false", e->renormalize ? "true" : "false", e->scale, e->gate_cap,
            e->up_cap, e->shared_hidden, bf16_router ? "true" : "false",
            e->activation == ACT_SWIGLU ? 0 : e->clamp, e->eps, round_inputs ? "true" : "false");
}

// The expert file: each expert one extent gate | up | down (gate-free: up | down) at a 16 KB boundary, in
// tiers of per-layer usage rank: every layer's most used expert (layer by layer), then every layer's second, and so on,
// so a memory budget is a prefix of the file. Usage: the calibration routing events (expert_uses; ties: lower id).
// The optional miss-density order treats each avoided cold read equally and prioritizes those events per resident byte.
// The schedule gets the MoE bounds, per expert its offset in the file and width, the file and largest-extent sizes,
// the counts and the collection (struct expert_collection). Driven by the composition's matrix list: each layer's
// experts are the codes of its collection's matrix, at the op's padded inner width. From a codes file (the streaming
// compile) each expert's codes are freed once copied: the experts of a 30B model are never twice on disk, and the C
// model cannot read them after lower (test_moe_native scores it before). A pruned expert (WIDTH_PRUNED) has no extent:
// its entry is {0, 0}, the width the router reads as "never choose". A ternary matrix (WIDTH_TERNARY: all three or one
// projection) is stored base-3 (t1_pack), the others as they are; the runtime reads the extent into the end of a slot and
// unpacks it forward in place into the 2-bit layout (16 bytes more per group), so a slot holds the padded extent plus that.
// F_NOCACHE reads need offset, length and buffer aligned.
static size_t expert_aligned(size_t bytes) { return (bytes + EXPERT_ALIGN - 1) / EXPERT_ALIGN * EXPERT_ALIGN; }

// An expert's matrices: (matrices - 1) of F x W (gate, up), then down W x F; W the experts' width.
static size_t expert_packed_bytes(size_t W, size_t F, unsigned matrices, unsigned format)
{
    return (matrices - 1) * pack_bytes(F, W, expert_gate_width(format)) + pack_bytes(W, F, expert_down_width(format));
}

static size_t expert_file_extent(size_t W, size_t F, unsigned matrices, unsigned format)
{
    return (matrices - 1) * matrix_file_bytes(F, W, expert_gate_width(format)) + matrix_file_bytes(W, F, expert_down_width(format));
}

static void write_expert_layout(FILE *file, FILE *schedule, size_t at, size_t padding,
                                size_t W, size_t F, unsigned L, unsigned E, const size_t *offset, const unsigned *width)
{
    unsigned char page[EXPERT_ALIGN] = EXPERT_LAYOUT_MAGIC;
    const uint64_t shape[] = {W, F, L, E, QUANT_GROUP, EXPERT_ALIGN};
    CC_SHA256_CTX hash;
    CC_SHA256_Init(&hash);
    CC_SHA256_Update(&hash, page, sizeof(EXPERT_LAYOUT_MAGIC) - 1);
    CC_SHA256_Update(&hash, shape, sizeof(shape));
    for (size_t i = 0; i < (size_t)L * E; ++i) {
        const uint64_t entry[] = {offset[i], width[i]};
        CC_SHA256_Update(&hash, entry, sizeof(entry));
    }
    _Static_assert(EXPERT_LAYOUT_RECORD_BYTES == sizeof(EXPERT_LAYOUT_MAGIC) - 1 + CC_SHA256_DIGEST_LENGTH,
                   "expert layout record length");
    CC_SHA256_Final(page + sizeof(EXPERT_LAYOUT_MAGIC) - 1, &hash);
    check(fseeko(file, (off_t)at, SEEK_SET) == 0 && fwrite(page, 1, padding, file) == padding,
          "lower: could not write expert sidecar layout");
    fprintf(schedule, "#ifndef EXPERT_LAYOUT_RECORD_BYTES\n#error This expert sidecar requires a layout-aware runtime\n"
                      "#endif\n#define MODEL_EXPERT_LAYOUT_OFFSET %zu\n"
                      "static const unsigned char model_expert_layout_record[] = {", at);
    for (size_t i = 0; i < EXPERT_LAYOUT_RECORD_BYTES; ++i) fprintf(schedule, "%s%u", i ? ", " : "", page[i]);
    fputs("};\n", schedule);
}

static const uint32_t *ranked_uses;
static int by_uses(const void *a, const void *b)
{
    const unsigned x = *(const unsigned *)a, y = *(const unsigned *)b;
    return ranked_uses[x] != ranked_uses[y] ? (ranked_uses[x] < ranked_uses[y]) - (ranked_uses[x] > ranked_uses[y]) : (x > y) - (x < y);
}

static size_t expert_in_round(const unsigned *rank, unsigned layers, unsigned experts, size_t ordinal)
{
    const size_t layer = ordinal % layers;
    return layer * experts + rank[layer * experts + ordinal / layers];
}

// Only permute within frequency bands. The profile cannot change an expert's
// bytes, its identity, or which bands are resident at a given band boundary.
static void apply_locality(const char *path, unsigned L, unsigned E, unsigned *rank,
                           const uint32_t *uses, const unsigned *width, const char *pin)
{
    struct mapped file = map_file(path);
    if (pin) {
        char sha[65];
        sha256_bytes(file.data, file.size, sha);
        check(!strncmp(pin, sha, 64), "--expert-order: profile digest mismatch");
    }
    check(uses && file.size == 16 + (size_t)L * E * 12 && !memcmp(file.data, "C2SIORD1", 8),
          "lower: invalid expert locality profile");
    const uint32_t *data = (const uint32_t *)(file.data + 8);
    check(data[0] == L && data[1] == E, "lower: locality profile has different layer or expert counts");
    data += 2;
    for (unsigned l = 0; l < L; ++l) {
        const size_t base = (size_t)l * E;
        for (unsigned r = 0; r < E; ++r, data += 3) {
            const unsigned e = data[0];
            unsigned j = r;
            while (j < E && j/8 == r/8 && rank[base+j] != e) ++j;
            check(j < E && j/8 == r/8 && data[1] == uses[base+e] && data[2] == width[base+e],
                  "lower: incompatible expert locality profile at layer %u rank %u", l, r);
            rank[base+j] = rank[base+r];
            rank[base+r] = e;
        }
    }
    unmap_file(file);
}

static void emit_expert_table(FILE *schedule, unsigned L, unsigned E, const size_t *offset, const unsigned *width)
{
    fputs("static const struct weight model_experts[MODEL_LAYERS][MODEL_EXPERTS] = {\n", schedule);
    for (unsigned l = 0; l < L; ++l) {
        fputs("    {", schedule);
        for (unsigned e = 0; e < E; ++e)
            fprintf(schedule, "%s{%zu, %u}", e ? ", " : "", offset[l * E + e], width[l * E + e]);
        fputs("},\n", schedule);
    }
    fputs("};\n", schedule);
}

// Repack only the linker's private frequency-ordered snapshot. A band has the
// same byte span after reordering, so a single band of scratch suffices.
void reorder_staged_experts(const struct composition *c, const char *path, const char *header,
                            const char *pin, size_t file_bytes)
{
    check(strspn(pin, "0123456789abcdef") == 64 && pin[64] == ':' && pin[65] == '/',
          "--expert-order: expected SHA256:/absolute/path");
    const struct collection k = collection_of(c);
    check(k.op, "--expert-order: no experts");
    const unsigned L = k.layers, E = k.experts;
    const size_t count = (size_t)L * E, W = k.width, F = k.hidden;
    char *text = read_text(header, NULL);
    const char *begin = strstr(text, "#ifndef EXPERT_LAYOUT_RECORD_BYTES\n");
    const char *marker = strstr(text, "#define MODEL_EXPERT_LAYOUT_OFFSET ");
    const char *table = strstr(text, "static const struct weight model_experts[MODEL_LAYERS][MODEL_EXPERTS] = {\n");
    const char *uses = strstr(text, "static const unsigned model_expert_uses[MODEL_LAYERS][MODEL_EXPERTS] = {\n");
    size_t record;
    check(L && E && begin && marker && table && uses && begin < marker && marker < table && table < uses &&
          sscanf(marker, "#define MODEL_EXPERT_LAYOUT_OFFSET %zu", &record) == 1 &&
          file_bytes >= EXPERT_LAYOUT_RECORD_BYTES && record <= file_bytes - EXPERT_LAYOUT_RECORD_BYTES,
          "--expert-order: expected a single frequency-ordered collection with layout record");
    const char *after = strstr(marker, "};\n");
    check(after && after < table, "--expert-order: invalid layout record");
    after += 3;
    const char *row = strchr(table, '\n') + 1, *freq = strchr(uses, '\n') + 1;
    bool in_padding = false;
    unsigned *rank = checked_malloc(count * sizeof(*rank)), *width = checked_malloc(count * sizeof(*width));
    uint32_t *hits = checked_malloc(count * sizeof(*hits));
    size_t *offset = checked_malloc(count * sizeof(*offset)), *span = checked_malloc(count * sizeof(*span));
    for (unsigned l = 0; l < L; ++l) {
        const size_t base = (size_t)l * E;
        for (unsigned e = 0; e < E; ++e) {
            const size_t i = base + e;
            int n = 0, m = 0;
            check(sscanf(row, e ? ", {%zu, %u}%n" : " {{%zu, %u}%n", offset+i, width+i, &n) == 2 && n &&
                  sscanf(freq, e ? ", %u%n" : " {%u%n", hits+i, &m) == 1 && m,
                  "--expert-order: unexpected table at layer %u expert %u", l, e);
            row += n, freq += m;
            const unsigned b = width[i];
            const size_t raw = expert_has_ternary(b) ? expert_file_extent(W, F, k.matrices, b) : expert_packed_bytes(W, F, k.matrices, b);
            span[i] = expert_aligned(raw);
            if (record >= offset[i] && record - offset[i] == raw && expert_layout_padding(raw)) in_padding = true;
            rank[i] = e;
        }
        check(!strncmp(row, "},", 2) && !strncmp(freq, "},", 2), "--expert-order: wrong table width");
        row += 2, freq += 2;
        ranked_uses = hits + base;
        qsort(rank + base, E, sizeof(*rank), by_uses);
    }
    check(!strncmp(row, "\n};\n", 4) && row + 4 == uses, "--expert-order: wrong table length");
    size_t total = 0, largest = 0, band = 0;
    for (size_t r = 0; r < count; ++r) {
        const size_t i = expert_in_round(rank, L, E, r);
        if (!(r % (8u * L))) band = 0;
        check(offset[i] == (span[i] ? total : 0) && span[i] <= file_bytes - total, "--expert-order: expected frequency order");
        total += span[i], band += span[i];
        if (largest < band) largest = band;
    }
    check((total == file_bytes && in_padding) || (total == record && file_bytes - total == EXPERT_ALIGN),
          "--expert-order: inconsistent file size");
    apply_locality(pin + 65, L, E, rank, hits, width, pin);
    FILE *file = fopen(path, "r+b");
    check(file, "--expert-order: cannot open sidecar snapshot");
    unsigned char *data = checked_malloc(largest);
    size_t pos = 0, moved = record;
    for (unsigned first = 0; first < E; first += 8) {
        const unsigned end = E-first < 8 ? E : first+8;
        size_t used = 0;
        for (unsigned l = 0; l < L; ++l)
            for (unsigned r = first; r < end; ++r) {
                const size_t i = (size_t)l*E + rank[(size_t)l*E+r];
                check(span[i] <= largest-used && fseeko(file, offset[i], SEEK_SET) == 0 &&
                      fread(data+used, 1, span[i], file) == span[i], "--expert-order: cannot read extent");
                if (record >= offset[i] && record - offset[i] < span[i])
                    moved = pos + used + (record - offset[i]);
                offset[i] = span[i] ? pos + used : 0;
                used += span[i];
            }
        check(fseeko(file, pos, SEEK_SET) == 0 && fwrite(data, 1, used, file) == used,
              "--expert-order: cannot write band");
        pos += used;
    }
    free(data);
    FILE *out = fopen(header, "w");
    check(out && pos == total, "--expert-order: cannot rewrite schedule");
    fwrite(text, 1, begin-text, out);
    write_expert_layout(file, out, moved, EXPERT_LAYOUT_RECORD_BYTES, W, F, L, E, offset, width);
    fwrite(after, 1, table-after, out);
    emit_expert_table(out, L, E, offset, width);
    fputs(uses, out);
    check(!ferror(out) && !fclose(out) && !fclose(file), "--expert-order: cannot finish snapshot");
    free(text), free(rank), free(width), free(hits), free(offset), free(span), free(k.matrix);
}

unsigned write_experts(const struct quantized_model *q, FILE *schedule, const char *path)
{
    const struct composition *c = q->values.model->composition;
    const struct collection k = collection_of(c);
    if (!k.op) {  // no experts: no expert file
        free(k.matrix);
        return 0;
    }
    const unsigned L = k.layers, E = k.experts;
    const size_t F = k.hidden, W = k.width, count = (size_t)L * E;
    const char *policy = getenv("MODELC_EXPERT_ORDER");
    const bool density = policy && !strcmp(policy, "miss-density");
    const bool locality = policy && !strcmp(policy, "locality");
    check(!policy || density || locality || !strcmp(policy, "frequency"), "MODELC_EXPERT_ORDER: frequency, locality or miss-density");
    unsigned *rank = checked_malloc(count * sizeof(*rank));  // rank[l * E + r]: layer l's r-th expert
    size_t *offset = checked_malloc(count * sizeof(*offset)), position = 0, slot = 0, record_at = SIZE_MAX;
    size_t *source = checked_malloc(count * sizeof(*source));  // each expert's place among its layer's codes
    unsigned *width = checked_malloc(count * sizeof(*width));
    bool projected = false;
    unsigned last = 0;  // the last layer with experts
    for (unsigned l = 0; l < L; ++l) {
        const size_t layer = (size_t)l * E;
        if (k.matrix[l] != SIZE_MAX) last = l;
        size_t at = 0;
        for (unsigned e = 0; e < E; ++e) {
            const unsigned b = width[layer + e] = q->expert_bits ? q->expert_bits[layer + e]
                                                  : k.matrix[l] == SIZE_MAX ? WIDTH_PRUNED : q->bits[k.matrix[l]];
            projected |= (b & EXPERT_PROJECTION_FORMAT_V1) != 0;
            source[layer + e] = at, at += expert_packed_bytes(W, F, k.matrices, b);
            rank[layer + e] = e;
        }
        if (q->expert_uses) ranked_uses = q->expert_uses + layer, qsort(rank + layer, E, sizeof(*rank), by_uses);
    }
    const char *profile = getenv("MODELC_EXPERT_LOCALITY");
    if (profile) {
        check(locality, "MODELC_EXPERT_LOCALITY requires MODELC_EXPERT_ORDER=locality");
        apply_locality(profile, L, E, rank, q->expert_uses, width, NULL);
    }
    struct expert_priority *order = NULL;
    if (density && q->expert_uses) {
        order = checked_malloc(count * sizeof(*order));
        bool observed = false;
        for (size_t r = 0; r < count; ++r) {
            const size_t entry = expert_in_round(rank, L, E, r);
            const unsigned b = width[entry];
            const size_t bytes = b >= 2 && !expert_has_ternary(b) ? expert_aligned(expert_packed_bytes(W, F, k.matrices, b)) : 0;  // no T1 in the prefix
            const uint32_t uses = q->expert_uses[entry];
            order[r] = (struct expert_priority){entry, r, bytes, uses};
            observed |= bytes && uses;
        }
        if (observed) qsort(order, count, sizeof(*order), by_miss_density);
        else free(order), order = NULL;
    }
    FILE *file = fopen(path, "wb");
    check(file, "lower: cannot write %s", path);
    static const uint8_t zeros[EXPERT_ALIGN];
    for (size_t r = 0; r < count; ++r) {
        // Preserve the resident set at each eight-rank boundary while grouping reads from one layer.
        size_t ordinal = r;
        if (locality) {
            const size_t first = r / L / 8 * 8, width_here = E-first < 8 ? E-first : 8;
            const size_t in_band = r - first * L;
            ordinal = (first + in_band % width_here) * L + in_band / width_here;
        }
        const size_t entry = order ? order[r].entry : expert_in_round(rank, L, E, ordinal);
        const unsigned l = (unsigned)(entry / E), b = width[entry];
        const size_t i = k.matrix[l], bytes = expert_packed_bytes(W, F, k.matrices, b);
        if (i == SIZE_MAX) {  // a layer without experts: nothing in the file
            offset[entry] = 0;
            continue;
        }
        const bool ternary = expert_has_ternary(b);
        const size_t extent = ternary ? expert_file_extent(W, F, k.matrices, b) : bytes;
        const size_t padded = expert_aligned(extent);
        if (projected && record_at == SIZE_MAX && expert_layout_padding(extent)) record_at = position + extent;
        const uint8_t *codes = q->packed[i] + source[entry];
        uint8_t *t1 = NULL;
        if (ternary) {  // each ternary matrix base-3, the others copied
            t1 = checked_malloc(extent);
            uint8_t *out = t1;
            for (unsigned which = 3 - k.matrices; which < 3; ++which) {
                const unsigned width = which == 2 ? expert_down_width(b) : expert_gate_width(b);
                const size_t rows = which == 2 ? W : F, columns = which == 2 ? F : W;
                if (width == WIDTH_TERNARY) t1_pack(codes, rows, columns, out);
                else memcpy(out, codes, pack_bytes(rows, columns, width));
                codes += pack_bytes(rows, columns, width), out += matrix_file_bytes(rows, columns, width);
            }
            codes = t1;
        }
        check(fwrite(codes, 1, extent, file) == extent && fwrite(zeros, 1, padded - extent, file) == padded - extent,
              "lower: write failed");
        free(t1);
        if (q->codes) {  // the codes file frees the expert's whole pages: one copy of the experts on disk, not two
            const off_t page = getpagesize(), start = (off_t)(q->codes_offset[i] + source[entry]);
            struct fpunchhole hole = {0, 0, (start + page - 1) / page * page, 0};
            hole.fp_length = (start + (off_t)bytes) / page * page - hole.fp_offset;
            check(hole.fp_length <= 0 || fcntl(q->codes_fd, F_PUNCHHOLE, &hole) == 0, "lower: cannot free the expert codes");
        }
        const size_t unpacked = ternary ? expert_aligned(padded + bytes - extent) : padded;
        offset[entry] = extent ? position : 0, position += padded;
        slot = padded > slot ? padded : slot, slot = unpacked > slot ? unpacked : slot;
        if (order || locality) quantized_release(q, i);  // the global order has no per-layer rounds to bound clean mappings
        else if (l == last)  // a round over the layers done: their code pages leave memory (codes in a file)
            for (unsigned j = 0; j <= last; ++j)
                if (k.matrix[j] != SIZE_MAX) quantized_release(q, k.matrix[j]);
    }
    if (projected) {
        const bool footer = record_at == SIZE_MAX;
        write_expert_layout(file, schedule, footer ? position : record_at, footer ? EXPERT_ALIGN : EXPERT_LAYOUT_RECORD_BYTES,
                            W, F, L, E, offset, width);
        if (footer) position += EXPERT_ALIGN;
    }
    check(fclose(file) == 0, "lower: cannot write %s", path);
    emit_moe_bounds(schedule, c);
    if (order) fputs("#define MODEL_EXPERT_MISS_DENSITY 1\n", schedule);
    fprintf(schedule, "#define MODEL_EXPERT_FILE_BYTES %zu\n#define MODEL_EXPERT_SLOT_BYTES %zu\n", position, slot);
    emit_expert_table(schedule, L, E, offset, width);
    fputs("static const unsigned model_expert_uses[MODEL_LAYERS][MODEL_EXPERTS] = {\n", schedule);
    for (unsigned l = 0; l < L; ++l) {
        fputs("    {", schedule);
        for (unsigned e = 0; e < E; ++e) fprintf(schedule, "%s%u", e ? ", " : "", q->expert_uses ? q->expert_uses[l * E + e] : 0);
        fputs("},\n", schedule);
    }
    fputs("};\n", schedule);
    bool low = false, ternary_projected = false, mx4 = false;  // pruned or ternary experts need router masking or T1 unpacking
    unsigned tags = 0;
    for (size_t i = 0; i < count; ++i) {
        low |= width[i] < 2 || expert_has_ternary(width[i]);
        ternary_projected |= expert_projection_version(width[i]) == EXPERT_PROJECTION_FORMAT_V2;
        mx4 |= width[i] == WIDTH_MX4;
        if (width[i] != WIDTH_PRUNED && width[i] != WIDTH_MX4) {  // MX4 has its own kernel (runtime/tech/mx4.h)
            const unsigned b = expert_compute_format(width[i]);
            tags |= neon_dispatch_tag(expert_gate_width(b)) | neon_dispatch_tag(expert_down_width(b));
        }
    }
    if (low) fputs("#define MODEL_EXPERT_LOW_WIDTHS 1\n", schedule);
    if (mx4) fputs("#define MODEL_EXPERT_MX4 1\n", schedule);
    if (projected) fputs("#ifndef EXPERT_PROJECTION_FORMAT_V1\n#error This expert sidecar requires projection format v1\n"
                         "#endif\n#define MODEL_EXPERT_PROJECTION_V1 1\n", schedule);
    if (ternary_projected) fputs("#ifndef EXPERT_PROJECTION_FORMAT_V2\n#error This expert sidecar requires projection format v2\n"
                                 "#endif\n#define MODEL_EXPERT_PROJECTION_V2 1\n", schedule);
    // The collection the expert-tier service serves (the capability record of the MoE technology: MODEL_EXPERTS
    // present, the tiers' settings apply).
    if (W != c->width) fprintf(schedule, "#define MODEL_EXPERT_WIDTH %zu\n", W);
    if (k.matrices != 3) fputs("#define MODEL_EXPERT_MATRICES 2\n", schedule);
    fprintf(schedule, "#define MODEL_EXPERT_COLLECTIONS 1\n#define MODEL_EXPERT_ENTRIES %zu\n"
                      "static const struct expert_collection model_collections[MODEL_EXPERT_COLLECTIONS] = {\n"
                      "    {%u, %u, %zu, 0, model_experts[0], model_expert_uses[0]},\n};\n", (size_t)L * E, L, E, F);
    free(order), free(rank), free(offset), free(source), free(width), free(k.matrix);
    return tags;
}

// ---- Generated driver ----
// lower writes, from the model's composition, schedule.h's per-block weight tables (one struct per block kind, a field
// per op that binds weights: its technology's row in runtime/native.c, attention_w or ffn_w, or a norm's offset), the
// prefetch plan (model_plan) and the Metal capability rule (MODEL_GPU), and forward.h: block_step as calls into the
// technology kernels (runtime/tech), the block's buffers and one static const per op instance. The generator reads
// the composition only, never a model_type; Unsupported operations fail here with the operation name.

struct offsets { size_t bias_q, bias_k, bias_v, q_norm, k_norm, pre_norm, post_norm, matrix[LAYER_MATRICES], router; };
enum { Q_, K_, V_, O_, GATE_, UP_, DOWN_ };  // index in layer_roles

// An op's name in C: block and op labels with anything but letters, digits and _ as _.
void c_name(char *out, size_t size, const char *a, const char *b)
{
    snprintf(out, size, b ? "%s_%s" : "%s", a, b);
    for (char *c = out; *c; ++c)
        if (!((*c >= 'a' && *c <= 'z') || (*c >= 'A' && *c <= 'Z') || (*c >= '0' && *c <= '9'))) *c = '_';
}

// Matrix phases an op adds to the prefetch plan: attention q/k/v and o, ffn gate/up and down, moe one entry of
// unknown matrices (its experts are known once routed).
static unsigned plan_phases(const struct op *o)
{
    return o->tech == TECH_ATTENTION || o->tech == TECH_FFN ? 2 : o->tech == TECH_MOE;
}

// The compositions the generated driver runs: the run list in stored-layer order without a loop, a sum residual, the
// prologue an embedding and the epilogue a norm and the readout; each block norm -> mixer -> write, repeated, with the
// mixers attention (grouped-query, RoPE, optional q/k/v biases and q/k norms), SwiGLU FFN or MoE. Fails naming the
// first thing the runtime lacks.
static void check_driver(const struct composition *c)
{
    check(!c->loop.passes && c->residual.kind == RESIDUAL_SUM, "lower: a loop or a block residual is not in the generated runtime yet");
    check(c->prologue_count == 1 && c->prologue[0].tech == TECH_EMBED, "lower: only an embedding before the first layer is in the runtime yet");
    check(c->epilogue_count == 2 && c->epilogue[0].tech == TECH_NORM && c->epilogue[1].tech == TECH_UNEMBED && !c->logit_cap,
          "lower: only a norm and the readout after the last layer are in the runtime yet");
    for (unsigned i = 0; i < c->run_count; ++i)
        check(c->run[i].layer == i && !c->run[i].pass && !c->run[i].control, "lower: the run list must apply the stored layers in order");
    for (unsigned b = 0; b < c->block_count; ++b) {
        const struct block *k = c->blocks + b;
        check(k->count && k->count % 3 == 0, "lower: block %s is not norm, op, write repeated", k->name);
        for (unsigned i = 0; i < k->count; i += 3) {
            const struct op *n = k->ops + i, *o = n + 1, *w = n + 2;
            check(n->tech == TECH_NORM && w->tech == TECH_WRITE && !w->p.write.partial && n->in[0] == BUFFER_CARRY
                      && o->in[0] == n->out[0] && w->in[0] == o->out[0],
                  "lower: block %s is not norm, op, write repeated (op %s)", k->name, o->label);
            check(o->tech == TECH_ATTENTION || o->tech == TECH_FFN || o->tech == TECH_MOE,
                  "lower: technology %s (op %s) is unsupported by this driver", tech_name(o->tech), o->label);
            check(o->tech != TECH_MOE || o->p.moe.score == SCORE_SOFTMAX, "lower: moe %s: the standard driver requires softmax routing", o->label);
            check(o->tech != TECH_MOE || !o->p.moe.shared_hidden, "lower: moe %s: a shared expert needs the general driver", o->label);
            if (o->tech == TECH_ATTENTION) {
                const struct attention_p *a = &o->p.attention;
                check(!a->q_gate_packed && !a->qk_norm_offset && rotary_dimensions(a) == a->head_dim,
                      "lower: attention %s: packed query/gate, offset norms or a rotary prefix need the general driver", o->label);
                check(a->inputs == 1 && !a->window && a->rope != ROPE_NONE && !a->taps && !a->d_rel && !a->qk_clip
                          && !a->log_floor && !a->value_norm,
                      "lower: attention %s: window, convolutions, relative bias, clips, log scaling, value norm or no RoPE are "
                      "not supported by this driver", o->label);
            }
        }
    }
}

// The Metal capability rule: prefill.metal and metal.m's layer loop are kernels for one combination, per layer RMS
// norm, attention (64- or 128-dimension heads, heads x head = width, q/k/v biases, no q/k norms), write, RMS norm,
// SwiGLU FFN, write, all layers of one block kind, the layer matrices at 2-6 or 8 bits. Each technology declares what
// its kernel takes; NULL when every op of the composition has one, else the first that does not. The last two rules are
// gpu_open's 32-bit weight offsets and `prepare`'s threadgroup scratch (prefill.metal: LARGEST halves and 32 floats in
// 32 KB): without them the binary announces a GPU path that gpu_open refuses.
enum { METAL_LARGEST = (32768 - 128) / 2 };
static size_t payload_bytes;  // the standard driver's weights, set before the rule is read; the general driver never passes it

static const char *metal_lacks(const struct composition *c, const unsigned *bits, size_t count)
{
    static char reason[160];
    if (c->loop.passes || c->residual.kind != RESIDUAL_SUM || c->prologue_count != 1 || c->epilogue_count != 2 || c->logit_cap)
        return "loop, block residual, embedding norm or logit cap";
    if (c->block_count != 1) return "more than one block kind";
    const struct block *k = c->blocks;
    static const enum tech loop[] = {TECH_NORM, TECH_ATTENTION, TECH_WRITE, TECH_NORM, TECH_FFN, TECH_WRITE};
    for (unsigned i = 0; i < k->count; ++i)
        if (i >= 6 || k->ops[i].tech != loop[i]) {
            snprintf(reason, sizeof(reason), "%s %s", tech_name(k->ops[i].tech), k->ops[i].label);
            return reason;
        }
    if (k->count != 6) return "a layer of other ops than norm, attention, write, norm, ffn, write";
    const struct attention_p *a = &k->ops[1].p.attention;
    for (unsigned l = 0; l < c->layers; ++l)
        if (op_binding(c, k->ops + 1, (int)l, SLOT_Q_NORM)->tensor || op_binding(c, k->ops + 1, (int)l, SLOT_K_NORM)->tensor)
            return "attention: q/k norms";
    if ((a->head_dim != 64 && a->head_dim != 128) || a->heads * a->head_dim != c->width)
        return "attention: heads other than 64 or 128 dimensions, or heads x head other than the width";
    const unsigned hidden = k->ops[4].p.ffn.hidden, largest = hidden > c->width ? hidden : c->width;
    if (largest > METAL_LARGEST) {
        snprintf(reason, sizeof(reason), "a width or FFN of %u values, over the kernels' %u", largest, (unsigned)METAL_LARGEST);
        return reason;
    }
    if (payload_bytes > UINT32_MAX) return "weights over 4 GiB";
    for (size_t i = 0; i < c->matrix_count && i < count; ++i)
        if (c->matrices[i].layer >= 0 && (bits[i] > 8 || !((1u << bits[i]) & 0x17c))) {
            if (bits[i] & QUANT_TABLE)  // prefill.metal has no table kernel: the CPU runs the binary (NEON, SME)
                snprintf(reason, sizeof(reason), "matrix %s in the table format (t%u)", c->matrices[i].label, bits[i] & ~QUANT_TABLE);
            else snprintf(reason, sizeof(reason), "matrix %s at %u bits", c->matrices[i].label, bits[i]);
            return reason;
        }
    return NULL;
}

static bool weighted_read(const struct composition *c, const struct op *op, int layer)
{
    if (op->tech != TECH_READ) return false;
    const struct binding *b = op_binding(c, op, layer, SLOT_READ_QUERIES);
    return b && b->tensor;
}

#include "../../runtime/metal_plan.h"

static void metal_plan(FILE *out, bool full, unsigned mask)
{
    fprintf(out, "#define MODEL_METAL_PLAN_VERSION 1\n#define MODEL_METAL_CPU_FALLBACK 1\n"
                 "#define MODEL_METAL_HAS_FULL_DRIVER %d\n#define MODEL_METAL_HAS_OPS %d\n"
                 "#define MODEL_METAL_OP_MASK %u\n", full, mask != 0, mask);
}

static void emit_metal(FILE *schedule, const struct composition *c, const unsigned *bits, size_t count, bool indexed)
{
    // The Metal kernels read their inputs as they are: products of rounded inputs (binding round_input) stay on the CPU.
    const bool rounded = composition_rounds_inputs(c);
    const char *lacks = rounded ? "E4M3 block inputs use CPU" : indexed ? "sparse index attention uses CPU" : metal_lacks(c, bits, count);
    fprintf(schedule, "#define MODEL_GPU %d\n#define MODEL_GPU_LACKS \"%s\"\n", !lacks, lacks ? lacks : "");
    if (!lacks) { metal_plan(schedule, true, 0); return; }
    if (rounded) { metal_plan(schedule, false, 0); return; }
    const bool general = lower_general_kind(c);
    bool residual = general && c->epilogue_count && weighted_read(c, c->epilogue, -1);
    bool hyper = general && c->epilogue_count && c->epilogue[0].tech == TECH_HYPER_READ;
    bool message = false, convolution = false, attention = false, expert = false, shared = false;
    for (unsigned a = 0; a < c->run_count; ++a) {
        const struct application *visit = c->run + a;
        const struct block *block = c->blocks + visit->block;
        for (unsigned i = 0; i < block->count; ++i) {
            const struct op *o = block->ops + i;
            residual |= general && weighted_read(c, o, (int)visit->layer);
            message |= general && o->tech == TECH_MESSAGE;
            convolution |= general && (o->tech == TECH_CONV || (o->tech == TECH_ATTENTION && o->p.attention.taps));
            attention |= general && o->tech == TECH_ATTENTION;
            expert |= o->tech == TECH_MOE;
            hyper |= general && o->tech == TECH_HYPER_READ;
            shared |= general && o->tech == TECH_MOE && o->p.moe.shared_hidden;
        }
    }
    // Indexed attention keeps selection, normalization and cache on CPU. Only ordered QK consumes the mask.
    const unsigned mask = (residual ? HYBRID_RESIDUAL : 0)
                        | (message ? HYBRID_MESSAGE | HYBRID_MESSAGE_FULL : 0)
                        | (message || attention || (indexed && expert) ? HYBRID_BF16 : 0)
                        | (convolution ? HYBRID_CONV : 0) | (expert ? HYBRID_EXPERT : 0)
                        | (shared ? HYBRID_SHARED : 0) | (hyper ? HYBRID_HYPER : 0)
                        | (attention ? HYBRID_ATTENTION | (indexed ? 0 : HYBRID_ATTENTION_FULL) : 0);
    metal_plan(schedule, false, mask);
    if (mask)
        fprintf(schedule, "#define MODEL_GPU_HYBRID 1\n#define MODEL_GPU_HYBRID_RESIDUAL %d\n#define MODEL_GPU_HYBRID_MESSAGE %d\n"
                          "#define MODEL_GPU_HYBRID_CONV %d\n#define MODEL_GPU_HYBRID_EXPERT %d\n#define MODEL_GPU_HYBRID_ATTENTION %d\n",
                residual, message, convolution, expert, attention);
}

void emit_gpu_rule(FILE *schedule, const struct composition *c, const unsigned *bits, size_t count)
{
    emit_metal(schedule, c, bits, count, false);
}

void emit_indexed_gpu_rule(FILE *schedule, const struct composition *c)
{
    emit_metal(schedule, c, NULL, 0, true);
}

// schedule.h: per block kind its weight struct and table, then the prefetch plan.
static unsigned write_tables(FILE *out, const struct quantized_model *q, const struct offsets *at, size_t head, unsigned head_bits,
                             size_t readout)
{
    const struct model *m = q->values.model;
    const struct composition *c = m->composition;
    unsigned tags = neon_dispatch_tag(head_bits);
    char name[96], field[96];
    for (unsigned b = 0; b < c->block_count; ++b) {
        const struct block *k = c->blocks + b;
        unsigned rows = 0;
        for (unsigned i = 0; i < c->run_count; ++i) rows += c->run[i].block == b;
        if (!rows) continue;
        c_name(name, sizeof(name), k->name, NULL);
        fprintf(out, "struct block_%s {", name);
        for (unsigned i = 0; i < k->count; ++i) {
            const struct op *o = k->ops + i;
            c_name(field, sizeof(field), o->label, NULL);
            if (o->tech == TECH_NORM) fprintf(out, " size_t %s;", field);
            else if (o->tech == TECH_ATTENTION) fprintf(out, " struct attention_w %s;", field);
            else if (o->tech == TECH_FFN) fprintf(out, " struct ffn_w %s;", field);
            else if (o->tech == TECH_MOE) fprintf(out, " struct moe_w %s;", field);
        }
        fprintf(out, " };\nstatic const struct block_%s blocks_%s[%u] = {\n", name, name, rows);
        for (unsigned a = 0; a < c->run_count; ++a) {
            if (c->run[a].block != b) continue;
            const unsigned l = c->run[a].layer;
            const struct offsets *o = at + l;
            const unsigned *bits = q->bits + 1 + (size_t)l * LAYER_MATRICES;
            fputs("    {", out);
            const char *comma = "";
            for (unsigned i = 0; i < k->count; ++i) {
                const struct op *op = k->ops + i;
                if (op->tech == TECH_NORM || op->tech == TECH_ATTENTION || op->tech == TECH_FFN || op->tech == TECH_MOE)
                    fputs(comma, out), comma = ", ";
                if (op->tech == TECH_NORM) {
                    const struct tensor *t = op_binding(c, op, (int)l, SLOT_NORM_WEIGHT)->tensor;
                    const bool pre = t && t == model_find(m, ROLE_ATTENTION_NORM, (int)l, -1);
                    check(pre || (t && t == model_find(m, ROLE_FFN_NORM, (int)l, -1)), "lower: norm %s of layer %u is not "
                          "a layer norm of the payload", op->label, l);
                    fprintf(out, "%zu", pre ? o->pre_norm : o->post_norm);
                } else if (op->tech == TECH_ATTENTION) {
                    tags |= neon_dispatch_tag(bits[Q_]) | neon_dispatch_tag(bits[K_])
                         | neon_dispatch_tag(bits[V_]) | neon_dispatch_tag(bits[O_]);
                    fprintf(out, "{{%zu, %u}, {%zu, %u}, {%zu, %u}, {%zu, %u}", o->matrix[Q_], bits[Q_], o->matrix[K_], bits[K_],
                            o->matrix[V_], bits[V_], o->matrix[O_], bits[O_]);
                    const size_t vectors[] = {o->bias_q, o->bias_k, o->bias_v, o->q_norm, o->k_norm};
                    for (int v = 0; v < 5; ++v) vectors[v] == SIZE_MAX ? fputs(", SIZE_MAX", out) : fprintf(out, ", %zu", vectors[v]);
                    fputs(", {0, 0}, SIZE_MAX, SIZE_MAX, SIZE_MAX, SIZE_MAX, SIZE_MAX, SIZE_MAX, SIZE_MAX, SIZE_MAX, SIZE_MAX}", out);
                } else if (op->tech == TECH_FFN) {
                    tags |= neon_dispatch_tag(bits[GATE_]) | neon_dispatch_tag(bits[UP_]) | neon_dispatch_tag(bits[DOWN_]);
                    fprintf(out, "{{%zu, %u}, {%zu, %u}, {%zu, %u}}", o->matrix[GATE_], bits[GATE_], o->matrix[UP_], bits[UP_],
                            o->matrix[DOWN_], bits[DOWN_]);
                } else if (op->tech == TECH_MOE) {
                    fprintf(out, "{%zu, SIZE_MAX}", o->router);
                }
            }
            fputs("},\n", out);
        }
        fputs("};\n", out);
    }
    unsigned plan = 1;
    for (unsigned a = 0; a < c->run_count; ++a)
        for (unsigned i = 0; i < c->blocks[c->run[a].block].count; ++i) plan += plan_phases(c->blocks[c->run[a].block].ops + i);
    fprintf(out, "#define MODEL_PLAN %u\nstatic const struct ahead model_plan[MODEL_PLAN] = {\n", plan);
    const size_t W = m->width, Q = (size_t)m->heads * m->head_dim, KV = (size_t)m->kv_heads * m->head_dim;
    for (unsigned a = 0; a < c->run_count; ++a) {
        const unsigned l = c->run[a].layer;
        const struct block *k = c->blocks + c->run[a].block;
        const struct offsets *o = at + l;
        const unsigned *bits = q->bits + 1 + (size_t)l * LAYER_MATRICES;
        for (unsigned i = 0; i < k->count; ++i) {
            const struct op *op = k->ops + i;
            if (op->tech == TECH_ATTENTION)
                fprintf(out, "    {3, {%zu, %zu, %zu}, %zu, {{%zu, %u}, {%zu, %u}, {%zu, %u}}, false},\n    {1, {%zu}, %zu, {{%zu, %u}}, false},\n",
                        Q, KV, KV, W, o->matrix[Q_], bits[Q_], o->matrix[K_], bits[K_], o->matrix[V_], bits[V_], W, Q,
                        o->matrix[O_], bits[O_]);
            else if (op->tech == TECH_FFN)
                fprintf(out, "    {2, {%u, %u}, %zu, {{%zu, %u}, {%zu, %u}}, true},\n    {1, {%zu}, %u, {{%zu, %u}}, false},\n",
                        op->p.ffn.hidden, op->p.ffn.hidden, W, o->matrix[GATE_], bits[GATE_], o->matrix[UP_], bits[UP_], W,
                        op->p.ffn.hidden, o->matrix[DOWN_], bits[DOWN_]);
            else if (op->tech == TECH_MOE) fputs("    {0},\n", out);
        }
    }
    fprintf(out, "    {1, {%zu}, %zu, {{%zu, %u}}, false},\n};\n", readout, W, head, head_bits);
    return tags;
}

// A call's plan entry inside a loop over layers [first, ...): per * (layer - first) + base.
static void plan_index(char *out, size_t size, unsigned per, unsigned first, unsigned base)
{
    if (per * first == base) snprintf(out, size, "%u * layer", per);
    else if (per * first < base) snprintf(out, size, "%u * layer + %u", per, base - per * first);
    else snprintf(out, size, "%u * (layer - %u) + %u", per, first, base);
}

static void write_workspace(FILE *f, const struct composition *c, bool reuse)
{
    // check_driver proved there is one mixer at a time. Attention stores KV before returning; the next mixer can
    // start after its pool phases have finished. The MoE prefetcher owns expert slots, not these activation arrays.
    bool mixer_reuse = true;
    for (unsigned b = 0; mixer_reuse && b < c->block_count; ++b) {
        const struct block *k = c->blocks + b;
        for (unsigned i = 1; i < k->count; i += 3)
            if (!lower_mixer_reuses_norm(k, i)) { mixer_reuse = false; break; }
    }
    fprintf(f, "\n#ifndef MODEL_REUSE_WORKSPACE\n#define MODEL_REUSE_WORKSPACE %d\n#endif\n"
               "#define DRIVER_REUSE_NORM_ROWS %d\n", reuse, mixer_reuse);
    fputs("struct driver_attention_scratch {\n"
          "    float query[BLOCK][MODEL_Q], mixed[BLOCK][MODEL_Q], key[BLOCK][MODEL_KV], value[BLOCK][MODEL_KV];\n"
          "};\n"
          "struct driver_ffn_scratch {\n"
          "    float hidden[BLOCK][MODEL_HIDDEN], up[BLOCK][MODEL_HIDDEN];\n"
          "};\n"
          "struct driver_workspace {\n"
          "    float x[BLOCK][MODEL_WIDTH];\n"
          "#if MODEL_REUSE_WORKSPACE && DRIVER_REUSE_NORM_ROWS\n"
          "    union { float normalized[BLOCK][MODEL_WIDTH], residual[BLOCK][MODEL_WIDTH]; };\n"
          "#else\n"
          "    float normalized[BLOCK][MODEL_WIDTH], residual[BLOCK][MODEL_WIDTH];\n"
          "#endif\n"
          "    float cosine[BLOCK][MODEL_HEAD_WIDTH / 2], sine[BLOCK][MODEL_HEAD_WIDTH / 2];\n"
          "#if MODEL_REUSE_WORKSPACE\n"
          "    union {\n"
          "#endif\n"
          "    struct driver_attention_scratch attention;\n"
          "    struct driver_ffn_scratch ffn;\n"
          "#if MODEL_REUSE_WORKSPACE\n"
          "    };\n"
          "#endif\n"
          "};\n"
          "// Static activation arrays only. The mapped weights, KV, temporary buffers and RSS are separate.\n"
          "enum {\n"
          "    DRIVER_ATTENTION_BYTES = sizeof(struct driver_attention_scratch),\n"
          "    DRIVER_FFN_BYTES = sizeof(struct driver_ffn_scratch),\n"
          "    DRIVER_WORKSPACE_SEPARATE_BYTES = sizeof(float) * BLOCK * (3 * MODEL_WIDTH + MODEL_HEAD_WIDTH)\n"
          "                                      + DRIVER_ATTENTION_BYTES + DRIVER_FFN_BYTES,\n"
          "    DRIVER_WORKSPACE_BYTES = sizeof(struct driver_workspace),\n"
          "    DRIVER_WORKSPACE_SAVED_BYTES = DRIVER_WORKSPACE_SEPARATE_BYTES - DRIVER_WORKSPACE_BYTES\n"
          "};\n"
          "_Static_assert(DRIVER_WORKSPACE_SAVED_BYTES == (MODEL_REUSE_WORKSPACE ?\n"
          "               (DRIVER_ATTENTION_BYTES < DRIVER_FFN_BYTES ? DRIVER_ATTENTION_BYTES : DRIVER_FFN_BYTES)\n"
          "               + (DRIVER_REUSE_NORM_ROWS ? sizeof(((struct driver_workspace *)0)->normalized) : 0) : 0),\n"
          "               \"driver workspace: unexpected scratch size\");\n", f);
}

// forward.h: the driver. A write's sum is applied by the next norm's per-token pass (norm_tokens), as one pool round.
static void write_forward(const struct composition *c, const char *path, bool gpu, bool reuse,
                          const struct driver_kernel_plan *kernels)
{
    FILE *f = fopen(path, "w");
    check(f, "lower: cannot write %s", path);
    char name[96], field[96], index[64];
    if (kernels->q4.count) emit_q4_forward(f, &kernels->q4);
    const bool emitted_rms = kernels->rms.tile.rows != 0;
    const char *norm = emitted_rms ? "emitted_norm_tokens" : "norm_tokens";
    fputs("// forward.h, generated by c2si lower from the model composition (src/ir/composition.h).\n"
          "// The driver calls technology kernels in runtime/tech, with the block's buffers and one static const\n"
          "// per op instance and each call's entry in the prefetch plan (schedule.h's model_plan)", f);
    fputs(emitted_rms ? ".\n" : "; no arithmetic.\n", f);
    if (emitted_rms) emit_rms_norm(f, &kernels->rms);
    for (unsigned b = 0; b < c->block_count; ++b)
        for (unsigned i = 0; i < c->blocks[b].count; ++i) {
            const struct op *o = c->blocks[b].ops + i;
            c_name(name, sizeof(name), c->blocks[b].name, o->label);
            if (o->tech == TECH_ATTENTION) {
                const struct attention_p *a = &o->p.attention;
                fprintf(f, "static const struct attention_c %s = {%u, %u, %u, 0, 0, 0, 0, 0, 0, 0, 0, 0, false, false, false, false};\n",
                        name, a->heads, a->kv_heads, a->head_dim);
                fprintf(f, "_Static_assert(%u * %u == MODEL_Q && %u * %u == MODEL_KV && %u == MODEL_HEAD_WIDTH, \"%s: the kernels' "
                           "buffers have the model's one attention shape\");\n", a->heads, a->head_dim, a->kv_heads, a->head_dim,
                        a->head_dim, name);
            } else if (o->tech == TECH_FFN) {
                fprintf(f, "static const struct ffn_c %s = {%u};\n", name, o->p.ffn.hidden);
                fprintf(f, "_Static_assert(%u == MODEL_HIDDEN, \"%s: the kernels' buffers have the model's one FFN width\");\n",
                        o->p.ffn.hidden, name);
            } else if (o->tech == TECH_MOE) {
                const struct moe_p *e = &o->p.moe;
                emit_moe(f, name, e, false, false);
                fprintf(f, "_Static_assert(%u <= MODEL_EXPERTS_PER_TOKEN && %u == MODEL_HIDDEN, \"%s: the routes' bound, and the rotation "
                           "tables have the model's one inner width\");\n", e->top_k, (e->hidden + QUANT_GROUP - 1) / QUANT_GROUP * QUANT_GROUP, name);
            }
        }
    write_workspace(f, c, reuse);
    fputs("\n// T <= BLOCK consecutive tokens from position through all layers; each matrix is read once for the whole block.\n"
          "// logits: NULL, or MODEL_READOUT values for the last token (all = false), or T rows of them.\n"
          "static void block_step(struct compiled_model *model, const unsigned *ids, unsigned T, unsigned position,\n"
          "                       float *logits, bool all)\n{\n"
          "    _Alignas(64) static struct driver_workspace work;\n"
          "    float (*x)[MODEL_WIDTH] = work.x, (*normalized)[MODEL_WIDTH] = work.normalized;\n"
          "    float (*residual)[MODEL_WIDTH] = work.residual;\n"
          "    float (*hidden)[MODEL_HIDDEN] = work.ffn.hidden, (*up)[MODEL_HIDDEN] = work.ffn.up;\n"
          "    check(T && T <= BLOCK, \"invalid block\");\n"
          "    step = (typeof(step)){.ids = ids, .position = position, .format = model->format, .frequency = model->work->frequency,\n"
          "                          .x = x, .normalized = normalized, .residual = residual, .query = work.attention.query,\n"
          "                          .mixed = work.attention.mixed, .key = work.attention.key, .value = work.attention.value,\n"
          "                          .cosine = work.cosine, .sine = work.sine, .hidden = hidden, .up = up};\n"
          "    per_token(step_embed, T);  // embed\n", f);
    bool pending = false;  // a write's sum not applied yet
    unsigned plan = 0, row[64] = {0};
    for (unsigned a = 0; a < c->run_count;) {
        const unsigned b = c->run[a].block, first = c->run[a].layer;
        unsigned end = a + 1;
        while (end < c->run_count && c->run[end].block == b) ++end;
        const struct block *k = c->blocks + b;
        unsigned per = 0;
        for (unsigned i = 0; i < k->count; ++i) per += plan_phases(k->ops + i);
        c_name(name, sizeof(name), k->name, NULL);
        check(b < 64, "lower: too many block kinds");
        fprintf(f, "    for (unsigned layer = %u; layer < %u; ++layer) {  // block %s\n", first, first + end - a, k->name);
        fprintf(f, "        const struct block_%s *w = blocks_%s + layer", name, name);  // the kind's table row
        if (row[b] != first) fprintf(f, row[b] < first ? " - %u" : " + %u", row[b] < first ? first - row[b] : row[b] - first);
        fputs(";\n", f);
        unsigned at = plan;
        for (unsigned i = 0; i < k->count; ++i) {
            const struct op *o = k->ops + i;
            c_name(field, sizeof(field), o->label, NULL);
            c_name(name, sizeof(name), k->name, o->label);
            plan_index(index, sizeof(index), per, first, at);
            const enum tech feed = o->tech == TECH_NORM && i + 1 < k->count ? k->ops[i + 1].tech : TECH_NORM;
            if (end == c->run_count && i && i + 3 == k->count && (feed == TECH_FFN || feed == TECH_MOE))
                fprintf(f, "        if (layer == %u) {  // every state is written: only the rows the readout needs go on\n"
                           "            const unsigned rows = last_rows(T, logits != NULL, all, %s);\n"
                           "            if (!rows) return;\n"
                           "            if (rows < T) {\n"
                           "                memmove(x, x + T - rows, rows * sizeof(*x));\n"
                           "                memmove(residual, residual + T - rows, rows * sizeof(*residual));\n"
                           "                T = rows;\n            }\n        }\n",
                        first + end - a - 1, feed == TECH_MOE ? "true" : "false");
            if (o->tech == TECH_NORM) {  // the first norm of the run's first layer has no write before it (pending)
                char add[32] = "true";
                if (!pending) snprintf(add, sizeof(add), i ? "false" : "layer > %u", first);
                fprintf(f, "        %s(T, %s, w->%s);  // the write before, then norm %s\n", norm, add, field, o->label);
                pending = false;
            } else if (o->tech == TECH_ATTENTION)
                fprintf(f, "        attention_layer(&%s, &w->%s, model, layer, T, position, %s);\n", name, field, index);
            else if (o->tech == TECH_FFN) fprintf(f, "        ffn_layer(&%s, &w->%s, T, %s);\n", name, field, index);
            else if (o->tech == TECH_MOE) {  // next: the next application's router (prefetch), in its block's table
                char after[224] = "NULL", next_block[96], next_field[96];
                const struct block *n = end < c->run_count ? c->blocks + c->run[end].block : NULL;
                for (unsigned j = 0; n && j < n->count; ++j)
                    if (n->ops[j].tech == TECH_MOE) {
                        c_name(next_block, sizeof(next_block), n->name, NULL), c_name(next_field, sizeof(next_field), n->ops[j].label, NULL);
                        snprintf(after, sizeof(after), "&blocks_%s[%u].%s", next_block, row[c->run[end].block], next_field);
                    }
                fprintf(f, "        moe_block(&%s, &w->%s, layer + 1 < %u ? &w[1].%s : %s, layer + 1, layer, normalized, T, residual, hidden, up, %s);\n",
                        name, field, first + end - a, field, after, index);
            }
            else if (o->tech == TECH_WRITE) pending = true;
            at += plan_phases(o);
        }
        fputs("    }\n", f);
        plan += per * (end - a), row[b] += end - a, a = end;
    }
    fprintf(f, "    norm_tokens(T, %s, SIZE_MAX);  // the last write; the output norm is the readout's\n"
               "    if (!logits) return;\n"
               "    unsigned first = all ? 0 : T - 1;\n"
               "    upcoming = pool_after(MODEL_PLAN - 1, 1);\n"
               "    readout_rows(x + first, T - first, logits);\n}\n", pending ? "true" : "false");
    if (gpu) {  // the capability rule held: one block kind, norm, attention, write, norm, ffn, write
        const struct block *k = c->blocks;
        char n0[64], n1[64], att[64], ffn[64];
        c_name(name, sizeof(name), k->name, NULL);
        c_name(n0, sizeof(n0), k->ops[0].label, NULL), c_name(att, sizeof(att), k->ops[1].label, NULL);
        c_name(n1, sizeof(n1), k->ops[3].label, NULL), c_name(ffn, sizeof(ffn), k->ops[4].label, NULL);
        fprintf(f, "\n#if GPU_PREFILL\n// metal.m's layer table: the Metal capability rule held (every op of the composition has a kernel).\n"
                   "static void gpu_weights(struct gpu_layer *layers)\n{\n"
                   "    for (unsigned layer = 0; layer < MODEL_LAYERS; ++layer) {\n"
                   "        const struct block_%s *w = blocks_%s + layer;\n"
                   "        const struct attention_w *a = &w->%s;\n        const struct ffn_w *f = &w->%s;\n"
                   "        layers[layer] = (struct gpu_layer){.q = {a->q.offset, a->q.bits}, .k = {a->k.offset, a->k.bits},\n"
                   "            .v = {a->v.offset, a->v.bits}, .o = {a->o.offset, a->o.bits}, .gate = {f->gate.offset, f->gate.bits},\n"
                   "            .up = {f->up.offset, f->up.bits}, .down = {f->down.offset, f->down.bits}, .bias_q = a->bias_q,\n"
                   "            .bias_k = a->bias_k, .bias_v = a->bias_v, .pre_norm = w->%s, .post_norm = w->%s};\n"
                   "    }\n}\n#endif\n", name, name, att, ffn, n0, n1);
    }
    if (kernels->q4.count) fputs("#endif\n", f);
    check(fclose(f) == 0, "lower: cannot write %s", path);
}

// Row from of a packed matrix (pack_matrix's tiles) to row to of another of the same shape and width: the unit, then per
// group the scale code, the zero and the row's 4-byte chunks of fields.
void copy_packed_row(const uint8_t *in, size_t from, uint8_t *out, size_t to, size_t groups, unsigned bits)
{
    const size_t group_bytes = 8 + 32 * (size_t)bits, tile_bytes = 8 + groups * group_bytes, i = from % 4, j = to % 4;
    const uint8_t *s = in + from / 4 * tile_bytes;
    uint8_t *d = out + to / 4 * tile_bytes;
    memcpy(d + 2 * j, s + 2 * i, 2);
    for (size_t g = 0; g < groups; ++g) {
        const uint8_t *sg = s + 8 + g * group_bytes;
        uint8_t *dg = d + 8 + g * group_bytes;
        dg[j] = sg[i], dg[4 + j] = sg[4 + i];
        for (size_t c = 0; c < 2 * (size_t)bits; ++c) memcpy(dg + 8 + 16 * c + 4 * j, sg + 8 + 16 * c + 4 * i, 4);
    }
}

static void copy_table_row(const uint8_t *in, size_t from, uint8_t *out, size_t to, size_t groups, unsigned bits)
{
    const size_t panel = TABLE_PANEL * (2 + groups * 8 * bits), i = from % TABLE_PANEL, j = to % TABLE_PANEL;
    const uint8_t *s = in + from / TABLE_PANEL * panel;
    uint8_t *d = out + to / TABLE_PANEL * panel;
    memcpy(d + 2 * j, s + 2 * i, 2);
    s += 2 * TABLE_PANEL, d += 2 * TABLE_PANEL;
    if (bits == 4) {
        for (size_t block = 0; block < groups * 16; ++block)
            memcpy(d + block * 64 + 2 * j, s + block * 64 + 2 * i, 2);
    } else {
        s += i / 4 * groups * 96, d += j / 4 * groups * 96;
        for (size_t g = 0; g < groups; ++g)
            for (size_t c = 0; c < 6; ++c)
                memcpy(d + g * 96 + c * 16 + 4 * (j % 4), s + g * 96 + c * 16 + 4 * (i % 4), 4);
    }
}

size_t append_readout(struct payload *p, const struct quantized_model *q, const struct readout_order *words)
{
    const struct composition *c = q->values.model->composition;
    const unsigned bits = q->bits[0];
    const size_t prefix = pack_prefix(bits);
    if (!words->ids) return append(p, q->packed[0], q->packed_bytes[0]) + prefix;
    check(words->padded <= c->vocab && pack_bytes(c->vocab, c->width, bits) == q->packed_bytes[0],
          "lower: vocabulary pruning requires a packed head with %u rows", c->vocab);
    const unsigned rows = c->tied ? c->vocab : words->padded;
    const size_t bytes = pack_bytes(rows, c->width, bits), groups = c->width / QUANT_GROUP;
    uint8_t *data = checked_malloc(bytes);
    memcpy(data, q->packed[0], prefix);
    for (unsigned row = 0; row < rows; ++row) {
        const unsigned id = row < words->vocab ? words->ids[row] : row;
        if (prefix) copy_table_row(q->packed[0] + prefix, id, data + prefix, row, groups, bits & ~QUANT_TABLE);
        else copy_packed_row(q->packed[0], id, data, row, groups, bits);
    }
    const size_t offset = append(p, data, bytes) + prefix;
    free(data);
    return offset;
}

void emit_readout(FILE *out, const struct readout_order *words, bool tied)
{
    if (!words->ids) return;
    fprintf(out, "#define MODEL_READOUT %u\n#define MODEL_EMBED_PERMUTED %d\nstatic const unsigned model_token_of[MODEL_READOUT] = {",
            words->count, tied ? 1 : 0);
    for (unsigned row = 0; row < words->count; ++row) fprintf(out, "%s%u", row ? "," : "", words->ids[row]);
    unsigned *row_of = checked_malloc(words->vocab * sizeof(unsigned));
    for (unsigned row = 0; row < words->vocab; ++row) row_of[words->ids[row]] = row;
    fputs("};\nstatic const unsigned model_row_of[MODEL_VOCAB] = {", out);
    for (unsigned id = 0; id < words->vocab; ++id) fprintf(out, "%s%u", id ? "," : "", row_of[id]);
    fputs("};\n", out);
    free(row_of);
}

bool lower_general_kind(const struct composition *c) { return c->residual.kind != RESIDUAL_SUM || c->loop.passes; }

void lower_check(const struct model *m)
{
    lower_general_check(m->composition);
    if (lower_general_kind(m->composition)) return;
    check(!model_find(m, ROLE_O_BIAS, 0, -1), "lower: output-projection biases are not in the runtime yet");
    check(m->head_dim % 64 == 0, "lower: the runtime needs a head dimension that is a multiple of 64 (%u)", m->head_dim);
    check(m->stop_count, "lower: no end-of-sequence token in the model's configuration");
    check_driver(m->composition);
}

static size_t lower_payload(const struct quantized_model *q, const char *schedule_path, const char *weights_path,
                           const bool *keep, struct file_hash **ple_hash, const struct ple_bundle *published)
{
    if (ple_hash) *ple_hash = NULL;
    const struct reference *r = &q->values;
    const struct model *m = r->model;
    const struct composition *c = m->composition;
    const char *plan = getenv("MODELC_MEMORY_PLAN");
    check(!plan || !strcmp(plan, "0") || !strcmp(plan, "1"), "MODELC_MEMORY_PLAN: expected 0 or 1");
    const bool reuse = plan && plan[0] == '1';
    const char *program = getenv("MODELC_BLOCK_PROGRAM");
    check(!program || !strcmp(program, "0") || !strcmp(program, "1"), "MODELC_BLOCK_PROGRAM: expected 0 or 1");
    check(!program || *program == '0' || lower_general_kind(c), "MODELC_BLOCK_PROGRAM requires the general block driver");
    const unsigned tile = q->bits[0] & QUANT_TABLE ? TABLE_PANEL : 4;
    struct readout_order words = {.count = c->readout, .vocab = c->readout};
    if (keep) {
        words.ids = checked_malloc(words.vocab * sizeof(*words.ids));
        words.count = 0;
        for (unsigned id = 0; id < words.vocab; ++id)
            if (keep[id]) words.ids[words.count++] = id;
        check(words.count != 0, "lower: vocabulary pruning would drop all tokens");
        for (unsigned row = words.count, id = 0; id < words.vocab; ++id)
            if (!keep[id]) words.ids[row++] = id;
    }
    words.padded = (words.count + tile - 1) / tile * tile;
    if (lower_general_kind(c)) {
        const size_t bytes = lower_general(q, schedule_path, weights_path, &words, reuse, ple_hash, published);
        free(words.ids);
        return bytes;
    }
    lower_check(m);
    const size_t W = m->width, Q = (size_t)m->heads * m->head_dim, KV = (size_t)m->kv_heads * m->head_dim;
    // MoE: every layer sparse (write_experts checks it), so the runtime's MODEL_HIDDEN is the experts' width.
    const unsigned hidden = m->experts ? m->expert_hidden : m->hidden;
    const struct driver_kernel_plan kernels = plan_driver_kernels(W, Q, hidden, RMS_WEIGHTS_F16);

    // Sort the payload by (layer, name) to keep offsets comparable with the q70 layout.
    struct payload p = {fopen(weights_path, "wb"), 0};
    check(p.file, "lower: cannot write %s", weights_path);
    const size_t norm = append_fp16(&p, r->final_norm, W);
    const size_t word = append_readout(&p, q, &words);
    quantized_release(q, 0);
    struct offsets *at = checked_malloc(m->layers * sizeof(*at));
    for (unsigned l = 0; l < m->layers; ++l) {
        const struct reference_layer *y = reference_layer(r, l);  // a mapped model widens it from the codes
        const size_t base = 1 + (size_t)l * LAYER_MATRICES;
        struct offsets *o = at + l;
        o->bias_k = y->k_bias ? append_fp16(&p, y->k_bias, KV) : SIZE_MAX;
        o->bias_q = y->q_bias ? append_fp16(&p, y->q_bias, Q) : SIZE_MAX;
        o->bias_v = y->v_bias ? append_fp16(&p, y->v_bias, KV) : SIZE_MAX;
        static const int sorted[] = {DOWN_, GATE_, K_, O_};
        for (int i = m->experts ? 2 : 0; i < 4; ++i)
            o->matrix[sorted[i]] = append(&p, q->packed[base + sorted[i]], q->packed_bytes[base + sorted[i]]) + pack_prefix(q->bits[base + sorted[i]]);
        if (m->experts) {  // the router; the experts go to the expert file (write_experts)
            o->router = append_fp16(&p, y->router.data, (size_t)m->experts * W);
            o->matrix[GATE_] = o->matrix[UP_] = o->matrix[DOWN_] = 0;
        }
        o->post_norm = append_fp16(&p, y->ffn_norm, W);
        o->pre_norm = append_fp16(&p, y->attention_norm, W);
        static const int rest[] = {Q_, UP_, V_};
        for (int i = 0; i < 3; ++i)
            if (!m->experts || rest[i] != UP_)
                o->matrix[rest[i]] = append(&p, q->packed[base + rest[i]], q->packed_bytes[base + rest[i]]) + pack_prefix(q->bits[base + rest[i]]);
        o->q_norm = y->q_norm ? append_fp16(&p, y->q_norm, m->head_dim) : SIZE_MAX;
        o->k_norm = y->k_norm ? append_fp16(&p, y->k_norm, m->head_dim) : SIZE_MAX;
        reference_release(r, l);
        for (int k = 0; k < LAYER_MATRICES; ++k) quantized_release(q, base + (size_t)k);
    }
    // A separate head: the embedding is the last matrix.
    const size_t embedding = m->tied_embeddings ? word : append(&p, q->packed[q->count - 1], q->packed_bytes[q->count - 1]) + pack_prefix(q->bits[q->count - 1]);
    const unsigned embedding_bits = q->bits[m->tied_embeddings ? 0 : q->count - 1];
    check(fclose(p.file) == 0, "lower: cannot write %s", weights_path);

    FILE *out = fopen(schedule_path, "w");
    check(out, "lower: cannot write %s", schedule_path);
    if (kernels.q4.count) fputs("#define MODEL_EMITTED_Q4 1\n", out);
    // Dynamic YaRN (compose.c): the runtime's tables per scale, and the context they reach.
    const struct attention_p *yarn = NULL;
    for (unsigned b = 0; b < m->composition->block_count; ++b)
        for (unsigned i = 0; i < m->composition->blocks[b].count; ++i) {
            const struct op *o = m->composition->blocks[b].ops + i;
            if (o->tech == TECH_ATTENTION && o->p.attention.yarn_original && !yarn) yarn = &o->p.attention;
        }
    double scales[8];
    unsigned scale_count = 0;
    for (double s = 2; yarn && scale_count < 8 && yarn_scale(yarn, (size_t)(s * yarn->yarn_original)) == s; s *= 2)
        scales[scale_count++] = s;
    if (yarn && scale_count < 8 && yarn->yarn_factor > (scale_count ? scales[scale_count - 1] : 1))
        scales[scale_count++] = yarn->yarn_factor;  // a factor that is not a power of two: the last scale
    const double reach = yarn ? yarn->yarn_original * (scale_count ? scales[scale_count - 1] : 1) : 0;
    const unsigned context = reach > m->context ? (unsigned)reach : m->context;
    fprintf(out, "#define MODEL_WIDTH %u\n#define MODEL_HIDDEN %u\n#define MODEL_HEADS %u\n#define MODEL_KV_HEADS %u\n"
                 "#define MODEL_HEAD_WIDTH %u\n#define MODEL_Q %zu\n#define MODEL_KV %zu\n#define MODEL_LAYERS %u\n"
                 "#define MODEL_VOCAB %u\n#define MODEL_CONTEXT %u\n",
            m->width, hidden, m->heads, m->kv_heads, m->head_dim, Q, KV, m->layers, words.vocab, context);
    fprintf(out, "#define MODEL_NORM_EPS %.9ef\n#define MODEL_ATTENTION_SCALE %.9ef\n",
            m->norm_eps, 1 / sqrt((double)m->head_dim));
    fprintf(out, "#define OPERAND_BYTES %zu\n", p.position);
    signs(out, "WIDTH", "width", W);
    signs(out, "HIDDEN", "hidden", hidden);
    if (Q != W && Q != hidden) signs(out, "Q", "q", Q);
    // Rotary frequencies per dimension pair, scaling included (model_rope_frequency).
    fputs("static const float model_frequency[MODEL_HEAD_WIDTH / 2] = {", out);
    for (unsigned i = 0; i < m->head_dim / 2; ++i) fprintf(out, "%s%.9ef", i ? ", " : "", (float)model_rope_frequency(m, i));
    fputs("};\n", out);
    if (scale_count) {  // per scale: the frequencies and the attention factor (cos and sin times it)
        fprintf(out, "#define MODEL_YARN_ORIGINAL %u\n#define MODEL_YARN_SCALES %u\nstatic const float model_yarn_scale[] = {",
                (unsigned)yarn->yarn_original, scale_count);
        for (unsigned k = 0; k < scale_count; ++k) fprintf(out, "%s%.9ef", k ? ", " : "", scales[k]);
        fputs("};\nstatic const float model_yarn_gain[] = {", out);
        for (unsigned k = 0; k < scale_count; ++k) fprintf(out, "%s%.9ef", k ? ", " : "", (float)yarn_attention(scales[k]));
        fputs("};\nstatic const float model_yarn_frequency[][MODEL_HEAD_WIDTH / 2] = {", out);
        for (unsigned k = 0; k < scale_count; ++k) {
            fputs(k ? "}, {" : "{", out);
            for (unsigned i = 0; i < m->head_dim / 2; ++i) fprintf(out, "%s%.9ef", i ? ", " : "", (float)yarn_frequency(yarn, scales[k], i));
        }
        fputs("}};\n", out);
    }
    fputs("static const unsigned model_stop_ids[] = {", out);
    for (unsigned i = 0; i < m->stop_count; ++i) fprintf(out, "%s%u", i ? ", " : "", m->stop_ids[i]);
    fputs("};\n", out);
    emit_readout(out, &words, c->tied);
    free(words.ids);
    fprintf(out, "static const struct weight embedding = {%zu, %u}, head = {%zu, %u};\n", embedding, embedding_bits, word,
            q->bits[0]);
    fprintf(out, "static const size_t output_norm = %zu;\n", norm);
    unsigned tags = write_tables(out, q, at, word, q->bits[0], words.padded) | neon_dispatch_tag(embedding_bits);
    payload_bytes = p.position;
    const char *lacks = metal_lacks(m->composition, q->bits, q->count);
    emit_gpu_rule(out, m->composition, q->bits, q->count);
    char *forward = path_sibling(schedule_path, "forward.h");
    write_forward(m->composition, forward, !lacks, reuse, &kernels);
    free(forward);
    char *experts_path = checked_malloc(strlen(weights_path) + sizeof(".experts"));
    strcat(strcpy(experts_path, weights_path), ".experts");
    if (m->experts) {
        tags |= write_experts(q, out, experts_path);  // per expert its offset in the expert file and width
        emit_expert_schedule(out, c, plan_phases);
    } else {
        remove(experts_path);
    }
    free(experts_path);
    emit_neon_dispatch(out, tags);
    check(fclose(out) == 0, "lower: cannot write %s", schedule_path);
    free(at);
    return p.position;
}

size_t lower_with_ple_hash(const struct quantized_model *q, const char *schedule_path, const char *weights_path,
                           const bool *keep, struct file_hash **ple_hash)
{
    return lower_payload(q, schedule_path, weights_path, keep, ple_hash, NULL);
}

size_t lower_staged_payload(const struct quantized_model *q, const char *schedule_path, const char *weights_path,
                            const struct ple_bundle *published)
{
    check(lower_general_kind(q->values.model->composition), "lower-stages: expected the general driver");
    return lower_payload(q, schedule_path, weights_path, NULL, NULL, published);
}

size_t lower(const struct quantized_model *q, const char *schedule_path, const char *weights_path, const bool *keep)
{
    return lower_with_ple_hash(q, schedule_path, weights_path, keep, NULL);
}
