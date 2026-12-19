// Check the writer with synthetic packed experts and streamed codes; no checkpoint.
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <limits.h>
#include <unistd.h>

#include "../src/common/util.h"
#include "../src/lower/expert_order.h"
#include "../src/lower/lower.h"
#include "../src/quant/quant.h"
#include "../runtime/expert_layout.h"

enum { LAYERS = 2, EXPERTS = 4, WIDTH = 256, HIDDEN = 128, PAGE = 16384, N = LAYERS * EXPERTS };
static unsigned widths[N] = {4, 2, WIDTH_TERNARY, WIDTH_PRUNED, 4, 2, QUANT_TABLE | 3, 2};
static const uint32_t observed[N] = {72, 60, 99, 0, 50, 36, 6, 2};

struct layout {
    char *bytes;
    size_t size, offset[N], extent[N], slot, record_at;
    unsigned char record[EXPERT_LAYOUT_RECORD_BYTES];
    bool ranked;
};

static size_t padded(size_t size, size_t page) { return (size + page - 1) / page * page; }

static size_t packed(unsigned b, unsigned hidden)
{
    return 2 * pack_bytes(hidden, WIDTH, expert_gate_width(b)) + pack_bytes(WIDTH, hidden, expert_down_width(b));
}

// An expert as the extent holds it: each ternary matrix base-3, the others as they are.
static size_t file_bytes(unsigned b, unsigned hidden)
{
    const unsigned gate = expert_gate_width(b), down = expert_down_width(b);
    return 2 * (gate == WIDTH_TERNARY ? t1_bytes(hidden, WIDTH) : pack_bytes(hidden, WIDTH, gate))
           + (down == WIDTH_TERNARY ? t1_bytes(WIDTH, hidden) : pack_bytes(WIDTH, hidden, down));
}

// Ternary codes (all 1) in the 2-bit layout for one matrix.
static void ternary_matrix(unsigned rows, unsigned columns, uint8_t *out)
{
    uint8_t *codes = malloc((size_t)rows * columns);
    float *unit = malloc(rows * sizeof(float)), *offset = malloc((size_t)rows * columns / QUANT_GROUP * sizeof(float));
    float *scale = malloc((size_t)rows * columns / QUANT_GROUP * sizeof(float));
    memset(codes, 1, (size_t)rows * columns);
    for (unsigned r = 0; r < rows; ++r) unit[r] = 1;
    for (size_t g = 0; g < (size_t)rows * columns / QUANT_GROUP; ++g) offset[g] = -1, scale[g] = 1;
    pack_matrix(codes, unit, offset, scale, rows, columns, WIDTH_TERNARY, out);
    free(codes), free(unit), free(offset), free(scale);
}

// Quantized codes of an expert with the matrices of format b: ternary ones valid trits, the others bytes of fill.
static void fill_expert(unsigned b, unsigned hidden, uint8_t fill, uint8_t *out)
{
    for (unsigned which = 0; which < 3; ++which) {
        const unsigned width = which == 2 ? expert_down_width(b) : expert_gate_width(b);
        const unsigned rows = which == 2 ? WIDTH : hidden, columns = which == 2 ? hidden : WIDTH;
        if (width == WIDTH_TERNARY) ternary_matrix(rows, columns, out);
        else memset(out, fill, pack_bytes(rows, columns, width));
        out += pack_bytes(rows, columns, width);
    }
}

static void fill_ternary(uint8_t *out)
{
    uint8_t codes[WIDTH * HIDDEN];
    float unit[WIDTH], offset[WIDTH * HIDDEN / QUANT_GROUP], scale[WIDTH * HIDDEN / QUANT_GROUP];
    memset(codes, 1, sizeof(codes));
    for (unsigned r = 0; r < WIDTH; ++r) unit[r] = 1;
    for (size_t g = 0; g < sizeof(offset) / sizeof(*offset); ++g) offset[g] = -1, scale[g] = 1;
    const size_t part = pack_bytes(HIDDEN, WIDTH, WIDTH_TERNARY);
    pack_matrix(codes, unit, offset, scale, HIDDEN, WIDTH, WIDTH_TERNARY, out);
    pack_matrix(codes, unit, offset, scale, HIDDEN, WIDTH, WIDTH_TERNARY, out + part);
    pack_matrix(codes, unit, offset, scale, WIDTH, HIDDEN, WIDTH_TERNARY, out + 2 * part);
}

static char *write_order(const char *work)
{
    char *profile = path_join(work, "test-order.XXXXXX");
    int profile_fd = mkstemp(profile);
    uint32_t record[2 + 3*N] = {LAYERS, EXPERTS};
    for (unsigned i = 0; i < N; ++i) {
        const unsigned e = i ^ 1;
        record[2+3*i] = e % EXPERTS, record[3+3*i] = observed[e], record[4+3*i] = widths[e];
    }
    assert(profile_fd >= 0 && write(profile_fd, "C2SIORD1", 8) == 8 &&
           write(profile_fd, record, sizeof(record)) == sizeof(record) && !close(profile_fd));
    return profile;
}

static struct layout write_layout(const char *work, const char *policy, bool counts, unsigned hidden)
{
    const unsigned bindings = SLOT_READ_QUERIES - SLOT_ROUTER;
    struct binding binding[LAYERS][SLOT_COUNT] = {0};
    struct binding *rows[] = {binding[0], binding[1]};
    unsigned kind[LAYERS] = {0};
    struct op moe = {.tech = TECH_MOE, .p.moe = {.experts = EXPERTS, .top_k = 2, .hidden = hidden}};
    struct block block = {.ops = &moe, .count = 1, .bindings = bindings, .name = "fixture"};
    struct matrix_entry matrices[] = {
        {.layer = -1},
        {.layer = 0, .binding = binding[0] + SLOT_EXPERT_GATE - SLOT_ROUTER},
        {.layer = 1, .binding = binding[1] + SLOT_EXPERT_GATE - SLOT_ROUTER},
    };
    struct composition c = {.width = WIDTH, .layers = LAYERS, .tied = true,
                            .blocks = &block, .block_count = 1, .block_of = kind, .bindings = rows,
                            .matrices = matrices, .matrix_count = 3};
    struct model model = {.composition = &c};
    uint32_t uses[N] = {0, 0, 99};  // even a hot T1 cannot become a prefix hit
    if (counts) memcpy(uses, observed, sizeof(uses));

    size_t codes_offset[3] = {0}, sizes[3] = {0}, total = 0;
    for (unsigned l = 0; l < LAYERS; ++l) {
        codes_offset[l + 1] = total;
        for (unsigned e = 0; e < EXPERTS; ++e) sizes[l + 1] += packed(widths[l * EXPERTS + e], hidden);
        total += padded(sizes[l + 1], (size_t)getpagesize());
    }
    char *codes_path = path_join(work, "test-expert-codes.XXXXXX");
    const int fd = mkstemp(codes_path);
    assert(fd >= 0 && !unlink(codes_path) && !ftruncate(fd, (off_t)total));
    free(codes_path);
    uint8_t *codes = mmap(NULL, total, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    assert(codes != MAP_FAILED);
    uint8_t *codes_of[] = {NULL, codes + codes_offset[1], codes + codes_offset[2]};
    for (unsigned l = 0; l < LAYERS; ++l) {
        uint8_t *out = codes_of[l + 1];
        for (unsigned e = 0; e < EXPERTS; ++e) {
            const unsigned id = l * EXPERTS + e, b = widths[id];
            const size_t size = packed(b, hidden);
            if (expert_has_ternary(b)) fill_expert(b, hidden, (uint8_t)(0x20 + id), out);
            else memset(out, 0x20 + (int)id, size);
            out += size;
        }
    }
    struct quantized_model q = {.values.model = &model, .count = 3, .expert_bits = widths, .expert_uses = uses,
                                .packed = codes_of, .packed_bytes = sizes, .codes = codes, .codes_bytes = total,
                                .codes_fd = fd, .codes_offset = codes_offset};
    char *sidecar = path_join(work, "test-expert.extents"), *header = path_join(work, "test-expert.schedule");
    FILE *schedule = fopen(header, "w");
    const bool repack = policy && !strcmp(policy, "repack");
    if (repack) policy = "frequency";
    assert(schedule && !(policy ? setenv("MODELC_EXPERT_ORDER", policy, 1) : unsetenv("MODELC_EXPERT_ORDER")));
    const unsigned tags = write_experts(&q, schedule, sidecar);
    const bool projected = (widths[N - 1] & EXPERT_PROJECTION_FORMAT_V1) != 0;
    const bool plain3 = expert_gate_width(widths[N - 1]) == 3 || expert_down_width(widths[N - 1]) == 3;
    const bool ternary_projection = projected && expert_has_ternary(widths[N - 1]);
    if (hidden == HIDDEN)
        assert(tags == ((1u << 2) | (1u << 4) | (1u << (QUANT_TABLE | 3)) | (plain3 ? 1u << 3 : 0)));
    assert(!fclose(schedule) && !munmap(codes, total) && !close(fd));

    if (repack) {
        char *profile = write_order(work);
        char sha[65], pin[4096], absolute[PATH_MAX];
        assert(realpath(profile, absolute));
        sha256_file(profile, sha);
        assert(snprintf(pin, sizeof(pin), "%s:%s", sha, absolute) < (int)sizeof(pin));
        struct stat st;
        assert(!stat(sidecar, &st));
        reorder_staged_experts(&c, sidecar, header, pin, st.st_size);
        assert(!unlink(profile));
        free(profile);
    }
    struct layout out = {.record_at = SIZE_MAX};
    out.bytes = read_text(sidecar, &out.size);
    char *text = read_text(header, NULL);
    out.ranked = strstr(text, "#define MODEL_EXPERT_MISS_DENSITY 1\n") != NULL;
    const char *slots = strstr(text, "#define MODEL_EXPERT_SLOT_BYTES ");
    assert(slots && sscanf(slots, "#define MODEL_EXPERT_SLOT_BYTES %zu", &out.slot) == 1);
    assert((strstr(text, "#define MODEL_EXPERT_LOW_WIDTHS 1\n") != NULL) == (hidden == HIDDEN));
    assert((strstr(text, "#define MODEL_EXPERT_PROJECTION_V1 1\n") != NULL) == projected);
    assert((strstr(text, "#define MODEL_EXPERT_PROJECTION_V2 1\n") != NULL) == ternary_projection);
    const char *record = strstr(text, "#define MODEL_EXPERT_LAYOUT_OFFSET ");
    assert((record != NULL) == projected);
    if (record) {
        assert(sscanf(record, "#define MODEL_EXPERT_LAYOUT_OFFSET %zu", &out.record_at) == 1);
        const char *values = strchr(strstr(record, "model_expert_layout_record[]"), '{') + 1;
        for (size_t j = 0; j < sizeof(out.record); ++j) {
            unsigned byte;
            int n;
            assert(sscanf(values, "%u%n", &byte, &n) == 1 && byte <= 255);
            out.record[j] = (unsigned char)byte;
            values += n + 1;
        }
        assert(!memcmp(out.record, EXPERT_LAYOUT_MAGIC, sizeof(EXPERT_LAYOUT_MAGIC) - 1));
        int cached = open(sidecar, O_RDONLY), reads = open(sidecar, O_RDONLY);
        assert(cached >= 0 && reads >= 0 && expert_layout_matches(reads, cached, (off_t)out.record_at, out.record));
        assert(!close(cached) && !close(reads));
    }
    const char *line = strstr(text, "static const struct weight model_experts[");
    assert(line);
    for (unsigned l = 0; l < LAYERS; ++l) {
        line = strchr(line, '\n') + 1;
        const char *pair = strchr(line, '{') + 1;
        for (unsigned e = 0; e < EXPERTS; ++e) {
            const unsigned id = l * EXPERTS + e;
            unsigned bits;
            int consumed;
            assert(sscanf(pair, "{%zu, %u}%n", &out.offset[id], &bits, &consumed) == 2 && bits == widths[id]);
            pair += consumed + (e + 1 < EXPERTS ? 2 : 0);
            const size_t raw = expert_has_ternary(bits) ? file_bytes(bits, HIDDEN) : packed(bits, hidden);
            out.extent[id] = padded(raw, PAGE);
            assert(out.offset[id] % PAGE == 0 && out.offset[id] + out.extent[id] <= out.size);
            const char *extent = out.bytes + out.offset[id];
            if (bits >= 2 && !expert_has_ternary(bits))
                for (size_t j = 0; j < raw; ++j) assert((uint8_t)extent[j] == 0x20 + id);
            for (size_t j = raw; j < out.extent[id]; ++j) {
                const size_t at = out.offset[id] + j;
                if (at >= out.record_at && at - out.record_at < sizeof(out.record)) continue;
                assert(!extent[j]);
            }
            if (bits == WIDTH_PRUNED) assert(!out.offset[id] && !out.extent[id]);
        }
    }
    assert(!unlink(sidecar) && !unlink(header));
    free(text), free(sidecar), free(header);
    return out;
}

static void check_equal_bytes(const char *work)
{
    widths[N - 1] = expert_projection_v1(2, 4);
    struct layout a = write_layout(work, NULL, true, HIDDEN);
    widths[N - 1] = expert_projection_v1(3, 2);
    struct layout b = write_layout(work, NULL, true, HIDDEN);
    assert(a.size == b.size && a.record_at == b.record_at);
    assert(memcmp(a.record, b.record, sizeof(a.record)));
    assert(!memcmp(a.offset, b.offset, sizeof(a.offset)) && !memcmp(a.extent, b.extent, sizeof(a.extent)));
    char *path = path_join(work, "test-expert-swap.XXXXXX");
    const int fd = mkstemp(path);
    assert(fd >= 0 && !unlink(path) && write(fd, b.bytes, b.size) == (ssize_t)b.size);
    assert(expert_layout_matches(fd, fd, (off_t)b.record_at, b.record));
    assert(!expert_layout_matches(fd, fd, (off_t)a.record_at, a.record));
    assert(!close(fd));
    free(path), free(a.bytes), free(b.bytes);

    // At width 256 and hidden width 1152, every (2,4) extent is exactly page-aligned.
    for (unsigned i = 0; i < N; ++i) widths[i] = expert_projection_v1(2, 4);
    a = write_layout(work, NULL, false, 1152);
    assert(a.slot == packed(widths[0], 1152) && a.slot % PAGE == 0);
    assert(a.record_at == N * a.slot && a.size == a.record_at + PAGE);
    free(a.bytes);
}

// A ternary matrix in either position of a projection: base-3 for it, the bytes as they are for the affine matrices,
// and a slot that holds the unpacked 2-bit layout past the extent. Plans without one keep their sidecar and macros.
static void check_ternary_projection(const char *work)
{
    const unsigned base[N] = {4, 2, WIDTH_TERNARY, WIDTH_PRUNED, 4, 2, QUANT_TABLE | 3, 4};
    memcpy(widths, base, sizeof(base));
    struct layout plain = write_layout(work, "frequency", true, HIDDEN);
    const unsigned formats[] = {expert_projection_v1(WIDTH_TERNARY, 3), expert_projection_v1(3, WIDTH_TERNARY),
                                expert_projection_v1(WIDTH_TERNARY, 2), expert_projection_v1(4, WIDTH_TERNARY)};
    assert(expert_projection_version(formats[0]) == EXPERT_PROJECTION_FORMAT_V2 && expert_projection_version(3) == 0);
    assert(expert_projection_version(expert_projection_v1(2, 3)) == 1 && expert_projection_v1(WIDTH_TERNARY, WIDTH_TERNARY) == 1);
    for (unsigned f = 0; f < sizeof(formats) / sizeof(*formats); ++f) {
        const unsigned b = formats[f];
        widths[N - 1] = b;
        struct layout x = write_layout(work, "frequency", true, HIDDEN);
        const unsigned gate = expert_gate_width(b), down = expert_down_width(b);
        assert(gate != down && (gate == WIDTH_TERNARY) != (down == WIDTH_TERNARY));
        // File extent: per matrix, below the 2-bit extent of the same expert and above the all-T1 one.
        assert(file_bytes(b, HIDDEN) < packed(b, HIDDEN) && file_bytes(b, HIDDEN) > 2 * t1_bytes(HIDDEN, WIDTH) + t1_bytes(WIDTH, HIDDEN));
        assert(x.extent[N - 1] == padded(file_bytes(b, HIDDEN), PAGE));
        // The unpacked expert plus the alignment fits the slot, and the other experts are as in the scalar plan.
        assert(x.slot >= padded(x.extent[N - 1] + packed(b, HIDDEN) - file_bytes(b, HIDDEN), PAGE) && x.slot >= plain.slot);
        for (unsigned i = 0; i + 1 < N; ++i) assert(x.offset[i] == plain.offset[i] && x.extent[i] == plain.extent[i]);
        // The ternary matrices are the base-3 of the compute layout, the affine one is the plain bytes.
        const uint8_t *at = (const uint8_t *)x.bytes + x.offset[N - 1];
        uint8_t *codes = malloc(packed(b, HIDDEN)), *t1 = malloc(file_bytes(b, HIDDEN)), *expect = t1;
        fill_expert(b, HIDDEN, (uint8_t)(0x20 + N - 1), codes);
        const uint8_t *in = codes;
        for (unsigned which = 0; which < 3; ++which) {
            const unsigned width = which == 2 ? down : gate, rows = which == 2 ? WIDTH : HIDDEN, columns = which == 2 ? HIDDEN : WIDTH;
            if (width == WIDTH_TERNARY) t1_pack(in, rows, columns, expect), expect += t1_bytes(rows, columns);
            else memcpy(expect, in, pack_bytes(rows, columns, width)), expect += pack_bytes(rows, columns, width);
            in += pack_bytes(rows, columns, width);
        }
        assert(!memcmp(at, t1, file_bytes(b, HIDDEN)));
        free(codes), free(t1), free(x.bytes);
    }
    free(plain.bytes);
}

int main(int argc, char **argv)
{
    assert(argc == 2);
    char *work = path_join(argv[1], "expert-order.XXXXXX");
    assert(mkdtemp(work));
    struct expert_priority wide[] = {
        {0, 3, SIZE_MAX, UINT32_MAX},     {1, 2, SIZE_MAX - 1, UINT32_MAX},
        {2, 1, SIZE_MAX, UINT32_MAX - 1}, {3, 0, SIZE_MAX, UINT32_MAX},
        {4, 4, 0, UINT32_MAX},
    };
    qsort(wide, sizeof(wide) / sizeof(*wide), sizeof(*wide), by_miss_density);
    assert(wide[0].entry == 1 && wide[1].entry == 3 && wide[2].entry == 0 && wide[3].entry == 2 && wide[4].entry == 4);

    struct layout base = write_layout(work, NULL, true, HIDDEN), density = write_layout(work, "miss-density", true, HIDDEN);
    struct layout adjacent = write_layout(work, "locality", true, HIDDEN);
    assert(adjacent.size == base.size && adjacent.offset[0] + adjacent.extent[0] == adjacent.offset[1]);
    for (unsigned i = 0; i < N; ++i)
        assert(!memcmp(base.bytes + base.offset[i], adjacent.bytes + adjacent.offset[i], base.extent[i]));
    free(adjacent.bytes);
    char *profile = write_order(work);
    assert(!setenv("MODELC_EXPERT_LOCALITY", profile, 1));
    adjacent = write_layout(work, "locality", true, HIDDEN);
    assert(!unsetenv("MODELC_EXPERT_LOCALITY") && !unlink(profile));
    assert(!adjacent.offset[1] && adjacent.offset[0] == adjacent.extent[1]);
    free(profile);
    free(adjacent.bytes);
    assert(!base.ranked && density.ranked && base.size == density.size && base.slot == density.slot);
    assert(!base.offset[2] && !density.offset[1]);  // T1 first by frequency, the 2-bit expert first by density
    assert(density.offset[0] < density.offset[5]);  // equal ratios preserve the old relative order
    assert(density.offset[2] + density.extent[2] == density.size);  // T1 is after all prefix-eligible extents
    for (unsigned i = 0; i < N; ++i)
        assert(!memcmp(base.bytes + base.offset[i], density.bytes + density.offset[i], base.extent[i]));
    free(base.bytes), free(density.bytes);

    base = write_layout(work, "frequency", false, HIDDEN), density = write_layout(work, "miss-density", false, HIDDEN);
    assert(!density.ranked && base.size == density.size && !memcmp(base.bytes, density.bytes, base.size));
    assert(!memcmp(base.offset, density.offset, sizeof(base.offset)));
    free(base.bytes), free(density.bytes);

    // The mask still needs affine 2 when T1 is the only expert that will execute it.
    for (unsigned i = 0; i < N; ++i)
        if (widths[i] == 2) widths[i] = 4;
    base = write_layout(work, "frequency", true, HIDDEN);
    free(base.bytes);
    widths[N - 1] = 3;
    base = write_layout(work, "frequency", true, HIDDEN);
    widths[N - 1] = expert_projection_v1(3, 4);
    assert(expert_gate_width(widths[N - 1]) == 3 && expert_down_width(widths[N - 1]) == 4);
    struct layout projected = write_layout(work, "frequency", true, HIDDEN);
    struct layout repacked = write_layout(work, "repack", true, HIDDEN);
    assert(repacked.size == projected.size && !repacked.offset[1] && repacked.offset[0] == repacked.extent[1]);
    assert(memcmp(repacked.record, projected.record, sizeof(repacked.record)));
    free(repacked.bytes);
    assert(base.size == projected.size && base.slot == projected.slot);
    for (unsigned i = 0; i + 1 < N; ++i) {
        assert(base.offset[i] == projected.offset[i] && base.extent[i] == projected.extent[i]);
        const size_t bytes = base.extent[i];
        for (size_t j = 0; j < bytes; ++j) {
            const size_t at = base.offset[i] + j;
            if (at >= projected.record_at && at - projected.record_at < sizeof(projected.record)) continue;
            assert(base.bytes[at] == projected.bytes[at]);
        }
    }
    free(projected.bytes);
    free(base.bytes);
    check_equal_bytes(work);
    check_ternary_projection(work);
    assert(!rmdir(work));
    free(work);
    puts("expert order: aligned extents, exact density ties, P0/T1, streamed codes and no-count fallback");
}
