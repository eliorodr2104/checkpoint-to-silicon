// Check the writer with synthetic packed experts and streamed codes; no checkpoint.
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "../src/common/util.h"
#include "../src/lower/expert_order.h"
#include "../src/lower/lower.h"
#include "../src/quant/quant.h"

enum { LAYERS = 2, EXPERTS = 4, WIDTH = 256, HIDDEN = 128, PAGE = 16384, N = LAYERS * EXPERTS };
static unsigned widths[N] = {4, 2, WIDTH_TERNARY, WIDTH_PRUNED, 4, 2, QUANT_TABLE | 3, 2};
static const uint32_t observed[N] = {72, 60, 99, 0, 50, 36, 6, 2};

struct layout {
    char *bytes;
    size_t size, offset[N], extent[N], slot;
    bool ranked;
};

static size_t padded(size_t size, size_t page) { return (size + page - 1) / page * page; }

static size_t packed(unsigned b)
{
    return 2 * pack_bytes(HIDDEN, WIDTH, expert_gate_width(b)) + pack_bytes(WIDTH, HIDDEN, expert_down_width(b));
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

static struct layout write_layout(const char *work, const char *policy, bool counts)
{
    const unsigned bindings = SLOT_READ_QUERIES - SLOT_ROUTER;
    struct binding binding[LAYERS][SLOT_COUNT] = {0};
    struct binding *rows[] = {binding[0], binding[1]};
    unsigned kind[LAYERS] = {0};
    struct op moe = {.tech = TECH_MOE, .p.moe = {.experts = EXPERTS, .top_k = 2, .hidden = HIDDEN}};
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
        for (unsigned e = 0; e < EXPERTS; ++e) sizes[l + 1] += packed(widths[l * EXPERTS + e]);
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
            const size_t size = packed(b);
            if (b == WIDTH_TERNARY) fill_ternary(out);
            else memset(out, 0x20 + (int)id, size);
            out += size;
        }
    }
    struct quantized_model q = {.values.model = &model, .count = 3, .expert_bits = widths, .expert_uses = uses,
                                .packed = codes_of, .packed_bytes = sizes, .codes = codes, .codes_bytes = total,
                                .codes_fd = fd, .codes_offset = codes_offset};
    char *sidecar = path_join(work, "test-expert.extents"), *header = path_join(work, "test-expert.schedule");
    FILE *schedule = fopen(header, "w");
    assert(schedule && !(policy ? setenv("MODELC_EXPERT_ORDER", policy, 1) : unsetenv("MODELC_EXPERT_ORDER")));
    const unsigned tags = write_experts(&q, schedule, sidecar);
    const bool projected = (widths[N - 1] & EXPERT_PROJECTION_FORMAT_V1) != 0;
    const bool plain3 = expert_gate_width(widths[N - 1]) == 3;
    assert(tags == ((1u << 2) | (1u << 4) | (1u << (QUANT_TABLE | 3)) | (plain3 ? 1u << 3 : 0)));
    assert(!fclose(schedule) && !munmap(codes, total) && !close(fd));

    struct layout out = {0};
    out.bytes = read_text(sidecar, &out.size);
    char *text = read_text(header, NULL);
    out.ranked = strstr(text, "#define MODEL_EXPERT_MISS_DENSITY 1\n") != NULL;
    const char *slots = strstr(text, "#define MODEL_EXPERT_SLOT_BYTES ");
    assert(slots && sscanf(slots, "#define MODEL_EXPERT_SLOT_BYTES %zu", &out.slot) == 1);
    assert(strstr(text, "#define MODEL_EXPERT_LOW_WIDTHS 1\n"));
    assert((strstr(text, "#define MODEL_EXPERT_PROJECTION_V1 1\n") != NULL) == projected);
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
            const size_t raw = bits == WIDTH_TERNARY ? 2 * t1_bytes(HIDDEN, WIDTH) + t1_bytes(WIDTH, HIDDEN) : packed(bits);
            out.extent[id] = padded(raw, PAGE);
            assert(out.offset[id] % PAGE == 0 && out.offset[id] + out.extent[id] <= out.size);
            const char *extent = out.bytes + out.offset[id];
            if (bits >= 2)
                for (size_t j = 0; j < raw; ++j) assert((uint8_t)extent[j] == 0x20 + id);
            for (size_t j = raw; j < out.extent[id]; ++j) assert(!extent[j]);
            if (bits == WIDTH_PRUNED) assert(!out.offset[id] && !out.extent[id]);
        }
    }
    assert(!unlink(sidecar) && !unlink(header));
    free(text), free(sidecar), free(header);
    return out;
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

    struct layout base = write_layout(work, NULL, true), density = write_layout(work, "miss-density", true);
    assert(!base.ranked && density.ranked && base.size == density.size && base.slot == density.slot);
    assert(!base.offset[2] && !density.offset[1]);  // T1 first by frequency, the 2-bit expert first by density
    assert(density.offset[0] < density.offset[5]);  // equal ratios preserve the old relative order
    assert(density.offset[2] + density.extent[2] == density.size);  // T1 is after all prefix-eligible extents
    for (unsigned i = 0; i < N; ++i)
        assert(!memcmp(base.bytes + base.offset[i], density.bytes + density.offset[i], base.extent[i]));
    free(base.bytes), free(density.bytes);

    base = write_layout(work, "frequency", false), density = write_layout(work, "miss-density", false);
    assert(!density.ranked && base.size == density.size && !memcmp(base.bytes, density.bytes, base.size));
    assert(!memcmp(base.offset, density.offset, sizeof(base.offset)));
    free(base.bytes), free(density.bytes);

    // The mask still needs affine 2 when T1 is the only expert that will execute it.
    for (unsigned i = 0; i < N; ++i)
        if (widths[i] == 2) widths[i] = 4;
    base = write_layout(work, "frequency", true);
    free(base.bytes);
    widths[N - 1] = 3;
    base = write_layout(work, "frequency", true);
    widths[N - 1] = expert_projection_v1(3, 4);
    assert(expert_gate_width(widths[N - 1]) == 3 && expert_down_width(widths[N - 1]) == 4);
    struct layout projected = write_layout(work, "frequency", true);
    assert(base.size == projected.size && base.slot == projected.slot);
    for (unsigned i = 0; i + 1 < N; ++i) {
        assert(base.offset[i] == projected.offset[i] && base.extent[i] == projected.extent[i]);
        assert(!memcmp(base.bytes + base.offset[i], projected.bytes + projected.offset[i], base.extent[i]));
    }
    free(projected.bytes);
    free(base.bytes);
    assert(!rmdir(work));
    free(work);
    puts("expert order: aligned extents, exact density ties, P0/T1, streamed codes and no-count fallback");
}
