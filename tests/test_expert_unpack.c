// The slot read path with a ternary matrix in either projection position: the extent is read and unpacked in place
// to the 2-bit layout, against a scalar T1 decoder. Sizes, the layout descriptor and the mapped-prefix rule too.
#define TEST_EXPERT_UNPACK
#define MODEL_EXPERT_PROJECTION_V1 1
#define MODEL_EXPERT_PROJECTION_V2 1
#define main unused_model_main
#include "../runtime/native.c"
#undef main

#include <assert.h>

enum { F = 64 };  // the experts' hidden width; MODEL_WIDTH is 128
static struct weight entry;
static const struct expert_collection collection = {1, 1, F, 0, &entry, NULL};
static unsigned char core_stub[16] __attribute__((used, section("__MODEL,__weights")));
static long owner[1];
static uint64_t used[1], ghost[MODEL_EXPERT_ENTRIES];
static _Atomic uint32_t ready[1];
static bool fetched[1];

static unsigned digit(unsigned char q, unsigned d)
{
    static const unsigned char power[5] = {1, 3, 9, 27, 81};
    return ((unsigned char)(q * power[d]) * 3u) >> 8;
}

// One T1 matrix as 2-bit groups, from the format's description (trit vector p lane l is the code at crumb byte
// 16 (p / 4) + l, crumb p % 4; vector 15 is the 4 tail bytes).
static const unsigned char *decode_t1(const unsigned char *in, unsigned rows, unsigned cols, unsigned char *out)
{
    for (unsigned tile = 0; tile < rows / 4; ++tile) {
        memcpy(out, in, 8), in += 8, out += 8;
        for (unsigned g = 0; g < cols / QUANT_GROUP; ++g, in += 56, out += 72) {
            memcpy(out, in, 4), memset(out + 4, 2, 4), memset(out + 8, 0, 64);
            for (unsigned p = 0; p < 16; ++p)
                for (unsigned l = 0; l < 16; ++l) {
                    const unsigned code = p < 15 ? digit(in[4 + 16 * (p / 5) + l], p % 5) : digit(in[52 + l % 4], l / 4);
                    out[8 + 16 * (p / 4) + l] |= (unsigned char)(code << 2 * (p % 4));
                }
        }
    }
    return in;
}

static void check_format(unsigned format, unsigned fill)
{
    const unsigned gate = expert_gate_width(format), down = expert_down_width(format);
    const size_t raw = 2 * file_matrix_bytes(gate, F, MODEL_WIDTH) + file_matrix_bytes(down, MODEL_WIDTH, F);
    const size_t unpacked = 2 * matrix_bytes(gate == 1 ? 2 : gate, F, MODEL_WIDTH) + matrix_bytes(down == 1 ? 2 : down, MODEL_WIDTH, F);
    const struct weight w = {2 * EXPERT_ALIGN, format, false};
    // Sizes: the transfer is the aligned extent, the slot layout the compute descriptor, and the extent grows by the
    // ternary matrices' difference to 2 bits when unpacked.
    assert(expert_transfer_bytes(&collection, w) == (raw + EXPERT_ALIGN - 1) / EXPERT_ALIGN * EXPERT_ALIGN);
    assert(expert_size(&collection, format) == (unpacked + EXPERT_ALIGN - 1) / EXPERT_ALIGN * EXPERT_ALIGN);
    assert(t1_growth(&collection, format) == unpacked - raw && unpacked > raw);
    assert(expert_layout(format) == expert_compute_format(format));
    tier.prefix_bytes = 1u << 20;
    entry = (struct weight){0, format, false};
    assert(!in_prefix(&collection, 0, 0));  // a ternary matrix keeps the expert out of the mapped prefix
    entry.bits = expert_projection_v1(2, 3);
    assert(in_prefix(&collection, 0, 0));

    unsigned char *file = malloc(EXPERT_ALIGN * 3), *expected = malloc(MODEL_EXPERT_SLOT_BYTES);
    assert(file && expected);
    srand(fill);
    for (size_t i = 0; i < EXPERT_ALIGN * 3; ++i) file[i] = (unsigned char)rand();  // any byte is a valid trit byte
    const unsigned char *in = file + w.offset;
    unsigned char *out = expected;
    for (unsigned which = 0; which < 3; ++which) {
        const unsigned width = which == 2 ? down : gate, rows = which == 2 ? MODEL_WIDTH : F, columns = which == 2 ? F : MODEL_WIDTH;
        if (width == 1) in = decode_t1(in, rows, columns, out), out += matrix_bytes(2, rows, columns);
        else memcpy(out, in, matrix_bytes(width, rows, columns)), in += matrix_bytes(width, rows, columns), out += matrix_bytes(width, rows, columns);
    }
    assert((size_t)(out - expected) == unpacked);
    assert(pwrite(tier.fd, file, EXPERT_ALIGN * 3, 0) == (ssize_t)(EXPERT_ALIGN * 3));

    memset(tier.slots, 0xa5, MODEL_EXPERT_SLOT_BYTES);
    atomic_store(&ready[0], 0);
    read_slot(0, &collection, w, false, NULL);
    expert_wait(ready);
    assert(!memcmp(tier.slots, expected, unpacked));
    // The descriptor the kernels get addresses the matrices at the unpacked offsets.
    const struct weight layout = at_address(tier.slots, expert_layout(format));
    for (unsigned which = 0; which < 3; ++which) {
        const struct weight m = expert_matrix(&collection, layout, which);
        const unsigned width = which == 2 ? down : gate;
        assert(m.bits == (width == 1 ? 2 : width));
        size_t before = 0;
        for (unsigned k = 0; k < which; ++k) before += matrix_bytes(k == 2 ? (down == 1 ? 2 : down) : (gate == 1 ? 2 : gate), k == 2 ? MODEL_WIDTH : F, k == 2 ? F : MODEL_WIDTH);
        assert(m.offset == layout.offset + before);
    }
    free(file), free(expected);
}

int main(int argc, char **argv)
{
    assert(argc == 2 && !setenv("MODEL_THREADS", "2", 1));
    char file[PATH_MAX];
    assert(snprintf(file, sizeof(file), "%s/unpack.XXXXXX", argv[1]) < (int)sizeof(file));
    tier.fd = mkstemp(file);
    assert(tier.fd >= 0 && !unlink(file));
    tier.slots = mmap(NULL, MODEL_EXPERT_SLOT_BYTES, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    assert(tier.slots != MAP_FAILED);
    tier.count = tier.active = 1, tier.owner = owner, tier.used = used, tier.ready = ready, tier.fetched = fetched, tier.ghost = ghost;
    owner[0] = -1;
    const unsigned formats[] = {expert_projection_v1(1, 3), expert_projection_v1(3, 1), expert_projection_v1(1, 2),
                                expert_projection_v1(4, 1), 1u};
    for (unsigned i = 0; i < sizeof(formats) / sizeof(*formats); ++i) check_format(formats[i], 7 + i);
    // An affine projection is unchanged: it can sit in the prefix, and its slot layout is its descriptor.
    assert(!expert_has_ternary(expert_projection_v1(2, 3)) && expert_layout(expert_projection_v1(2, 3)) == expert_projection_v1(2, 3));
    assert(expert_has_ternary(1) && !expert_has_ternary(0) && expert_layout(1) == 2);
    assert(!munmap(tier.slots, MODEL_EXPERT_SLOT_BYTES) && !close(tier.fd));
    puts("test_expert_unpack: T1 and affine matrices of mixed descriptors unpack in place to the 2-bit layout");
}
