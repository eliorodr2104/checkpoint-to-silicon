// Offline single-block replay. Use the same slot classes, placement and LFU as the compiled model.
static int native_main(int, char **);
#define main native_main
#include "runtime/native.c"
#undef main

enum { LAYER = 1, BYPASS = 2 };
struct totals { unsigned misses, rounds, bypass; size_t bytes; };
static unsigned misses[MODEL_EXPERT_ENTRIES], singles[MODEL_LAYERS];
static double weight[MODEL_LAYERS];
static struct expert_collection collection;
static struct weight table[MODEL_EXPERT_ENTRIES];

static void visit(unsigned layer, const unsigned char *rows, unsigned n, unsigned mode, struct totals *out)
{
    const struct expert_collection *c = &collection;
    unsigned uses[MODEL_EXPERTS] = {0}, list[MODEL_EXPERTS], count = 0;
    for (unsigned i = 0; i < n * MOE_K; ++i) {
        const unsigned e = rows[i];
        check(e < c->count && expert_extent(c, layer, e).bits, "bad expert");
        ++uses[e];
    }
    count_uses(c, layer, uses, n);
    double repeat = 0, bytes = 0, total = 0;
    for (unsigned e = 0; e < c->count; ++e) {
        if (!uses[e] || in_prefix(c, layer, e)) continue;
        list[count++] = e;
        repeat += uses[e] * (uses[e] - 1.0);
        total += uses[e];
        bytes += uses[e] * (double)expert_transfer_bytes(c, expert_extent(c, layer, e));
    }
    // A: soft allocation from prefill collision probability and mean non-prefix read cost.
    if (n > 1 && total && (mode & LAYER))
        weight[layer] = sqrt(1 + c->count * repeat / (total * (n - 1) * MOE_K)) * (0.35 + bytes / total / 3.4e6);
    for (unsigned j = 0; j < count; ++j)
        tier.score[expert_entry(c, layer, list[j])] += uses[list[j]] * tier.gain * (weight[layer] - 1);

    const unsigned before = out->misses;
    for (unsigned first = 0; first < count;) {
        ++tier.stamp;
        for (unsigned j = first; j < count && j - first < tier.active; ++j) {
            int s = tier.slot_of[expert_entry(c, layer, list[j])];
            if (s >= 0) tier.used[s] = tier.stamp;
        }
        unsigned j = first;
        unsigned start = out->misses;
        for (; j < count && j - first < tier.active; ++j) {
            unsigned e = list[j], i = expert_entry(c, layer, e);
            if (tier.slot_of[i] >= 0) {
                tier.used[tier.slot_of[i]] = tier.stamp;
                continue;
            }
            int s = victim_slot_for(c, false, true, tier.entry_class[i]);
            if (s < 0 && j > first) break;
            if (s < 0) {
                ++tier.stamp;
                s = victim_slot_for(c, false, true, tier.entry_class[i]);
                check(s >= 0, "no fitting slot");
            }
            ++out->misses;
            out->bytes += expert_transfer_bytes(c, expert_extent(c, layer, e));
            if (n == 1) ++misses[i];
            // B: the first use still needs a real slot. Release it after this batch.
            if ((mode & BYPASS) && n == 1 && tier.owner[s] >= 0 &&
                tier.score[i] <= tier.gain * weight[layer] * 1.000001 && tier.score[i] < tier.score[tier.owner[s]]) {
                evict_slot(s);
                tier.used[s] = tier.stamp;
                ++out->bypass;
            } else assign_slot(s, c, layer, e);
        }
        out->rounds += start != out->misses;
        first = j;
    }
    if (n == 1 && out->misses == before + 1) ++singles[layer];
}

int main(int argc, char **argv)
{
    check(argc == 7 && MODEL_EXPERT_COLLECTIONS == 1, "cache budget active prompt decode mode decay");
    char *end;
    size_t budget = strtoul(argv[1], &end, 10);
    check(!*end && budget && budget <= MODEL_EXPERT_FILE_BYTES, "budget");
    unsigned active = number(argv[2], MODEL_EXPERT_ENTRIES, "active");
    unsigned prompt = number(argv[3], 4096, "prompt"), decode = number(argv[4], 4096, "decode");
    unsigned mode = !strcmp(argv[5], "0") ? 0 : number(argv[5], 3, "mode");
    tier.decay = !strcmp(argv[6], "0") ? 0 : number(argv[6], 100, "decay percent") / 100.0;
    tier.gain = 1;
    check(prompt > 1 && decode && (tier.decay || !mode), "invalid replay");
    size_t target = expert_slot_target(budget, MODEL_EXPERT_SLOT_BYTES, 0, NULL);
    check(target <= budget, "invalid slot target");
    expert_slots_open((budget - target) / 16384 * 16384);
    tier.count = expert_slots_fit(target, MODEL_EXPERT_ENTRIES);
    tier.prefix_bytes = (budget - slot_at(tier.count)) / 16384 * 16384;
    check(active >= MOE_K && active <= tier.count, "invalid active slots");
    tier.active = active;
    tier.owner = malloc(tier.count * sizeof(*tier.owner));
    tier.used = calloc(tier.count, sizeof(*tier.used));
    tier.fetched = calloc(tier.count, sizeof(*tier.fetched));
    tier.ghost = calloc(MODEL_EXPERT_ENTRIES, sizeof(*tier.ghost));
    check(tier.owner && tier.used && tier.fetched && tier.ghost, "allocation failed");
    memset(tier.owner, -1, tier.count * sizeof(*tier.owner));
    memset(tier.slot_of, -1, sizeof(tier.slot_of));
    // Keep the original slot pool fixed. Move extents and their required size classes together.
    collection = model_collections[0];
    check(collection.layers == MODEL_LAYERS && collection.count == MODEL_EXPERTS &&
          MODEL_EXPERT_ENTRIES == MODEL_LAYERS * MODEL_EXPERTS, "unsupported geometry");
    for (unsigned l = 0; l < MODEL_LAYERS; ++l) {
        int scale = getchar();
        check(scale > 0, "missing layer weight");
        weight[l] = scale / 100.;
    }
    for (unsigned l = 0; l < MODEL_LAYERS; ++l) {
        unsigned char classes[MODEL_EXPERTS];
        bool seen[MODEL_EXPERTS] = {0};
        unsigned base = l * MODEL_EXPERTS;
        for (unsigned e = 0; e < MODEL_EXPERTS; ++e) {
            int from = getchar();
            check(from >= 0 && from < MODEL_EXPERTS && !seen[from], "invalid width permutation");
            seen[from] = true;
            table[base + e] = collection.table[base + from];
            classes[e] = tier.entry_class[base + from];
        }
        memcpy(tier.entry_class + base, classes, sizeof(classes));
    }
    collection.table = table;
    size_t stride = (prompt + decode) * MOE_K, len = stride * MODEL_LAYERS;
    unsigned char *input = malloc(len);
    check(input && fread(input, 1, len, stdin) == len && getchar() == EOF, "bad route length");
    struct totals stats[2] = {0};
    for (unsigned l = 0; l < MODEL_LAYERS; ++l) {
        visit(l, input + l * stride, prompt, mode, stats);
    }
    for (unsigned t = 0; t < decode; ++t)
        for (unsigned l = 0; l < MODEL_LAYERS; ++l)
            visit(l, input + l * stride + (prompt + t) * MOE_K, 1, mode, stats + 1);
    printf("%u %zu\n", tier.count, tier.prefix_bytes);
    for (unsigned i = 0; i < 2; ++i)
        printf("%u %u %zu %u\n", stats[i].misses, stats[i].rounds, stats[i].bytes, stats[i].bypass);
    for (unsigned i = 0; i < MODEL_EXPERT_ENTRIES; ++i) printf("%u ", misses[i]);
    putchar('\n');
    for (unsigned l = 0; l < MODEL_LAYERS; ++l) printf("%u ", singles[l]);
    putchar('\n');
    return 0;
}
