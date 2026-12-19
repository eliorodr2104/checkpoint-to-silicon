#include <assert.h>
#include <stdbool.h>
#include <math.h>
#include <stdlib.h>
#include <stdint.h>
#include "../src/emit/draft_pack.h"
#include "../src/lower/lower.h"
#include "../src/quant/quant.h"

enum { DRAFT_MAX = 7 };
struct best { float value; unsigned row; };
static unsigned token_of(unsigned row) { return 255-row; }
#include "../runtime/tech/draft_rank.h"
#include "../runtime/tech/draft_policy.h"
#include "../runtime/tech/verify_batch.h"

static int reference(const void *x, const void *y)
{
    const struct best *a = x, *b = y;
    if (a->value != b->value) return a->value > b->value ? -1 : 1;
    return (int)token_of(a->row) - (int)token_of(b->row);
}

static void adaptive_verification(void)
{
    struct verify_batch v = {.specialize = 2};
    assert(verify_kernel(&v, 100, 300) == 1 && verify_kernel(&v, 101, 300) == 2);
    verify_kernel_time(&v, 10, 4);
    v.specialize = verify_kernel(&v, 101, 300);
    assert(v.specialize == 1 && v.kernel_steps[1] == 1);
    verify_kernel_time(&v, 10, 2);
    assert(verify_kernel(&v, 101, 300) == 1);  // hysteresis at 5/17.5
    verify_kernel_time(&v, 10, 0);
    assert(verify_kernel(&v, 101, 300) == 2 && v.kernel_steps[0] == 2);
    assert(verify_kernel(&v, 90, 300) == 1);  // shrinking cache

    struct df_window w = {.predictive = true};
    df_measure(&w, 1, false, 0, 10, 0);
    df_measure(&w, 2, false, 0, 10, 0);
    df_measure(&w, 3, true, 0, 15, 0);
    assert(df_try(&w, 4));
    df_measure(&w, 4, true, 0, 15, 0);
    for (unsigned i = 5; i <= 20; ++i) {
        assert(!df_try(&w, i));
        df_measure(&w, i, false, 0, 10, 0);
    }
    assert(df_try(&w, 21));
    for (unsigned i = 21; i <= 27; i += 3) df_measure(&w, i, true, 2, 20, 0);
    assert(w.accepted_avg == 2 && df_try(&w, 30) && w.pauses == 1);
    // One acceptance is not enough if verification costs more than two plain steps.
    w = (struct df_window){.predictive = true, .baseline = 10, .plain = 2};
    for (unsigned i = 3; i <= 7; i += 2) df_measure(&w, i, true, 1, 21, 0);
    assert(!df_try(&w, 9) && df_try(&w, 17));
}

static void verify_scheduler(void)
{
    const unsigned consecutive[] = {2,3,4}, separated[] = {0,2};
    assert(verify_contiguous(consecutive, 1) && verify_contiguous(consecutive, 3));
    assert(!verify_contiguous(separated, 2) && !verify_contiguous(NULL, 0));
    const double prior[] = {1,1.1,1.25};
    struct verify_batch v = {0};
    assert(!verify_depth(&v, 2, 1, prior, NULL));
    v.cold[0] = 100;
    verify_observe(&v, 0, 0, 10, 5, 0);
    for (unsigned i = 0; i < 2; ++i) {
        assert(verify_depth(&v, 2, 2+i, prior, NULL) == 2);
        v.cold[0] = 100;
        v.cold[1] = 0;
        v.cold[2] = 400;
        verify_observe(&v, 2, 2, 31, 25, 1);
    }
    assert(v.bytes[2] == 800 && !v.cold[2] && v.needed[0] == 3 && v.needed[2] == 2);
    // Both proposals were accepted, but only the first shares the anchor's cold set.
    assert(verify_depth(&v, 2, 4, prior, NULL) == 1);
    assert(v.limited == 1 && v.probes == 2 && v.trials == 1);
    assert(!verify_depth(&v, 2, 15, prior, NULL) && verify_depth(&v, 2, 16, prior, NULL) == 2);
    struct verify_batch hot = {0};
    verify_observe(&hot, 0, 0, 10, 0, 0);
    for (unsigned i = 0; i < 2; ++i) verify_observe(&hot, 2, 2, 12, 0, 1);
    assert(verify_depth(&hot, 2, 4, prior, NULL) == 2);
    const double resident[] = {100, 100, 100}, streamed[] = {100, 500, 1000};
    assert(verify_depth(&v, 2, 4, prior, resident) == 2);
    assert(!verify_depth(&v, 2, 4, prior, streamed));
    hot.draft[2] = 100;
    assert(!verify_depth(&hot, 2, 5, prior, NULL));
}

static void read_budget(void)
{
    struct df_window w = {.predictive = true};
    assert(df_read_depth(&w, 2, 2) == 1 && df_read_depth(&w, 1, 1) == 0);
    assert(w.tail_cuts == 2 && df_read_depth(&w, 2, 3) == 2);
    struct verify_batch v = {.cold = {100, 50, 50}};
    assert(verify_waste(&v, 1) == .25 && v.cold_total == 200 && v.rejected == 50);
    assert(!verify_waste(&v, 0));  // reset after each trial
    v.cold[0] = 80;
    assert(!verify_waste(&v, 0) && v.cold_total == 280 && v.rejected == 50);
    df_measure(&w, 1, false, 0, 10, 0);
    df_measure(&w, 2, false, 0, 10, 0);
    // Two output tokens per pass, 5% faster but 25% of cold reads rejected.
    df_measure(&w, 3, true, 1, 19, .25);
    df_measure(&w, 5, true, 1, 19, .25);
    assert(w.read_pauses == 1 && !df_try(&w, 22) && df_try(&w, 23));
    // A clear latency win warrants extra traffic, even after a failed probe.
    df_measure(&w, 23, true, 1, 15, .25);
    df_measure(&w, 25, true, 1, 15, .25);
    assert(w.pauses == 1 && w.wasted == .25);
}

int main(void)
{
    read_budget();
    struct df_window w = {0};
    for (unsigned i = 1; i <= 2; ++i) {
        assert(!df_try(&w, i));
        df_measure(&w, i, false, 0, 10, 0);
    }
    for (unsigned i = 3; i <= 6; ++i) {
        assert(df_try(&w, i));
        df_measure(&w, i, true, 0, 14, 0);
    }
    for (unsigned i = 7; i <= 18; ++i) {
        assert(!df_try(&w, i));
        df_measure(&w, i, false, 0, 10, 0);
    }
    for (unsigned i = 19; i <= 28; i += 3) {
        assert(df_try(&w, i));
        df_measure(&w, i, true, 2, 20, 0);
    }
    assert(df_try(&w, 31) && w.pauses == 1 && w.probes == 1);

    adaptive_verification();
    verify_scheduler();
    // Check an inter-tile permutation in the target format and the Q3 cold tail.
    float x[8*64], decoded[8*64];
    for (unsigned i = 0; i < 8*64; ++i) x[i] = ((int)(i%8)-4) * .125f * (1+i/64);
    size_t bytes = pack_bytes(8, 64, 3);
    uint8_t *packed = malloc(bytes), *reversed = malloc(bytes);
    assert(packed && reversed);
    draft_head_pack3(packed, x, 8, 64);
    for (unsigned i = 0; i < 8; ++i) copy_packed_row(packed, i, reversed, 7-i, 1, 3);
    unpack_rows(reversed, 0, 8, 64, 3, NULL, decoded);
    for (unsigned i = 0; i < 8*64; ++i)
        assert(fabsf(decoded[(7-i/64)*64+i%64]-x[i]) < .03f);
    free(packed);
    free(reversed);
    // Deliberate ties, including the cutoff and partitions with fewer than k entries.
    for (unsigned k = 1; k <= 16; k *= 16) {
        struct draft_rank partial[19] = {0}, result = {0};
        struct best sorted[256];
        for (unsigned i = 0; i < 256; ++i) {
            sorted[i] = (struct best){(float)((i*i+3*i)%9), i};
            rank_offer(partial + i%19, k, sorted[i]);
        }
        for (unsigned i = 0; i < 19; ++i)
            for (unsigned j = 0; j < partial[i].count; ++j) rank_offer(&result, k, partial[i].top[j]);
        qsort(sorted, 256, sizeof(*sorted), reference);
        assert(result.count == k);
        for (unsigned i = 0; i < k; ++i)
            assert(result.top[i].row == sorted[i].row && result.top[i].value == sorted[i].value);
    }
    const double cost[] = {1, 1.2, 1.6, 2};
    struct df_policy p = {.confidence = true, .probability = {.95f,.95f,.05f}, .source = 1, .prefix = 3};
    assert(df_depth(&p, cost, 3, false) == 2);
    assert(df_depth(&p, cost, 3, true) == 3);
    df_learn(&p, 3, 1, 24);
    assert(p.seen[3] == 2 && p.kept[3] == 1 && p.seen[0] == 0);
    df_learn(&p, 0, 0, 10);
    p.proposal = 25;
    assert(df_depth(&p, cost, 3, false) == 0);
    p.prefix = 1;
    df_learn(&p, 3, 3, 19);
    assert(p.suffix_kept == 2);
    p.tree = true;
    p.pending_at = 9;
    p.pending_id = 4;
    p.child = 13;
    unsigned next;
    assert(!df_take_branch(&p, 8, 4, &next) && !df_take_branch(&p, 9, 3, &next));
    assert(df_take_branch(&p, 9, 4, &next) && next == 13 && p.reused == 1);
    assert(!df_take_branch(&p, 9, 4, &next));
}
