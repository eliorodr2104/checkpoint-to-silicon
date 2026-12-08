#include "../src/common/util.h"
#include "../src/reference/bound_text.h"
#include "../src/reference/reference.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void carry_row(void *context, size_t row, float *carry)
{
    stream_read(context, row, 1, carry);
}

static void same_scores(const struct score *a, const struct score *b, size_t rows)
{
    for (size_t i = 0; i < rows; ++i)
        assert(a[i].nll == b[i].nll && a[i].tokens == b[i].tokens && a[i].hits == b[i].hits && a[i].kl == b[i].kl);
}

int main(int argc, char **argv)
{
    assert(argc == 2);
    enum { ROWS = 3, COUNT = 8, TOP = ROWS * (COUNT - 1) * REFERENCE_TOP };
    const uint32_t ids[ROWS * COUNT] = {19, 7, 11, 1, 4, 19, 11, 23,
                                        23, 11, 19, 4, 1, 11, 7, 19,
                                        19, 7, 11, 1, 4, 19, 11, 23};
    struct model model;
    model_open(&model, argv[1]);
    assert(model.vocab > 23);
    struct reference r;
    reference_map(&r, &model);
    struct stream carries = bound_text_sweep(&r, (struct rows){ids, ROWS, COUNT - 1}, COUNT, NULL, NULL);
    const struct rows requests = {ids, ROWS, COUNT};
    struct score normal[ROWS], replay[ROWS], masked[ROWS], replay_masked[ROWS];
    uint32_t normal_top[TOP], replay_top[TOP];
    float normal_logp[TOP], replay_logp[TOP];
    reference_score_rows(&r, ids, ROWS, COUNT, normal, normal_top, normal_logp);
    reference_score_bound_carry(&r, requests, carry_row, &carries, replay, replay_top, replay_logp, NULL);
    same_scores(normal, replay, ROWS);
    assert(!memcmp(normal_top, replay_top, sizeof(normal_top)) && !memcmp(normal_logp, replay_logp, sizeof(normal_logp)));
    bool *keep = checked_malloc(model.vocab * sizeof(*keep));
    for (unsigned id = 0; id < model.vocab; ++id) keep[id] = id != 7;
    reference_score_kept(&r, ids, ROWS, COUNT, masked, NULL, NULL, keep);
    reference_score_bound_carry(&r, requests, carry_row, &carries, replay_masked, NULL, NULL, keep);
    same_scores(masked, replay_masked, ROWS);
    assert(masked[0].nll != normal[0].nll);
    free(keep);
    stream_close(&carries);
    reference_close(&r);
    model_close(&model);
    puts("test_bound_carry: final carries reproduce unmasked scores, top IDs, log probabilities and masked scores");
}
