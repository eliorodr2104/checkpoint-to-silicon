#include <assert.h>
#include <math.h>
#include <stddef.h>

enum { MODEL_EXPERT_COLLECTIONS = 1, MOE_K = 1, DRAFT_MAX = 7 };
struct weight { unsigned bits; };
struct expert_collection { unsigned layers, count; const unsigned *uses; };
static unsigned uses[] = {1, 3};
static const struct expert_collection model_collections[] = {{1, 2, uses}};
static unsigned resident;

static int expert_resident(const struct expert_collection *c, unsigned l, unsigned e)
{
    assert(c == model_collections && !l);
    return resident & (1u << e);
}

static struct weight expert_extent(const struct expert_collection *c, unsigned l, unsigned e)
{
    assert(c == model_collections && !l);
    return (struct weight){e ? 4 : 2};
}

static size_t expert_transfer_bytes(const struct expert_collection *c, struct weight w)
{
    assert(c == model_collections);
    return w.bits * 100;
}

#include "../runtime/tech/draft_residency.h"

int main(void)
{
    struct draft_budget b = {0};
    const float fraction[][8] = {{1, .5f, .25f}};
    b.fraction = fraction;
    draft_cold_curve(&b, 2);
    const double *correlated = b.estimate;
    assert(correlated[0] == 350 && correlated[1] == 475 && correlated[2] == 487.5);
    b.fraction = NULL;
    draft_cold_curve(&b, 2);
    const double *cold = b.estimate;
    assert(cold[0] == 350 && cold[1] == 462.5);
    assert(draft_budget_depth(&b, 2) == 1);
    draft_observe(&b, 1, 0);
    draft_observe(&b, 1, 1);
    // At 50% acceptance, the expensive high-frequency expert is worth batching.
    resident = 1;
    draft_cold_curve(&b, 2);
    assert(draft_budget_depth(&b, 2) == 2);
    resident = 2;
    draft_cold_curve(&b, 2);
    assert(draft_budget_depth(&b, 2) == 0);
    resident = 3;
    draft_cold_curve(&b, 2);
    assert(draft_budget_depth(&b, 2) == 2);
    resident = uses[0] = uses[1] = 0;
    draft_cold_curve(&b, 2);
    assert(draft_budget_depth(&b, 2) == 2);
    const float profile[][4][9] = {{{0,1,1.5,2},{.25,.25,.5,.75},{.5,.125,.25,.375},{.5,.125,.25,.375}}};
    assert(draft_missing(profile[0], .75, 0) == .0625 && !draft_missing(profile[0], 1, 0));
    b.profile = profile;
    uses[0] = 1, uses[1] = 3, resident = 1;
    draft_cold_curve(&b, 2);
    assert(b.estimate[0] == 100 && b.estimate[1] == 200 && b.raw[0] == 300);
    draft_measure(&b, 0, 0);
    draft_cold_curve(&b, 2);
    assert(b.estimate[0] == 50 && b.estimate[1] == 200 && b.raw_error == 300 && b.absolute_error == 100);
    assert(b.checks == 3 && b.limited == 2);
}
