// Merge disjoint portions of the vocabulary. Equal logits prefer the original row.
struct draft_rank {
    struct best top[16];
    unsigned count;
};

static inline void rank_offer(struct draft_rank *r, unsigned k, struct best v)
{
    unsigned j = r->count;
    if (j == k) {
        struct best tail = r->top[k-1];
        if (v.value < tail.value || (v.value == tail.value && token_of(v.row) >= token_of(tail.row))) return;
        --j;
    } else ++r->count;
    while (j && (v.value > r->top[j-1].value ||
                 (v.value == r->top[j-1].value && token_of(v.row) < token_of(r->top[j-1].row)))) {
        r->top[j] = r->top[j-1];
        --j;
    }
    r->top[j] = v;
}
