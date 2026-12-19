// Select a sorted union for the whole draft block. One bit of membership per Q4 tile
// would suffice. Use bytes so that a scan can also emit their physical order.
struct draft_group_score { float score; unsigned group; };

static int draft_group_compare(const void *x, const void *y)
{
    const struct draft_group_score *a = x, *b = y;
    if (a->score != b->score) return a->score < b->score ? 1 : -1;
    return (a->group > b->group) - (a->group < b->group);
}

static void draft_tiles(const unsigned *ids, unsigned length, row_t *norm, unsigned n)
{
    const unsigned limit = df.rows / 4;
    enum { TILES = MODEL_READOUT / 4 };
    static struct scratch storage;
    const size_t bytes = TILES * (sizeof(unsigned) + 1);
    unsigned *tiles = scratch_workspace(&storage, bytes, bytes);
    unsigned char *selected = (unsigned char *)(tiles + TILES);
    memset(selected, 0, TILES);
    unsigned used = 0;
    for (unsigned i = length; i && length-i < 512 && used < limit/4; --i) {
        const unsigned tile = row_of(ids[i-1]) / 4;
        if (!selected[tile]) selected[tile] = 1, ++used;
    }
    const unsigned hot = df.clusters ? limit/2 : limit;
    for (unsigned i = 0; used < hot; ++i)
        if (!selected[i]) selected[i] = 1, ++used;
    if (df.clusters) {
        struct draft_group_score groups[DF_GROUPS];
        for (unsigned g = 0; g < DF_GROUPS; ++g)
            groups[g] = (struct draft_group_score){-INFINITY, g};
        for (unsigned t = 0; t < n; ++t) {
            row_t rotated;
            memcpy(rotated, norm[t], sizeof(rotated));
            rotate_input(rotated, MODEL_WIDTH);
            for (unsigned g = 0; g < DF_GROUPS; ++g) {
                float v = tech_dot(rotated, vector_f32(df_centres) + (size_t)g * MODEL_WIDTH, MODEL_WIDTH);
                groups[g].score = fmaxf(groups[g].score, v);
            }
        }
        qsort(groups, DF_GROUPS, sizeof(*groups), draft_group_compare);
        for (unsigned j = 0; j < DF_GROUPS && used < limit; ++j) {
            const unsigned start = groups[j].group * (DF_GROUP_ROWS/4);
            for (unsigned i = start; i < start+DF_GROUP_ROWS/4 && i < TILES && used < limit; ++i)
                if (!selected[i]) selected[i] = 1, ++used;
        }
    }
    unsigned count = 0;
    for (unsigned i = 0; i < TILES; ++i) if (selected[i]) tiles[count++] = i;
    check(count == limit, "draft vocabulary: incomplete selection");
    compact_head.tiles = tiles;
    compact_head.rows = count * 4;
}
