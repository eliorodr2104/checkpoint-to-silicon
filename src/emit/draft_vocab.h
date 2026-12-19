// Optional permutation of the untied Q4 readout on the private staged snapshot.
// Check both the source and the expected transformed payload before accepting new pins.
struct draft_layout {
    unsigned *ids;
    float *centres;
    unsigned groups, q3;
};

enum { VOCAB_GROUP = 256 };

static struct draft_layout layout_readout(const struct composition *c, const char *pin, const char *lower,
                                          char **paths, struct artifact *core)
{
    check(strspn(pin, "0123456789abcdef") == 64 && pin[64] == ':' && pin[65] == '/',
          "--draft-routes: expected SHA256:/absolute/path");
    char sha[65] = {0};
    memcpy(sha, pin, 64);
    struct json *record = read_pinned_json(pin + 65, sha, NULL);
    const struct json *order = json_get(record, "head_order");
    if (!order) {
        check(!json_get(record, "head_q3_after"), "draft vocabulary: missing row permutation");
        json_free(record);
        return (struct draft_layout){0};
    }
    const unsigned V = c->vocab, W = c->width;
    check(!strcmp(digest_field(record, "lower_sha256"), lower) && order->type == JSON_ARRAY && order->count == V &&
          !c->tied && c->readout == V && V >= VOCAB_GROUP && V <= 1048576 && V % 4 == 0 &&
          W && W <= 8192 && W % 64 == 0, "draft vocabulary: incompatible shape or receipt");
    unsigned *ids = checked_malloc(V * sizeof(*ids));
    bool *seen = calloc(V, sizeof(*seen));
    check(seen, "draft vocabulary allocation failed");
    for (unsigned i = 0; i < V; ++i) {
        const struct json *id = order->items + i;
        check(id->type == JSON_NUMBER && id->number >= 0 && id->number < V && floor(id->number) == id->number &&
              !seen[(unsigned)id->number], "draft vocabulary: invalid permutation");
        ids[i] = (unsigned)id->number;
        seen[ids[i]] = true;
    }
    const struct json *boundary = json_get(record, "head_q3_after");
    check(!boundary || boundary->type == JSON_NUMBER, "draft vocabulary: expected a numeric boundary");
    const double cut = boundary ? boundary->number : 0;
    check(cut >= 0 && cut < V && floor(cut) == cut && (unsigned)cut % VOCAB_GROUP == 0,
          "draft vocabulary: invalid Q3 boundary");
    const unsigned q3 = (unsigned)cut;
    free(seen);
    json_free(record);
    // shortcut: the v1 lower receipt lacks offsets. Reject layouts outside the emitted two-matrix form.
    char *text = read_text(paths[SCHEDULE], NULL);
    const char *entry = strstr(text, "static const struct weight embedding = ");
    size_t off, embed;
    unsigned bits, eb;
    const size_t bytes = pack_bytes(V, W, 4);
    check(entry && !strstr(text, "#define MODEL_READOUT") &&
          sscanf(entry, "static const struct weight embedding = {%zu, %u}, head = {%zu, %u}", &embed, &eb, &off, &bits) == 4 &&
          bits == 4 && eb == 4 && off >= bytes && embed <= off - bytes && off <= core->bytes && bytes <= core->bytes - off,
          "draft vocabulary: expected separate Q4 head");
    free(text);
    const int fd = open(paths[CORE], O_RDWR | O_NOFOLLOW);
    check(fd >= 0, "draft vocabulary: missing core");
    uint8_t *map = mmap(NULL, core->bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
    check(map != MAP_FAILED, "draft vocabulary: cannot map core");
    sha256_bytes(map, core->bytes, sha);
    check(!strcmp(sha, core->sha), "draft vocabulary: source changed");
    uint8_t *sorted = checked_malloc(bytes);
    for (unsigned i = 0; i < V; ++i) copy_packed_row(map+off, ids[i], sorted, i, W/64, 4);
    // Score whole contiguous groups by their mean projection in the existing rotated basis.
    const unsigned groups = (V + VOCAB_GROUP - 1) / VOCAB_GROUP;
    float *centres = checked_malloc((size_t)groups * W * sizeof(float));
    float *block = checked_malloc((size_t)VOCAB_GROUP * W * sizeof(float));
    for (unsigned g = 0; g < groups; ++g) {
        unsigned start = g * VOCAB_GROUP, n = V-start < VOCAB_GROUP ? V-start : VOCAB_GROUP;
        unpack_rows(sorted, start, n, W, 4, NULL, block);
        if (q3 && start >= q3) {
            uint8_t *dst = sorted + pack_bytes(q3,W,4) + pack_bytes(start-q3,W,3);
            draft_head_pack3(dst, block, n, W);
            unpack_rows(dst, 0, n, W, 3, NULL, block);
        }
        float *mean = centres + (size_t)g * W;
        memset(mean, 0, W * sizeof(float));
        for (unsigned i = 0; i < n; ++i)
            for (unsigned j = 0; j < W; ++j) mean[j] += block[i*W+j];
        for (unsigned j = 0; j < W; ++j) mean[j] /= n;
    }
    if (q3) {
        size_t used = pack_bytes(q3,W,4) + pack_bytes(V-q3,W,3);
        memset(sorted+used, 0, bytes-used);
    }
    memcpy(map+off, sorted, bytes);
    sha256_bytes(map, core->bytes, sha);
    check(!munmap(map, core->bytes) && pwrite(fd, sorted, bytes, off) == (ssize_t)bytes && !close(fd),
          "draft vocabulary: cannot rewrite candidate");
    file_hash_free(core->proof);
    *core = hash_artifact(paths[CORE], sha, core->bytes, NULL);

    free(block);
    free(sorted);
    return (struct draft_layout){ids, centres, groups, q3};
}

static void emit_head_layout(FILE *out, struct payload *p, const struct composition *c, struct draft_layout layout)
{
    if (!layout.ids) return;
    emit_readout(out, &(struct readout_order){layout.ids, c->vocab, c->vocab, c->vocab}, false);
    size_t offset = append(p, layout.centres, (size_t)layout.groups * c->width * sizeof(float));
    fprintf(out, "#define MODEL_HEAD_LAYOUT 1\nenum { DF_GROUP_ROWS=%u, DF_GROUPS=%u };\n"
                 "static const size_t df_centres=%zu;\n", VOCAB_GROUP, layout.groups, offset);
    if (layout.q3) fprintf(out, "#define MODEL_HEAD_Q3_AFTER %u\n", layout.q3);
    free(layout.centres);
    free(layout.ids);
}
