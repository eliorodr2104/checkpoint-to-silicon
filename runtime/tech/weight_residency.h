// Diagnostic snapshots exclude shared boundary pages. PLE uses pread, so it has no mapping here.
struct weight_sample {
    const char *name;
    const void *base;
    size_t pages, initial, current, lost, gained;
    char *map;
};

static void sample_weights(struct weight_sample *s, bool first)
{
    for (; s->name; ++s) {
        if (!s->pages) continue;
        if (first) s->map = calloc(s->pages, 2);
        if (!s->map) continue;
        char *now = s->map + s->pages;
        if (mincore(s->base, s->pages * vm_page_size, now)) {
            free(s->map);
            s->map = NULL;
            continue;
        }
        s->current = 0;
        for (size_t i = 0; i < s->pages; ++i) {
            const bool in = now[i] & MINCORE_INCORE;
            s->current += in;
            if (!first && in != s->map[i]) {
                s->lost += !in;
                s->gained += in;
            }
            s->map[i] = in;
        }
        if (first) s->initial = s->current;
    }
}

static struct weight_sample weight_region(const char *name, const void *base, size_t bytes)
{
    const uintptr_t start = page_bytes((uintptr_t)base);
    const size_t skip = start - (uintptr_t)base;
    return (struct weight_sample){.name = name, .base = (void *)start,
                                  .pages = bytes > skip ? (bytes-skip)/vm_page_size : 0};
}

static void report_weights(struct weight_sample *s)
{
    sample_weights(s, false);
    printf(",\"weight_pages\":{\"page_bytes\":%zu", (size_t)vm_page_size);
    for (; s->name; ++s) {
        printf(",\"%s\":", s->name);
        if (s->map) {
            printf("{\"total\":%zu,\"initial\":%zu,\"final\":%zu,\"lost\":%zu,\"gained\":%zu}",
                   s->pages, s->initial, s->current, s->lost, s->gained);
            free(s->map);
        } else fputs("null", stdout);
    }
    putchar('}');
}
