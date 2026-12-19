#pragma once

static size_t size_setting(const char *name, const char *text, double bare)
{
    char *suffix;
    const double value = strtod(text, &suffix);
    const int letter = *suffix >= 'a' && *suffix <= 'z' ? *suffix - 'a' + 'A' : *suffix;
    const char *units = "KMG", *unit = letter ? strchr(units, letter) : NULL;
    const char *rest = unit ? suffix + 1 : suffix;
    const double bytes = value * (unit ? (double)(1ULL << (10 * (unit - units + 1))) : bare);
    const bool ok = bytes >= 1 && bytes < (double)SIZE_MAX && (!*suffix || unit)
                    && (!*rest || !strcmp(rest, "B") || !strcmp(rest, "iB"));
    if (!ok) fprintf(stderr, "%s: a number with K, M or G (KiB, MiB, GiB), or a bare number\n", name), exit(EXIT_FAILURE);
    return (size_t)bytes;
}

static size_t page_bytes(size_t bytes)
{
    return (bytes + vm_page_size - 1) & ~((size_t)vm_page_size - 1);
}

// MODEL_DUMP_LOGITS=FILE (debugging, off by default): after each prefill, append the logits at the last prompt position
// (the ones the first generated token is chosen from): u32 readout, u32 prompt tokens, then readout FP32 values.
// tools/final_test.sh's numerics step compares them between prefill variants.
static void write_prompt_logits(const float *logits, unsigned prompt, unsigned readout)
{
    const char *path = getenv("MODEL_DUMP_LOGITS");
    if (!path || !*path) return;
    FILE *file = fopen(path, "ab");
    check(file != NULL, "MODEL_DUMP_LOGITS: cannot open the file");
    const uint32_t head[2] = {readout, prompt};
    check(fwrite(head, sizeof(head), 1, file) == 1 && fwrite(logits, sizeof(float), readout, file) == readout
          && fclose(file) == 0, "MODEL_DUMP_LOGITS: write failed");
}

static unsigned aligned_prompt_cut(unsigned prompt, unsigned group)
{
    return prompt > 2 ? (prompt - 2) / group * group : 0;
}

static unsigned common_prompt(const unsigned *ids, unsigned count, const unsigned *previous, unsigned cached)
{
    unsigned common = 0;
    while (common < count && common < cached && ids[common] == previous[common]) ++common;
    return common;
}
