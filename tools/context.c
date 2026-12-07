/* Build: xcrun clang -std=c17 -O2 -Isrc tools/context.c src/eval/bench.c src/common/json.c src/common/util.c \
 *          -framework CoreFoundation -framework IOKit -lIOReport -o build/context
 * Context-length sweep of compiled binaries in `serve`: context IDS DECODE ROUNDS N1,N2,... BIN [ENV=VAL ...] [BIN ...]
 * IDS: "count id id ..." (modelc tokenize). Per context N: a generate request prefills N tokens (prefill time and
 * process energy), then one with the same N tokens reuses N - 1 of them and decodes DECODE tokens greedily with
 * MODEL_DRAFT=0 (decode tok/s and mJ per token, no prefill in them). A 2-token request first moves the prefix away, so
 * the prefill reuses nothing. With two binaries (or one with two settings) the rounds run A B B A. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/util.h"
#include "eval/bench.h"

int main(int argc, char **argv)
{
    check(argc >= 6, "usage: context IDS DECODE ROUNDS N1,N2,... BIN [ENV=VAL ...] [BIN [ENV=VAL ...]]");
    FILE *f = fopen(argv[1], "r");
    unsigned total;
    check(f && fscanf(f, "%u", &total) == 1, "cannot read %s", argv[1]);
    uint32_t *ids = checked_malloc(total * sizeof(*ids));
    for (unsigned i = 0; i < total; ++i) check(fscanf(f, "%u", ids + i) == 1, "%s: too few ids", argv[1]);
    fclose(f);
    const unsigned decode = (unsigned)atoi(argv[2]), rounds = (unsigned)atoi(argv[3]);
    unsigned contexts[16], count = 0;
    for (char *s = strtok(argv[4], ","); s && count < 16; s = strtok(NULL, ",")) contexts[count++] = (unsigned)atoi(s);
    const char *binary[2], *settings[2][16];
    int binaries = 0, n = 0;
    for (int i = 5; i < argc; ++i) {
        if (strchr(argv[i], '=') && binaries) {
            check(n < 15, "too many settings");
            settings[binaries - 1][n++] = argv[i];
            continue;
        }
        check(binaries < 2, "at most two binaries");
        if (binaries) settings[binaries - 1][n] = NULL;
        binary[binaries++] = argv[i], n = 0;
        settings[binaries - 1][n++] = "MODEL_DRAFT=0";
    }
    settings[binaries - 1][n] = NULL;
    struct server s[2];
    for (int b = 0; b < binaries; ++b) server_open(s + b, binary[b], settings[b]);
    printf("binary context round prefill_ms prefill_J decode_tok_s decode_mJ_per_token\n");
    for (unsigned c = 0; c < count; ++c) {
        check(1000 + contexts[c] + decode <= total, "%s: too few ids for %u + %u", argv[1], contexts[c], decode);
        for (unsigned r = 0; r < rounds; ++r)
            for (int k = 0; k < (binaries == 2 ? 4 : 1); ++k) {
                const int b = k == 1 || k == 2;
                server_generate(s + b, ids, 2, 1);
                const struct measurement p = server_generate(s + b, ids + 1000, contexts[c], 1);
                const struct measurement d = server_generate(s + b, ids + 1000, contexts[c], decode);
                printf("%d %u %u %.1f %.3f %.1f %.2f\n", b, contexts[c], r, p.prefill_ms, p.joules,
                       1e3 * d.decode_steps / d.decode_ms, 1e3 * d.joules / (d.decode_steps + 1));
                fflush(stdout);
            }
    }
    for (int b = binaries - 1; b >= 0; --b) server_close(s + b);  // the second holds a copy of the first's stdin
    return 0;
}
