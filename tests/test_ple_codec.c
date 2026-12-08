// A focused CMP-PLE-PRECISION fixture driver. Its streams contain only local test rows.
#include "../src/reference/ple_codec.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/common/util.h"

int main(int argc, char **argv)
{
    check(argc == 5 && (!strcmp(argv[1], "encode") || !strcmp(argv[1], "decode")),
          "usage: cmp-ple encode|decode PLAN SHA256 ROW_VALUES");
    const bool decoding = !strcmp(argv[1], "decode");
    char *end;
    errno = 0;
    const unsigned long width = strtoul(argv[4], &end, 10);
    check(!errno && end != argv[4] && !*end && width && width <= PLE_CODEC_MAX_ROW, "invalid row width");
    struct ple_codec codec = {0};
    check(!ple_codec_row_bytes(&codec), "an absent codec has no packed bytes");
    ple_codec_plan_read(&codec, argv[2], argv[3], (unsigned)width);
    const size_t row_bytes = ple_codec_row_bytes(&codec), bf16_bytes = width * sizeof(uint16_t);
    uint8_t packed[3 * PLE_CODEC_MAX_ROW];
    uint16_t source[PLE_CODEC_MAX_ROW];
    float values[PLE_CODEC_MAX_ROW], preview[PLE_CODEC_MAX_ROW];
    for (;;) {
        const size_t wanted = decoding ? row_bytes : bf16_bytes;
        const size_t got = fread(decoding ? (void *)packed : source, 1, wanted, stdin);
        if (!got) break;
        check(got == wanted, "incomplete fixture row");
        if (!decoding) check(ple_codec_encode(&codec, source, packed), "invalid BF16 row");
        check(ple_codec_decode(&codec, packed, values), "invalid packed row");
        if (!decoding) {
            check(ple_codec_preview(&codec, source, preview) && !memcmp(values, preview, width * sizeof(*values)),
                  "preview output differs from packed round-trip");
            check(fwrite(packed, 1, row_bytes, stdout) == row_bytes, "cannot write packed row");
        }
        check(fwrite(values, sizeof(float), width, stdout) == width, "cannot write decoded row");
    }
    check(!ferror(stdin) && !fflush(stdout), "cannot finish fixture streams");
    return 0;
}
