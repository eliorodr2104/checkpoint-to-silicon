// Tokenizer on the reference model: ids equal to Hugging Face tokenizers for a sample with an added token, digits,
// accents and runs of spaces, and decode gives the text back.
// Usage: test_tokenizer MODEL_DIR
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "../src/common/util.h"

#include "../src/frontend/tokenizer.h"

static void expect_segments(struct tokenizer *t, const struct tokenizer_segment *segments, size_t segment_count,
                            const uint32_t *expected, size_t count)
{
    uint32_t *actual;
    assert(tokenizer_encode_segments(t, segments, segment_count, &actual) == count);
    assert(!memcmp(expected, actual, count * sizeof(*expected)));
    free(actual);
}

static void synthetic(const char *scratch, const char *compiler)
{
    static const char json[] =
        "{\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":["
        "{\"type\": \"Split\", \"pattern\": {\"Regex\": \"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?[\\\\p{L}\\\\p{M}]+|\\\\p{N}| ?[^\\\\s\\\\p{L}\\\\p{M}\\\\p{N}]+[\\\\r\\\\n]*|\\\\s*[\\\\r\\\\n]+|\\\\s+(?!\\\\S)|\\\\s+\"}, \"behavior\": \"Isolated\"}"
        ",{\"type\":\"ByteLevel\",\"use_regex\":false}]},"
        "\"model\":{\"type\":\"BPE\",\"ignore_merges\":true,\"vocab\":"
        "{\"a\": 1, \"b\": 2, \"ab\": 3, \"Ì\": 4, \"ģ\": 5, \"aÌģ\": 6, \"!\": 7, \"!Ìģ\": 8, \"Ìģ!\": 9, \"<\": 10, \"S\": 11, \">\": 12, \"1\": 13, \"2\": 14, \"12\": 15}"
        ",\"merges\":[]},\"added_tokens\":[{\"id\":20,\"content\":\"<S>\",\"special\":true}]}";
    char *dir = path_join(scratch, "test-tokenizer.XXXXXX");
    assert(mkdtemp(dir));
    char *path = path_join(dir, "tokenizer.json");
    FILE *f = fopen(path, "wb");
    assert(f && fwrite(json, 1, sizeof(json) - 1, f) == sizeof(json) - 1 && !fclose(f));
    struct tokenizer *t = tokenizer_open(dir);
    const struct tokenizer_segment marked[] = {{"á12!́", sizeof("á12!́") - 1, false}, {"́!", sizeof("́!") - 1, false}};
    const uint32_t mark_ids[] = {6, 13, 14, 8, 4, 5, 7};
    expect_segments(t, marked, 2, mark_ids, sizeof(mark_ids) / sizeof(*mark_ids));
    const struct tokenizer_segment mixed[] = {{"<S>", 3, true}, {"<S>", 3, false}, {"<S>", 3, true},
                                               {"a", 1, false}, {"b", 1, false}, {"ab", 2, false}};
    const uint32_t mixed_ids[] = {20, 10, 11, 12, 20, 1, 2, 3};
    expect_segments(t, mixed, 6, mixed_ids, sizeof(mixed_ids) / sizeof(*mixed_ids));
    tokenizer_close(t);
    if (compiler) {
        char *input = path_join(dir, "segments.json");
        FILE *pieces = fopen(input, "wb");
        assert(pieces &&
               fputs("[{\"text\":\"<S>\",\"control\":true},{\"text\":\"<S>\",\"control\":false}]", pieces) >= 0 &&
               !fclose(pieces));
        const char *const command[] = {compiler, "tokenize", dir, "--segments", input, NULL};
        char *output;
        run_program(command, NULL, &output);
        assert(!strcmp(output, "4 20 10 11 12\n"));
        assert(!unlink(input));
        free(input), free(output);
    }
    assert(!unlink(path) && !rmdir(dir));
    free(path), free(dir);
    puts("test_tokenizer: Unicode marks and explicit segment controls match expected IDs");
}

int main(int argc, char **argv)
{
    if ((argc == 3 || argc == 4) && !strcmp(argv[1], "--synthetic")) {
        synthetic(argv[2], argc == 4 ? argv[3] : NULL);
        return 0;
    }
    if (argc != 2) { fputs("usage: test_tokenizer MODEL_DIR | --synthetic SCRATCH_DIR [COMPILER]\n", stderr); return 2; }
    static const char text[] = "Hello world! Ciao, così è.\n  123 4567  x\n\n<|im_start|>user\nIt's ok";
    static const uint32_t expected[] = {9707, 1879, 0,   356, 22516, 11,  68662, 11422, 624,    220, 220, 16,  17, 18,
                                        220,  19,   20,  21,  22,    220, 856,   271,   151644, 872, 198, 2132, 594, 5394};
    struct tokenizer *t = tokenizer_open(argv[1]);
    assert(tokenizer_vocabulary(t) == 151665);
    uint32_t *ids;
    size_t count = tokenizer_encode(t, text, strlen(text), &ids);
    assert(count == sizeof(expected) / sizeof(*expected) && !memcmp(ids, expected, sizeof(expected)));
    size_t length;
    char *back = tokenizer_decode(t, ids, count, &length);
    assert(length == strlen(text) && !strcmp(back, text));
    free(back);
    free(ids);
    tokenizer_close(t);
    puts("test_tokenizer: ok");
    return 0;
}
