// Tokenizer on the reference model: ids equal to Hugging Face tokenizers for a sample with an added token, digits,
// accents and runs of spaces, and decode gives the text back.
// Usage: test_tokenizer MODEL_DIR
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/frontend/tokenizer.h"

int main(int argc, char **argv)
{
    if (argc != 2) { fputs("usage: test_tokenizer MODEL_DIR\n", stderr); return 2; }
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
