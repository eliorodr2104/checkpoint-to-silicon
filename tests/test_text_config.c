// Check the compiler's EOS metadata precedence without opening any weights.
#include "../src/frontend/model.c"

#include <assert.h>
#include <unistd.h>

static void check_stops(char *directory, bool nested, const char *text, const unsigned *expected, unsigned n)
{
    const char *error = NULL;
    struct json *config = json_parse(text, &error);
    assert(config && !error);
    struct model m = {.directory = directory, .roles_absent = nested};
    read_stop_ids(&m, config);
    assert(m.stop_count == n && !memcmp(m.stop_ids, expected, n * sizeof(*expected)));
    json_free(config);
}

int main(void)
{
    char directory[] = "build/test-text-config.XXXXXX";
    assert(mkdtemp(directory));
    const char *nested = "{\"text_config\":{\"eos_token_id\":[3,4]}}";
    const char *flat = "{\"eos_token_id\":2,\"text_config\":{\"eos_token_id\":[3,4]}}";
    check_stops(directory, true, nested, (unsigned[]){3, 4}, 2);
    check_stops(directory, true, flat, (unsigned[]){2}, 1);
    check_stops(directory, false, flat, (unsigned[]){2}, 1);
    char *generation = path_join(directory, "generation_config.json");
    FILE *f = fopen(generation, "w");
    assert(f && fputs("{\"eos_token_id\":[1,2,3,4,5,6,7,8,9]}", f) >= 0 && !fclose(f));
    check_stops(directory, true, flat, (unsigned[]){1,2,3,4,5,6,7,8}, 8);
    assert(!unlink(generation));
    free(generation);
    assert(!rmdir(directory));
    puts("test_text_config: generation, top-level and nested EOS precedence");
    return 0;
}
