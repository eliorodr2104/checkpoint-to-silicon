// JSON reader: values, escapes, UTF-8, nesting and the errors it must reject.
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "../src/common/json.h"

static struct json *parse(const char *text)
{
    const char *error = NULL;
    struct json *value = json_parse(text, &error);
    assert(value && !error);
    return value;
}

static void rejects(const char *text)
{
    const char *error = NULL;
    assert(!json_parse(text, &error) && error);
}

int main(void)
{
    struct json *v = parse(" {\"a\": 1.5e2, \"b\": [true, false, null, -3], \"c\": {\"d\": \"x\"}, \"e\": []} ");
    assert(v->type == JSON_OBJECT && v->count == 4);
    assert(json_number(v, "a", 0) == 150);
    const struct json *b = json_get(v, "b");
    assert(b->type == JSON_ARRAY && b->count == 4 && b->items[0].boolean && !b->items[1].boolean);
    assert(b->items[2].type == JSON_NULL && b->items[3].number == -3);
    assert(!strcmp(json_string(json_get(v, "c"), "d", ""), "x"));
    assert(json_get(v, "e")->count == 0 && !json_get(v, "missing") && json_number(v, "missing", 7) == 7);
    json_free(v);

    // Escapes, \u to UTF-8 (2, 3 and 4 bytes via a surrogate pair), raw UTF-8 passthrough, embedded NUL.
    v = parse("\"q\\\"\\\\\\/\\n\\t \\u00e8 \\u20AC \\ud83d\\ude00 \xc3\xa0 \\u0000z\"");
    const char expected[] = "q\"\\/\n\t \xc3\xa8 \xe2\x82\xac \xf0\x9f\x98\x80 \xc3\xa0 \0z";
    assert(v->type == JSON_STRING && v->count == sizeof(expected) - 1 && !memcmp(v->string, expected, v->count));
    json_free(v);

    rejects("");
    rejects("{\"a\" 1}");
    rejects("[1, 2");
    rejects("[1,]");
    rejects("\"open");
    rejects("\"\\ud83d\"");
    rejects("\"\\x\"");
    rejects("{} x");
    rejects("tru");
    char deep[2000];
    memset(deep, '[', sizeof(deep) - 1);
    deep[sizeof(deep) - 1] = '\0';
    rejects(deep);
    puts("test_json: ok");
    return 0;
}
