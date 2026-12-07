// A small JSON reader for config.json, safetensors headers and tokenizer.json.
#pragma once

#include <stdbool.h>
#include <stddef.h>

enum json_type { JSON_NULL, JSON_BOOL, JSON_NUMBER, JSON_STRING, JSON_ARRAY, JSON_OBJECT };

struct json {
    enum json_type type;
    char *key;     // member name inside an object, else NULL
    size_t count;  // string bytes, or array/object items
    union {
        bool boolean;
        double number;
        char *string;        // UTF-8, NUL-terminated (may also contain NULs: use count)
        struct json *items;  // array elements or object members, in file order
    };
};

// Parses NUL-terminated text. Returns NULL and sets *error on malformed input.
struct json *json_parse(const char *text, const char **error);
void json_free(struct json *value);

// Object member by name, NULL when absent or when object is not an object. Linear scan.
const struct json *json_get(const struct json *object, const char *key);
// Typed member lookups: fallback when the member is absent or null; fail() on a wrong type.
double json_number(const struct json *object, const char *key, double fallback);
bool json_bool(const struct json *object, const char *key, bool fallback);
const char *json_string(const struct json *object, const char *key, const char *fallback);
