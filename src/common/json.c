#include "json.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "util.h"

enum { MAX_DEPTH = 512 };

struct parser {
    const char *at;
    const char *error;
    unsigned depth;
};

static void skip_space(struct parser *p)
{
    while (*p->at == ' ' || *p->at == '\n' || *p->at == '\r' || *p->at == '\t') ++p->at;
}

static bool failed(struct parser *p, const char *error)
{
    if (!p->error) p->error = error;
    return false;
}

static bool hex4(struct parser *p, uint32_t *code)
{
    *code = 0;
    for (int i = 0; i < 4; ++i) {
        char c = *p->at++;
        unsigned digit = c >= '0' && c <= '9' ? (unsigned)(c - '0')
                       : c >= 'a' && c <= 'f' ? (unsigned)(c - 'a' + 10)
                       : c >= 'A' && c <= 'F' ? (unsigned)(c - 'A' + 10) : 16;
        if (digit == 16) return failed(p, "bad \\u escape");
        *code = *code << 4 | digit;
    }
    return true;
}

static size_t put_utf8(char *out, uint32_t code)
{
    if (code < 0x80) { out[0] = (char)code; return 1; }
    if (code < 0x800) { out[0] = (char)(0xC0 | code >> 6); out[1] = (char)(0x80 | (code & 0x3F)); return 2; }
    if (code < 0x10000) {
        out[0] = (char)(0xE0 | code >> 12);
        out[1] = (char)(0x80 | (code >> 6 & 0x3F));
        out[2] = (char)(0x80 | (code & 0x3F));
        return 3;
    }
    out[0] = (char)(0xF0 | code >> 18);
    out[1] = (char)(0x80 | (code >> 12 & 0x3F));
    out[2] = (char)(0x80 | (code >> 6 & 0x3F));
    out[3] = (char)(0x80 | (code & 0x3F));
    return 4;
}

// p->at is on the opening quote.
static bool parse_string(struct parser *p, char **out, size_t *length)
{
    ++p->at;
    size_t capacity = 16, n = 0;
    char *text = checked_malloc(capacity);
    for (;;) {
        unsigned char c = (unsigned char)*p->at++;
        if (c == '"') break;
        if (c < 0x20) { free(text); return failed(p, c ? "control character in string" : "unterminated string"); }
        if (n + 4 >= capacity) text = checked_realloc(text, capacity *= 2);
        if (c != '\\') { text[n++] = (char)c; continue; }
        uint32_t code;
        switch (*p->at++) {
        case '"': code = '"'; break;
        case '\\': code = '\\'; break;
        case '/': code = '/'; break;
        case 'b': code = '\b'; break;
        case 'f': code = '\f'; break;
        case 'n': code = '\n'; break;
        case 'r': code = '\r'; break;
        case 't': code = '\t'; break;
        case 'u':
            if (!hex4(p, &code)) { free(text); return false; }
            if (code >= 0xD800 && code < 0xDC00) {
                uint32_t low;
                if (p->at[0] != '\\' || p->at[1] != 'u') { free(text); return failed(p, "lone high surrogate"); }
                p->at += 2;
                if (!hex4(p, &low)) { free(text); return false; }
                if (low < 0xDC00 || low > 0xDFFF) { free(text); return failed(p, "bad low surrogate"); }
                code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
            } else if (code >= 0xDC00 && code < 0xE000) {
                free(text);
                return failed(p, "lone low surrogate");
            }
            break;
        default:
            free(text);
            return failed(p, "bad escape");
        }
        n += put_utf8(text + n, code);
    }
    text[n] = '\0';
    *out = text;
    *length = n;
    return true;
}

static bool parse_value(struct parser *p, struct json *out);

static bool parse_items(struct parser *p, struct json *out, char close, bool members)
{
    ++p->at;
    if (++p->depth > MAX_DEPTH) return failed(p, "nesting too deep");
    size_t capacity = 0;
    out->items = NULL;
    out->count = 0;
    skip_space(p);
    if (*p->at == close) { ++p->at; --p->depth; return true; }
    for (;;) {
        if (out->count == capacity) {
            capacity = capacity ? capacity * 2 : 8;
            out->items = checked_realloc(out->items, capacity * sizeof(*out->items));
        }
        struct json *item = out->items + out->count;
        memset(item, 0, sizeof(*item));
        skip_space(p);
        if (members) {
            size_t length;
            if (*p->at != '"') return failed(p, "expected member name");
            if (!parse_string(p, &item->key, &length)) return false;
            if (strlen(item->key) != length) { ++out->count; return failed(p, "NUL in member name"); }
            skip_space(p);
            if (*p->at++ != ':') { ++out->count; return failed(p, "expected ':'"); }
        }
        ++out->count;  // counted before parsing, so json_free releases a partial item
        if (!parse_value(p, item)) return false;
        skip_space(p);
        if (*p->at == ',') { ++p->at; continue; }
        if (*p->at == close) { ++p->at; --p->depth; return true; }
        return failed(p, members ? "expected ',' or '}'" : "expected ',' or ']'");
    }
}

static bool literal(struct parser *p, const char *word)
{
    size_t length = strlen(word);
    if (strncmp(p->at, word, length)) return failed(p, "unexpected character");
    p->at += length;
    return true;
}

static bool parse_value(struct parser *p, struct json *out)
{
    skip_space(p);
    switch (*p->at) {
    case '{': out->type = JSON_OBJECT; return parse_items(p, out, '}', true);
    case '[': out->type = JSON_ARRAY; return parse_items(p, out, ']', false);
    case '"': out->type = JSON_STRING; return parse_string(p, &out->string, &out->count);
    case 't': out->type = JSON_BOOL; out->boolean = true; return literal(p, "true");
    case 'f': out->type = JSON_BOOL; out->boolean = false; return literal(p, "false");
    case 'n': out->type = JSON_NULL; return literal(p, "null");
    default:
        if (*p->at != '-' && (*p->at < '0' || *p->at > '9')) return failed(p, "unexpected character");
        char *end;
        out->type = JSON_NUMBER;
        out->number = strtod(p->at, &end);
        if (end == p->at) return failed(p, "bad number");
        p->at = end;
        return true;
    }
}

static void free_contents(struct json *value)
{
    free(value->key);
    if (value->type == JSON_STRING) free(value->string);
    if (value->type == JSON_ARRAY || value->type == JSON_OBJECT) {
        for (size_t i = 0; i < value->count; ++i) free_contents(value->items + i);
        free(value->items);
    }
}

struct json *json_parse(const char *text, const char **error)
{
    struct parser p = {text, NULL, 0};
    struct json *root = checked_malloc(sizeof(*root));
    memset(root, 0, sizeof(*root));
    bool ok = parse_value(&p, root);
    if (ok) {
        skip_space(&p);
        ok = *p.at == '\0' || failed(&p, "trailing characters");
    }
    if (!ok) {
        json_free(root);
        if (error) *error = p.error;
        return NULL;
    }
    return root;
}

void json_free(struct json *value)
{
    if (!value) return;
    free_contents(value);
    free(value);
}

const struct json *json_get(const struct json *object, const char *key)
{
    if (!object || object->type != JSON_OBJECT) return NULL;
    for (size_t i = 0; i < object->count; ++i)
        if (!strcmp(object->items[i].key, key)) return object->items + i;
    return NULL;
}

double json_number(const struct json *object, const char *key, double fallback)
{
    const struct json *value = json_get(object, key);
    if (!value || value->type == JSON_NULL) return fallback;
    check(value->type == JSON_NUMBER, "\"%s\" is not a number", key);
    return value->number;
}

bool json_bool(const struct json *object, const char *key, bool fallback)
{
    const struct json *value = json_get(object, key);
    if (!value || value->type == JSON_NULL) return fallback;
    check(value->type == JSON_BOOL, "\"%s\" is not a boolean", key);
    return value->boolean;
}

const char *json_string(const struct json *object, const char *key, const char *fallback)
{
    const struct json *value = json_get(object, key);
    if (!value || value->type == JSON_NULL) return fallback;
    check(value->type == JSON_STRING, "\"%s\" is not a string", key);
    return value->string;
}
