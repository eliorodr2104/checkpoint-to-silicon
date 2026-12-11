#include "core/platform.h"
#include "core/buffer.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <wctype.h>

void *array_grow(void *memory, size_t *capacity, size_t need, size_t element)
{
    if (need <= *capacity) return memory;
    if (need > SIZE_MAX / element) return NULL;
    size_t size = *capacity ? *capacity : 64;
    while (size < need && size <= SIZE_MAX / element / 2) size *= 2;
    if (size < need) size = need;
    void *p = realloc(memory, size * element);
    if (p) *capacity = size;
    return p;
}

bool wide_append(struct wide *out, const wchar_t *text, size_t size)
{
    if (!size) return true;
    if (size >= SIZE_MAX - out->len) return false;
    wchar_t *p = array_grow(out->data, &out->cap, out->len + size + 1, sizeof(*p));
    if (!p) return false;
    out->data = p;
    memcpy(p + out->len, text, size * sizeof(*p));
    out->len += size;
    p[out->len] = L'\0';
    return true;
}

bool wide_append_utf8(struct wide *out, const char *text, size_t size)
{
    mbstate_t state = {0};
    wchar_t chunk[256];
    size_t count = 0;
    while (size) {
        wchar_t value;
        size_t used = mbrtowc(&value, text, size, &state);
        if (used == (size_t)-1 || used == (size_t)-2 || !used) {
            value = L'�';
            used = 1;
            memset(&state, 0, sizeof(state));
        }
        if (value == L'\t') value = L' ';
        else if (value != L'\n' && (value < 32 || (value >= 127 && value <= 159) || !iswprint(value))) value = L'�';
        chunk[count++] = value;
        if (count == sizeof(chunk) / sizeof(*chunk)) {
            if (!wide_append(out, chunk, count)) return false;
            count = 0;
        }
        text += used;
        size -= used;
    }
    return wide_append(out, chunk, count);
}

void wide_clear(struct wide *text)
{
    text->len = 0;
    if (text->data) text->data[0] = L'\0';
}

char *wide_to_utf8(const wchar_t *text, size_t *size)
{
    mbstate_t state = {0};
    const wchar_t *source = text;
    const size_t bytes = wcsrtombs(NULL, &source, 0, &state);
    *size = bytes == (size_t)-1 ? 0 : bytes;
    if (!*size) return NULL;
    char *encoded = malloc(bytes + 1);
    if (!encoded) return NULL;
    memset(&state, 0, sizeof(state));
    source = text;
    if (wcsrtombs(encoded, &source, bytes + 1, &state) != bytes) { free(encoded); *size = 0; return NULL; }
    return encoded;
}
