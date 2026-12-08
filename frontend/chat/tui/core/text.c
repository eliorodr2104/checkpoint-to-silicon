#include "core/platform.h"
#include "core/text.h"

int character_width(wchar_t value)
{
    const int width = wcwidth(value);
    return width < 0 ? 1 : width;
}

int hex_value(char byte)
{
    if (byte >= '0' && byte <= '9') return byte - '0';
    if (byte >= 'a' && byte <= 'f') return byte - 'a' + 10;
    if (byte >= 'A' && byte <= 'F') return byte - 'A' + 10;
    return -1;
}

bool parse_count(const char **cursor, const char *end, uint64_t *count)
{
    const char *p = *cursor;
    uint64_t value = 0;
    while (p < end && *p >= '0' && *p <= '9') {
        const unsigned digit = (unsigned)(*p++ - '0');
        if (value > (UINT64_MAX - digit) / 10) return false;
        value = value * 10 + digit;
    }
    if (p == *cursor) return false;
    *cursor = p;
    *count = value;
    return true;
}
