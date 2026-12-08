#include "core/platform.h"
#include "backend/wire.h"

#include <string.h>

#include "core/text.h"

bool wire_decode(char *line, size_t length, char **verb, char **payload, size_t *size)
{
    char *wire = memchr(line, '\t', length);
    if (!wire || wire == line || memchr(line, '\0', (size_t)(wire - line))) return false;
    const size_t hex_size = length - (size_t)(wire + 1 - line);
    if (hex_size % 2) return false;
    *wire++ = '\0';
    const size_t bytes = hex_size / 2;
    for (size_t i = 0; i < bytes; i++) {
        const int hi = hex_value(wire[i * 2]), lo = hex_value(wire[i * 2 + 1]);
        if (hi < 0 || lo < 0) return false;
        wire[i] = (char)(hi * 16 + lo);
    }
    *verb = line;
    *payload = wire;
    *size = bytes;
    return true;
}
