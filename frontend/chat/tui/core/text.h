// Terminal cell width and small parsers for wire text.
#pragma once

#include <stdbool.h>
#include <stdint.h>
#include <wchar.h>

// Cells occupied by one character. Unprintable characters count as one cell.
int character_width(wchar_t value);

int hex_value(char byte);
// Reads a decimal number at *cursor, stopping at end. Fails on no digits or overflow.
bool parse_count(const char **cursor, const char *end, uint64_t *count);
