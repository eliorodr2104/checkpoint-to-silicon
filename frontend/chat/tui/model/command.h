// Slash commands offered in the prompt menu.
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <wchar.h>

#define COMMAND_COUNT 13

struct command { const wchar_t *name, *description; };
struct settings;
extern const struct command commands[COMMAND_COUNT];

// Writes the indexes of the commands that start with prefix (length characters) into matches and returns
// how many. Model-specific shortcuts require a matching setting on the active decoder.
size_t command_match(const wchar_t *prefix, size_t length, const struct settings *settings, size_t matches[COMMAND_COUNT]);
