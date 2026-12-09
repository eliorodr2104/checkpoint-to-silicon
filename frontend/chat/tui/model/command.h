// Slash commands offered in the prompt menu.
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <wchar.h>

#define COMMAND_COUNT 12

struct command { const wchar_t *name, *description; };
extern const struct command commands[COMMAND_COUNT];

// Writes the indexes of the commands that start with prefix (length characters) into matches and returns
// how many. /effort is hidden unless the model has adjustable effort levels.
size_t command_match(const wchar_t *prefix, size_t length, bool has_effort, size_t matches[COMMAND_COUNT]);
