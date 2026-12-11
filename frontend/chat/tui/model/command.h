// Slash commands: the table behind the prompt menu, and the parser that turns a typed line into a command.
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <wchar.h>

#define COMMAND_COUNT 24

enum command_kind {
    CMD_MODELS, CMD_SETTINGS, CMD_EXPERIMENTS, CMD_INTERFACE,
    CMD_SETTING,  // /<setting> [value], see command.setting
    CMD_THINK, CMD_TOOLS, CMD_STATUS, CMD_COPY, CMD_RESET, CMD_HELP, CMD_QUIT
};

// A command without a description is valid but not offered in the menu. group names its section of the menu.
struct command { const wchar_t *name, *description; enum command_kind kind; int setting; const wchar_t *group; };
struct settings;
extern const struct command commands[COMMAND_COUNT];

// Writes the indexes of the commands that start with prefix (length characters) into matches and returns
// how many. Settings the active decoder does not offer are left out.
size_t command_match(const wchar_t *prefix, size_t length, const struct settings *settings, size_t matches[COMMAND_COUNT]);

// A line typed by the user, understood as a command. argument points into the line, past the spaces.
struct command_call { const struct command *command; const wchar_t *argument; };
// False if text is not a known "/name [argument]". Such a line is an ordinary prompt.
bool command_parse(const wchar_t *text, struct command_call *call);
