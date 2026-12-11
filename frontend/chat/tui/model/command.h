// Slash commands: the table behind the command popup and the palette, and the parser that turns a typed line into a
// command.
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <wchar.h>

#define COMMAND_COUNT 29

enum command_kind {
    CMD_NEW, CMD_MODELS, CMD_COMPACT, CMD_COPY, CMD_QUIT,
    CMD_HELP, CMD_STATUS, CMD_THINK, CMD_TOOLS,
    CMD_SETTINGS, CMD_EXPERIMENTS, CMD_INTERFACE,
    CMD_SETTING  // /<setting> [value], see command.setting
};

// description: a few words for the popup and the palette. A command without one is an alias or a shortcut to one
// setting: it runs when typed, but is not offered. keys: the shortcut that does the same, shown in the palette.
// group names its section of the popup.
struct command {
    const wchar_t *name, *description;
    enum command_kind kind;
    int setting;
    const wchar_t *group, *keys;
};
struct settings;
extern const struct command commands[COMMAND_COUNT];

// Whether a command is offered now: it has a description, and a setting it changes exists in this decoder.
bool command_offered(const struct command *command, const struct settings *settings);
// Writes the indexes of the offered commands that start with prefix (length characters) into matches and returns
// how many.
size_t command_match(const wchar_t *prefix, size_t length, const struct settings *settings, size_t matches[COMMAND_COUNT]);

// A line typed by the user, understood as a command. argument points into the line, past the spaces.
struct command_call { const struct command *command; const wchar_t *argument; };
// False if text is not a known "/name [argument]". Such a line is an ordinary prompt.
bool command_parse(const wchar_t *text, struct command_call *call);
