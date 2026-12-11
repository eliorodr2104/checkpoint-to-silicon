// Slash commands: the table behind the command popup and the palette, and the parser that turns a typed line into a
// command.
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <wchar.h>

#define COMMAND_BUILTIN 29                      // the interface's own commands
#define COMMAND_PLUGINS 128                     // room for the backend's: pi prompt templates and skills
#define COMMAND_COUNT (COMMAND_BUILTIN + COMMAND_PLUGINS)

enum command_kind {
    CMD_NEW, CMD_MODELS, CMD_COMPACT, CMD_COPY, CMD_QUIT,
    CMD_HELP, CMD_STATUS, CMD_THINK, CMD_TOOLS,
    CMD_SETTINGS, CMD_EXPERIMENTS, CMD_INTERFACE,
    CMD_SETTING,  // /<setting> [value], see command.setting
    CMD_PROMPT    // from the backend's COMMANDS frame: the line is sent as typed and the backend expands it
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
extern struct command commands[COMMAND_COUNT];  // empty slots have no name

// Replaces the backend's commands with the lines of a COMMANDS frame, "name<TAB>description" in UTF-8. A name in
// use by the interface is skipped. False if a line has no tab.
bool command_set_plugins(const char *lines, size_t size);

// Whether a command is offered now: it has a description, and a setting it changes exists in this decoder.
bool command_offered(const struct command *command, const struct settings *settings);
// Writes the indexes of the offered commands that start with prefix (length characters) into matches and returns
// how many.
size_t command_match(const wchar_t *prefix, size_t length, const struct settings *settings, size_t matches[COMMAND_COUNT]);

// A line typed by the user, understood as a command. argument points into the line, past the spaces.
struct command_call { const struct command *command; const wchar_t *argument; };
// False if text is not a known "/name [argument]". Such a line is an ordinary prompt.
bool command_parse(const wchar_t *text, struct command_call *call);
