#include "core/platform.h"
#include "model/command.h"
#include "model/settings.h"

#include <stdlib.h>
#include <string.h>

#include "core/buffer.h"

// The set other terminal agents share (Claude Code, Codex CLI, OpenCode, pi): new, model, compact, copy, help,
// status, settings, theme, exit. Then what is ours: reasoning and tool output, and the decoder experiments.
struct command commands[COMMAND_COUNT] = {
    {L"/new",         L"New conversation", CMD_NEW, 0, L"session", NULL},
    {L"/model",       L"Switch model", CMD_MODELS, 0, L"session", L"Tab"},
    {L"/compact",     L"Summarize to free context", CMD_COMPACT, 0, L"session", NULL},
    {L"/copy",        L"Copy the last answer", CMD_COPY, 0, L"session", NULL},
    {L"/exit",        L"Quit", CMD_QUIT, 0, L"session", L"Ctrl-D"},
    {L"/help",        L"Keys and commands", CMD_HELP, 0, L"view", L"Ctrl-G"},
    {L"/status",      L"Memory, speed, context", CMD_STATUS, 0, L"view", NULL},
    {L"/think",       L"Show or hide reasoning", CMD_THINK, 0, L"view", L"Ctrl-T"},
    {L"/tools",       L"Show or hide tool output", CMD_TOOLS, 0, L"view", L"Ctrl-O"},
    {L"/theme",       L"Theme: terminal, dark, light", CMD_SETTING, THEME, L"view", NULL},
    {L"/settings",    L"Model settings", CMD_SETTINGS, 0, L"model", L"Ctrl-S"},
    {L"/experiments", L"Decoder experiments", CMD_EXPERIMENTS, 0, L"model", NULL},
    // Aliases other agents use, and the commands this chat had before.
    {L"/models",      NULL, CMD_MODELS, 0, NULL, NULL},
    {L"/clear",       NULL, CMD_NEW, 0, NULL, NULL},
    {L"/reset",       NULL, CMD_NEW, 0, NULL, NULL},
    {L"/quit",        NULL, CMD_QUIT, 0, NULL, NULL},
    {L"/interface",   NULL, CMD_INTERFACE, 0, NULL, NULL},
    // One setting each, with an optional value: "/effort high". Also on the settings pages.
    {L"/effort",      NULL, CMD_SETTING, EFFORT, NULL, NULL},
    {L"/ram",         NULL, CMD_SETTING, RAM, NULL, NULL},
    {L"/context",     NULL, CMD_SETTING, CONTEXT, NULL, NULL},
    {L"/output",      NULL, CMD_SETTING, OUTPUT, NULL, NULL},
    {L"/qsa",         NULL, CMD_SETTING, QSA_INDEX, NULL, NULL},
    {L"/kv",          NULL, CMD_SETTING, KV_CACHE, NULL, NULL},
    {L"/mouse",       NULL, CMD_SETTING, MOUSE, NULL, NULL},
    {L"/borrow",      NULL, CMD_SETTING, EXPERT_BORROW, NULL, NULL},
    {L"/scheduler",   NULL, CMD_SETTING, EXPERT_SCHEDULER, NULL, NULL},
    {L"/ple",         NULL, CMD_SETTING, PLE_PREFETCH, NULL, NULL},
    {L"/draft",       NULL, CMD_SETTING, DRAFT, NULL, NULL},
    {L"/reasoning",   NULL, CMD_SETTING, REASONING, NULL, NULL},
};

bool command_offered(const struct command *command, const struct settings *settings)
{
    return command->description && (command->kind != CMD_SETTING || setting_available(settings, command->setting));
}

size_t command_match(const wchar_t *prefix, size_t length, const struct settings *settings, size_t matches[COMMAND_COUNT])
{
    size_t n = 0;
    for (size_t i = 0; i < COMMAND_COUNT; i++)
        if (command_offered(&commands[i], settings) && !wcsncmp(commands[i].name, prefix, length)) matches[n++] = i;
    return n;
}

// The backend's names and descriptions live here; commands[] points at them.
static wchar_t plugin_names[COMMAND_PLUGINS][72], plugin_descriptions[COMMAND_PLUGINS][120];

static void copy_wide(wchar_t *out, size_t room, const char *text, size_t size)
{
    struct wide decoded = {0};
    out[0] = 0;
    if (wide_append_utf8(&decoded, text, size) && decoded.data) {  // controls become U+FFFD here
        const size_t n = decoded.len < room - 1 ? decoded.len : room - 1;
        wmemcpy(out, decoded.data, n);
        out[n] = 0;
        if (n < decoded.len && n) out[n - 1] = L'…';
    }
    free(decoded.data);
}

bool command_set_plugins(const char *lines, size_t size)
{
    for (size_t i = COMMAND_BUILTIN; i < COMMAND_COUNT; i++) commands[i] = (struct command){0};
    size_t slot = 0;
    for (const char *line = lines, *end = lines + size; line < end && slot < COMMAND_PLUGINS;) {
        const char *stop = memchr(line, '\n', (size_t)(end - line));
        if (!stop) stop = end;
        const char *tab = memchr(line, '\t', (size_t)(stop - line));
        if (!tab || tab == line) return false;
        plugin_names[slot][0] = L'/';
        copy_wide(plugin_names[slot] + 1, 71, line, (size_t)(tab - line));
        copy_wide(plugin_descriptions[slot], 120, tab + 1, (size_t)(stop - tab - 1));
        struct command_call taken;
        if (!command_parse(plugin_names[slot], &taken)) {
            const bool skill = !wcsncmp(plugin_names[slot], L"/skill:", 7);
            commands[COMMAND_BUILTIN + slot] = (struct command){plugin_names[slot], plugin_descriptions[slot][0]
                ? plugin_descriptions[slot] : L"(no description)", CMD_PROMPT, 0, skill ? L"skill" : L"prompt", NULL};
            slot++;
        }
        line = stop + 1;
    }
    return true;
}

bool command_parse(const wchar_t *text, struct command_call *call)
{
    if (text[0] != L'/') return false;
    size_t length = 1;
    while (text[length] && text[length] != L' ') length++;
    for (size_t i = 0; i < COMMAND_COUNT; i++) {
        if (!commands[i].name) continue;
        if (wcslen(commands[i].name) != length || wcsncmp(commands[i].name, text, length)) continue;
        const wchar_t *argument = text + length;
        while (*argument == L' ') argument++;
        *call = (struct command_call){&commands[i], argument};
        return true;
    }
    return false;
}
