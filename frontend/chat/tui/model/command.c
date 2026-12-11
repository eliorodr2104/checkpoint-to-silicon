#include "core/platform.h"
#include "model/command.h"
#include "model/settings.h"

const struct command commands[COMMAND_COUNT] = {
    {L"/models",      L"Choose a model", CMD_MODELS, 0},
    {L"/settings",    L"Local model settings", CMD_SETTINGS, 0},
    {L"/experiments", L"Decoder experiments and KV storage", CMD_EXPERIMENTS, 0},
    {L"/interface",   L"Theme, reasoning view and mouse", CMD_INTERFACE, 0},
    {L"/effort",      L"Change reasoning effort", CMD_SETTING, EFFORT},
    {L"/ram",         L"Change the RAM budget", CMD_SETTING, RAM},
    {L"/context",     L"Change the context window", CMD_SETTING, CONTEXT},
    {L"/output",      L"Set the maximum tokens per generation", CMD_SETTING, OUTPUT},
    {L"/qsa",         L"Choose sparse or dense attention", CMD_SETTING, QSA_INDEX},
    {L"/kv",          L"Choose the KV format and storage", CMD_SETTING, KV_CACHE},
    {L"/theme",       L"Auto, dark or light colors", CMD_SETTING, THEME},
    {L"/mouse",       L"Mouse on, or off to select text", CMD_SETTING, MOUSE},
    {L"/think",       L"Show or hide reasoning", CMD_THINK, 0},
    {L"/copy",        L"Copy the last answer", CMD_COPY, 0},
    {L"/reset",       L"Start a new conversation", CMD_RESET, 0},
    {L"/help",        L"Show shortcuts", CMD_HELP, 0},
    {L"/quit",        L"Exit chat", CMD_QUIT, 0},
    {L"/borrow",      NULL, CMD_SETTING, EXPERT_BORROW},
    {L"/scheduler",   NULL, CMD_SETTING, EXPERT_SCHEDULER},
    {L"/ple",         NULL, CMD_SETTING, PLE_PREFETCH},
    {L"/draft",       NULL, CMD_SETTING, DRAFT},
    {L"/reasoning",   NULL, CMD_SETTING, REASONING},
};

size_t command_match(const wchar_t *prefix, size_t length, const struct settings *settings, size_t matches[COMMAND_COUNT])
{
    size_t n = 0;
    for (size_t i = 0; i < COMMAND_COUNT; i++) {
        const struct command *command = &commands[i];
        if (!command->description || wcsncmp(command->name, prefix, length)) continue;
        if (command->kind == CMD_SETTING && !setting_available(settings, command->setting)) continue;
        matches[n++] = i;
    }
    return n;
}

bool command_parse(const wchar_t *text, struct command_call *call)
{
    if (text[0] != L'/') return false;
    size_t length = 1;
    while (text[length] && text[length] != L' ') length++;
    for (size_t i = 0; i < COMMAND_COUNT; i++) {
        if (wcslen(commands[i].name) != length || wcsncmp(commands[i].name, text, length)) continue;
        const wchar_t *argument = text + length;
        while (*argument == L' ') argument++;
        *call = (struct command_call){&commands[i], argument};
        return true;
    }
    return false;
}
