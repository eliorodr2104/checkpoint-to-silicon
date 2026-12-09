#include "core/platform.h"
#include "model/command.h"
#include "model/settings.h"

const struct command commands[COMMAND_COUNT] = {
    {L"/models", L"Choose a model"},
    {L"/settings", L"Local model settings"},
    {L"/experiments", L"Decoder experiments and KV storage"},
    {L"/effort",  L"Change reasoning effort"},
    {L"/ram",     L"Change the RAM budget"},
    {L"/context", L"Change the context window"},
    {L"/output",  L"Set the maximum tokens per generation"},
    {L"/qsa",     L"Choose sparse or dense attention"},
    {L"/kv",      L"Choose the KV format and storage"},
    {L"/think",   L"Show or hide reasoning"},
    {L"/reset",  L"Start a new conversation"},
    {L"/help",   L"Show shortcuts"},
    {L"/quit",   L"Exit chat"}
};

size_t command_match(const wchar_t *prefix, size_t length, const struct settings *settings, size_t matches[COMMAND_COUNT])
{
    size_t n = 0;
    for (size_t i = 0; i < COMMAND_COUNT; i++) {
        const wchar_t *name = commands[i].name;
        if (wcsncmp(name, prefix, length)) continue;
        if ((!wcscmp(name, L"/effort") && !settings->modes[EFFORT].count) ||
            (!wcscmp(name, L"/qsa") && !settings->modes[QSA_INDEX].current[0]) ||
            (!wcscmp(name, L"/kv") && !settings->modes[KV_CACHE].current[0])) continue;
        matches[n++] = i;
    }
    return n;
}
