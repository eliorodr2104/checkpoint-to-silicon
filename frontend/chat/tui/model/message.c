#include "core/platform.h"
#include "model/message.h"

#include <stdlib.h>

struct tool_call *message_add_tool(struct message *message, int64_t now)
{
    struct tool_call *calls = array_grow(message->tools, &message->tool_capacity, message->tool_count + 1, sizeof(*calls));
    if (!calls) return NULL;
    message->tools = calls;
    calls[message->tool_count] = (struct tool_call){.state = TOOL_RUNNING, .start = now};
    return &calls[message->tool_count++];
}

void tool_call_finish(struct tool_call *call, enum tool_state state, int64_t now)
{
    if (call->state != TOOL_RUNNING && call->state != TOOL_WAITING) return;
    call->state = state;
    call->ms = now - call->start;
}

void message_free(struct message *message)
{
    for (size_t i = 0; i < message->tool_count; i++) {
        free(message->tools[i].name.data);
        free(message->tools[i].args.data);
        free(message->tools[i].output.data);
    }
    free(message->tools);
    free(message->text.data);
    free(message->thought.data);
    free(message->stats.data);
}
