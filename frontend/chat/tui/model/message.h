// One message of the conversation as shown in the transcript. The tool calls an answer made belong to it.
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <wchar.h>

#include "core/buffer.h"

enum tool_state { TOOL_RUNNING, TOOL_WAITING, TOOL_DONE, TOOL_FAILED, TOOL_DECLINED };

struct tool_call {
    struct wide name, args, output;  // output: what the backend sent (TOOLOUT) or the preview of a confirmation
    enum tool_state state;
    int64_t start, ms;               // clock_ms() at the start, and the duration once it ended
};

struct message {
    const wchar_t *role;  // "You", "Assistant", "System", "Error", "Performance"
    struct wide text, thought, stats;  // stats: the speed of the reply, shown as the footnote of the turn
    struct tool_call *tools;
    size_t tool_count, tool_capacity;
    bool has_thought;
    bool continued;  // the same turn as the message above: drawn under its gutter, without a second header
    // The transcript's layout cache: rows this message took when it last had this key (see transcript_view).
    uint64_t layout_key;
    size_t layout_rows;
};

// Adds a running tool call started at now. NULL when memory runs out.
struct tool_call *message_add_tool(struct message *message, int64_t now);
// Ends a running or waiting call with state.
void tool_call_finish(struct tool_call *call, enum tool_state state, int64_t now);
void message_free(struct message *message);
