// One turn of the conversation as shown in the transcript.
#pragma once

#include <stdbool.h>
#include <wchar.h>

#include "core/buffer.h"

struct message {
    const wchar_t *role;  // "You", "Assistant", "System", "Tool", "Error", "Performance", "Confirm action"
    struct wide text, thought;
    bool has_thought;
};
