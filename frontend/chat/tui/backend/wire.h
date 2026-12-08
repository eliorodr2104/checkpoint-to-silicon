// Wire format shared with frontend/chat/session.py: one line per frame, "VERB<TAB>hex(payload)\n".
#pragma once

#include <stdbool.h>
#include <stddef.h>

// Splits a received line (without its newline) in place into a NUL-terminated verb and a decoded payload.
// Fails if the verb is empty or contains NUL, or the hex is malformed.
bool wire_decode(char *line, size_t length, char **verb, char **payload, size_t *size);
