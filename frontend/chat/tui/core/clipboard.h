// Copies text to the system clipboard.
#pragma once

#include <stdbool.h>
#include <stddef.h>

// Pipes UTF-8 text to pbcopy, wl-copy or xclip, whichever is installed. Without one it asks the terminal to do it
// with an OSC 52 sequence, which many terminals honour, also over ssh and tmux. False if nothing could be tried.
bool clipboard_copy(const char *text, size_t size);
