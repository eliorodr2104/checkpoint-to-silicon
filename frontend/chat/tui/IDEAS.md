# Ideas not built yet

Small features seen in other terminal chats, left out to keep each change small. One line of motivation each.
Built from this list: input history (Up/Down), `/copy`, the spinner with elapsed seconds, the editing keys, resize,
folded tool output (Ctrl-O), live tokens per second (shown when the backend sends `STATUS`).

- **Mouse-wheel scroll.** Wheel over the transcript is the first thing people try. The system ncurses here is mouse
  protocol version 1, which has no wheel buttons, so it needs either ncurses 6 with `NCURSES_MOUSE_VERSION` 2 or
  reading the SGR sequences by hand.
- **Bracketed paste.** A pasted block with newlines or an Escape should stay text and never submit or become Alt keys.
  Needs `CSI ? 2004 h` and one more key source in `read_key`.
- **Persist interface settings.** Theme, mouse and reasoning view reset every run. A tiny file under
  `~/.config/c2si` would keep them.
- **Persist the input history.** Up works across restarts in a shell. Same file idea, 100 lines at most.
- **Resume a conversation.** The backend owns the transcript, so this needs a `LOAD` frame and saved turns first.
- **Queue the next prompt while a reply runs.** Type ahead instead of waiting. Settings already have a queue to copy.
- **Search in the transcript.** `/` and `n` in the scrolled view to find an earlier answer in a long session.
- **Reverse history search (Ctrl-R).** Faster than Up when the history is long.
- **Copy a code block, not the whole answer.** `/copy 2` for the second fenced block, which is what is usually wanted.
- **Edit and resend the last prompt.** Up then Enter does it now, but it adds a turn. A real edit would replace it.
- **Syntax colors for fenced code.** Easier to read long answers. Needs a tokenizer per language, so keep it small.
- **Terminal title and bell.** Set the title to the workspace and ring the bell when a long reply ends, so a
  background tab gets noticed.
- **Fold one tool call, not all.** Ctrl-O opens every call's output. A focus on one call (Up into the transcript)
  would open just that one.
- **Send STATUS from session.py.** The runtime's METRICS line already has the footprint, the KV bytes and the
  timings; forwarding them as `STATUS` would fill the live speed without any runtime change.
- **24-bit color.** The tokens are written in hex but mapped to the 256-color palette, because the system ncurses
  (6.0) has no direct color. A newer ncurses, or drawing SGR sequences by hand, would use them as they are.
