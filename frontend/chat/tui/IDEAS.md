# Ideas not built yet

Small features seen in other terminal chats, left out to keep each change small. One line of motivation each.
Built from this list: input history (Up/Down), `/copy`, the spinner with elapsed seconds, the editing keys, resize,
folded tool output (Ctrl-O), live tokens per second (shown when the backend sends `STATUS`), mouse-wheel scroll,
the command palette, Markdown in answers, `/compact`, Cmd-P and Cmd-A through the kitty keyboard protocol, the
terminal's own palette as the default theme, pi's skills and prompt templates.

- **Wheel down without the workaround.** ncurses 6.0 reports wheel up as button 4 but fails `getmouse()` on wheel
  down, so that failure is read as wheel down. A newer ncurses (mouse version 2) or reading SGR sequences by hand
  would make it exact.
- **Choose dark or light from the terminal's background.** `ESC ] 11 ; ? BEL` returns the background color; with it
  the fixed themes could pick themselves. The default theme already uses the terminal's palette, so this only
  matters for `dark`/`light`, and costs one more query with a timeout at start.
- **More named themes.** gruvbox, Solarized, Catppuccin as fixed hex sets, one entry each in `themes[]`, for
  terminals whose 16 colors are not set up. Or read pi's theme JSON files into our roles.
- **Project skills in the system prompt.** pi lists every skill's name and description so the model can pick one.
  With an 8K window only the workspace's own skills fit, and `read` must be allowed to open them; measure on the
  real model first.
- **Tools as executables.** `.c2si/tools/name` with a manifest and an executable that reads JSON arguments: the
  first step of plugins, see DESIGN.md "Plugins".
- **Cmd-Z undo in the prompt.** With the kitty protocol on, Cmd-Z reaches the interface; an undo stack for the prompt
  would make it useful.
- **Automatic compaction.** pi summarizes on its own when the context is nearly full. `/compact` works by hand; doing
  it automatically needs the backend to decide before a turn, and a measured threshold on the real model.
- **A `bash` tool.** pi's fourth tool. It needs a sandbox and an approval for each command before a local model may
  run shell commands.
- **Bracketed paste.** A pasted block with newlines or an Escape should stay text and never submit or become Alt keys.
  Needs `CSI ? 2004 h` and one more key source in `read_key`.
- **Persist interface settings.** Theme, mouse and reasoning view reset every run. A tiny file under
  `~/.config/c2si` would keep them.
- **Persist the input history.** Up works across restarts in a shell. Same file idea, 100 lines at most.
- **Resume a conversation (`/resume`).** The backend owns the history, so this needs saved sessions and a `LOAD`
  frame first, as pi keeps them.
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
