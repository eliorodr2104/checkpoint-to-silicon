# Terminal chat interface

A C17 program that links only system libraries: ncurses, and IOKit with CoreFoundation to read the GPU load. `frontend/chat/app.py` starts it as

```
build/chat-ui PYTHON SESSION_SCRIPT WORKSPACE (LABEL BINARY MODEL_DIRECTORY)...
```

and it starts `frontend/chat/session.py` as a child process. The two talk over a line protocol, `VERB<TAB>hex(payload)`, on the child's stdin and stdout.

The look and the place of every value on screen are described in [DESIGN.md](DESIGN.md). Colors and glyphs are all in `views/shared/theme.c`.

```sh
make chat-ui                  # from the repository root, writes build/chat-ui
make -C frontend/chat/tui     # the same, standalone
python3 -B tests/test_chat_terminal.py
```

## Debug build and mock model

The debug build uses `-O0 -g3` and the address and undefined-behavior sanitizers (`SANITIZE=` turns them off). It runs against `debug/mock_session.c`, a backend that speaks the same wire protocol but runs no model. It thinks for a moment, then answers `You said: <your text>`, and it applies the Settings panel values. Some prompts show more: `tools` (a turn with tool calls and a question), `markdown` (every Markdown element, the color markup and escape sequences that must not reach the terminal), `many` (3000 lines, for scrolling), `status`, `long`. `/compact` is answered too. Use it to work on the interface without a compiled checkpoint.

| From the repository root | In this folder | Does |
|---|---|---|
| `make chat-ui-debug` | `make debug` | Build `build/debug/chat-ui` and `build/debug/mock-session`. |
| `make chat-debug` | `make run-debug` | Rebuild and open the debug interface on the mock model. |
| `make install-cli-debug` | `make install-debug` | Install `c2si-debug` into `~/.local/bin` (`BINDIR=` to change). |
| | `make uninstall-debug` | Remove it. |

`c2si-debug [WORKSPACE]` rebuilds before it starts, so it always runs the code you last saved. It will not overwrite a file in `BINDIR` that this Makefile did not install.

Zed: `.zed/tasks.json` here (open this folder) and at the repository root (open the whole project) define the same tasks. `compile_flags.txt` gives clangd the include path. `tests/test_chat_mock.py` checks the mock against the protocol.

## Stopping a reply

Esc or Ctrl-C while a reply streams sends a `STOP` frame (empty payload) and keeps the chat open. The backend must end the turn at once, keep what it has already sent, and finish with `DONE`, as it does after any reply. A pending tool confirmation is declined first (`NO`, then `STOP`). If `DONE` has not arrived after 4 seconds, or Ctrl-C is pressed again meanwhile, the interface falls back to the hard cancel: it closes the backend and opens a new session, which keeps the transcript but not the model's history. With no reply running, Ctrl-C clears a draft (Ctrl-Y brings it back) and exits when there is none.

`session.py` reads `STOP` on a thread (`Wire.watch`). It kills the native decoder, since a running generation cannot be cancelled, keeps the partial reply so "Continue" works, and sends `NOTICE` then `DONE`. The decoder restarts on the next request and prefills the whole prompt again. `debug/mock_session.c` stops between words.

## Editing keys

Every key goes through one table in `views/composer/prompt_editor.c`, so adding a shortcut is one line.

| Keys | Action |
| --- | --- |
| Ctrl-A / Ctrl-E | start / end of the line |
| Ctrl-B / Ctrl-F, arrows | move by character or row |
| Alt-B / Alt-F, Alt-← / Alt-→, Ctrl-← / Ctrl-→ | move by word |
| Ctrl-U / Ctrl-K | cut to the start / end of the line (Ctrl-K at the end joins the next line) |
| Ctrl-W, Alt-Backspace / Alt-D | cut the word before / after the cursor |
| Ctrl-Y | paste the last cut text |
| Up / Down on the first / last row | recall the prompts sent earlier in this run; Down past the newest brings back the draft |
| Ctrl-D | delete a character; exits when the prompt is empty |
| Ctrl-J, Alt-Enter, `\` then Enter | new line |
| Cmd-A (kitty protocol), Ctrl-A Ctrl-A, Alt-A | select the whole prompt (the first Ctrl-A goes to the start of the line); typing or Backspace replaces it, an arrow or Esc ends it, Ctrl-Y brings it back |

Outside the prompt: Cmd-P or Ctrl-P the palette (every command and key, fuzzy search), Ctrl-G the help, Ctrl-S the settings, Tab the models, Ctrl-T the reasoning, Ctrl-O the output of tool calls. PgUp / PgDn and the wheel scroll the chat; on an empty prompt Home goes to the top and End to the latest message. Esc closes a popup, then stops a running reply. There are no F keys. Why each key: [DESIGN.md](DESIGN.md#keys).

What a terminal sends decides what works:

- **Alt needs Option as Meta.** Terminal.app: Settings → Profiles → Keyboard → "Use Option as Meta key". iTerm2: Profiles → Keys → "Left Option key: Esc+". Ghostty: `macos-option-as-alt = true`. kitty: `macos_option_as_alt yes`. WezTerm: `send_composed_key_when_left_alt_is_pressed = false`. Terminals that send Esc then the letter work with no setting (Linux terminals do).
- **Cmd needs the kitty keyboard protocol.** At start the interface asks the terminal (`CSI ? u`) and, if it answers, turns the protocol on; then Cmd-P opens the palette and Cmd-A selects the prompt, and the placeholder, palette and help name the Cmd keys. kitty, Ghostty, WezTerm (`enable_kitty_keyboard = true`), foot and iTerm2 (Profiles → Keys → "Report keys using CSI u") answer; Terminal.app does not, and there the hints name Ctrl-P and Ctrl-A Ctrl-A. A terminal may still keep a Cmd key for itself: Rex binds `cmd+a` by default, so in `~/.config/rex/init.lua` add `rex.bind("cmd+a", "pane.send_key", { key = "cmd+a" })` (and the same for `cmd+p` if it is taken). Elsewhere, bind the key to send the Ctrl bytes: iTerm2 `⌘A` → "Send Hex Code" `0x01 0x01`; Ghostty `keybind = super+a=text:\x01\x01`; kitty `map cmd+a send_text all \x01\x01`; Cmd-P with `0x10`. None of these was tried on a real terminal yet. `C2SI_KITTY_KEYS=0` turns the query off.
- Cmd-← / Cmd-→ (`CSI 1;9D/C`, line start / end) work only where the terminal sends them: kitty and Ghostty do, Terminal.app and iTerm2 need a binding that sends Ctrl-A / Ctrl-E.
- An Escape sent together with the next character in one burst is read as Alt with that character. A lone Esc is told apart after 25 ms.
- **Pasted text is text.** The interface turns bracketed paste on (`CSI ? 2004 h`). A pasted block goes into the prompt whole: its line ends start new lines, tabs become spaces, other controls and escape sequences are dropped. It never sends a prompt or answers a question. In a terminal without bracketed paste, a pasted line end is Enter.

## Status and tool frames

`session.py` sends `TOOL`, `TOOLOUT` and `TOOLEND` for every call, `STATUS` while a reply streams and `STATS` then
`STATUS` when it ends. A backend that sends none of them still works: the interface infers what it can. The interface
sends `COMPACT` (payload: optional instructions) for `/compact`; the backend answers with the summary as `TEXT`, then
`NOTICE`, `CONTEXT` and `DONE`. For `/new` it sends `NEW` to an idle backend, which forgets the conversation, keeps the
model and the settings, and answers as it does at the start (`READY`, `SETTINGS`, `CONTEXT`, `COMMANDS`), then `DONE`.
A backend that is busy is closed instead and a new one starts.

| Frame | Payload | Without it |
|---|---|---|
| `TOOL` | `name<TAB>short arguments`, e.g. `read<TAB>src/main.c` (`Workspace tool name` is still read as `name`) | (required) |
| `TOOLOUT` | output of the running call, appended; shown folded under its line | no output to unfold; a confirmation preview becomes the output |
| `TOOLEND` | `ok`, `error` or `declined` | the call ends as done when any other frame arrives (failed on `ERROR`), declined when the user answers n; the duration is measured by the interface |
| `STATS` | the footnote of the reply, as text | no footnote |
| `STATUS` | `key value` lines: `decode_tps`, `prefill_tps`, `prompt_tokens`, `reused_tokens`, `ttft_ms`, `ssd_wait_ms`, `cache_hit_pct`, `kv_hot_bytes`, `kv_cold_bytes`, `sme on\|off`; unknown keys are ignored. The one after `STATS` replaces all that was known of the reply before | no tok/s, and `/status` leaves those rows out |

RAM, CPU and GPU are read by the interface itself (`core/machine.c`): the physical footprint and CPU time of the backend process and all its descendants (`proc_pid_rusage`), system memory and pressure (`host_statistics64`, `kern.memorystatus_vm_pressure_level`, `vm.swapusage`), CPU load (`HOST_CPU_LOAD_INFO`), GPU "Device Utilization %" (IOKit `IOAccelerator`) and SME hardware (`hw.optional.arm.FEAT_SME`). None of it needs privileges; it is sampled once a second.

`debug/mock_session.c` sends all of them: `tools` runs a turn with several calls, `status` reports every `STATUS` key, and every reply reports its speed while it streams.

## Markdown and colors

Answers are drawn as Markdown (headings, bold, italic, inline code, fenced blocks with their language, lists, quotes, links, tables) by `views/transcript/markdown.c`. A model, or any agent behind the backend, colors a phrase with `{green}text{/}` or `{success}text{/}`: the names are the terminal's palette (`black`, `red`, `green`, `yellow`, `blue`, `magenta`, `cyan`, `white`, `gray`) or the theme roles `accent`, `success`, `warning`, `danger`, `muted`, `strong` and `code`. The default theme, `terminal`, draws with the terminal's own 16 colors, so a gruvbox terminal gives a gruvbox chat; `/theme dark` and `/theme light` use fixed colors. Nothing from the model reaches the terminal as a control: `core/buffer.c` turns every control and non-printable character into `�` before parsing, and colors come only from the theme. The full table is in [DESIGN.md](DESIGN.md#markdown-and-colors-in-answers).

## pi skills and prompt templates

The backend reads pi's skills (`SKILL.md` under `.pi/skills` or `.agents/skills` in the workspace and the folders above it, `~/.pi/agent/skills`, `~/.agents/skills`) and prompt templates (`.md` files in `.pi/prompts`, `~/.pi/agent/prompts`) and sends them as a `COMMANDS` frame (`name<TAB>description` lines). They appear in the `/` menu and the palette: `/review focus` runs the template `review.md` with `$1` = focus, `/skill:pdf-tools file.pdf` loads that skill's instructions followed by the request. Nothing runs; only the text of the file reaches the model, when typed. The plan for the rest of pi's plugins is in [DESIGN.md](DESIGN.md#plugins-what-pi-has-and-a-plan-for-ours).

## Layout

| Directory | Contents | Depends on |
|---|---|---|
| `core/` | Buffers, wide text, wrapping, parsing, file descriptors, signals, and `machine` (memory, CPU, GPU from macOS). | libc, IOKit |
| `model/` | Plain data: `message` (with its tool calls), `status` (speed and runtime facts, and their parser), `settings` (and its parser), `command` table, `catalog`. | `core/` |
| `backend/` | The Python session process: spawn, frame queue, exit handling, wire decoding. | `core/` |
| `app/` | `struct app`, applying backend frames (`session`), user intents (`actions`), key dispatch (`input`), event loop (`loop`). | all of the above, `views/` |
| `views/` | Everything that draws or reads keys, in one folder per section of the screen. | `app/`, `model/`, `core/` |
| `debug/` | Mock backend and the launcher script for the debug build. Not part of the release binary. | `backend/wire`, `core/` |

`core/`, `model/` and `backend/` never include `curses.h`.

## Views

`views/` has one folder per section of the screen. Each view exports `<name>_draw(app, ...)` and, if it takes input, `<name>_handle_key(app, key, special)`. A view reads `struct app`, draws, and changes state only through `app_*` and `session_*` functions or its own fields. Include paths follow the folders: `#include "views/composer/prompt_editor.h"`.

| Folder | Files | Role |
|---|---|---|
| `chat/` | `chat_view`, `layout`, `header_view`, `status_line` | Main screen. `layout` places every part once per frame; `chat_view` draws them and routes keys. The header holds the workspace and the session mode, the status line the model, state, speed and resources. |
| `transcript/` | `transcript_view`, `message_row`, `tool_row`, `markdown` | The scrolling conversation: one gutter per turn, tool calls inside the answer that made them, answers drawn as Markdown. Heights are cached per message, so only the visible messages are wrapped. |
| `composer/` | `composer_view`, `prompt_editor`, `command_menu` | The rounded box with the prompt (or the allow/decline question) and its contextual keys, editing its text, and the slash-command popup above it. |
| `overlays/` | `settings_sheet`, `help_view`, `status_view`, `model_picker`, `palette` | Popups: settings, help, status details, the Models card and the command palette. |
| `shared/` | `theme`, `popup`, `menu_list`, `viewport`, `draw`, `units`, `terminal` | The design tokens, the popup frame, the selectable list, wrapped scrolling lines, clipped text and key hints, number formats, terminal modes. |

Popups stack as flags on `struct app`: `panel` (settings), `help`, `status_open` and `palette` lie over the chat view and take the keyboard in that order (`app/input.c`); `picker` and `confirm` change what the chat view shows.

## Conventions

- `snake_case` for files and symbols. A symbol starts with its module: `command_menu_draw`, `child_spawn`, `settings_parse`.
- A header per source file, `#pragma once`, include paths relative to this directory (`#include "core/buffer.h"`).
- Start each `.c` with `#include "core/platform.h"`, which sets the feature macros the wide-character ncurses API needs.
- Warnings are errors, with no exceptions for unused functions.
