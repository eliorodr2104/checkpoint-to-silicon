# Terminal chat interface

A C17 program that links only the system ncurses. `frontend/chat/app.py` starts it as

```
build/chat-ui PYTHON SESSION_SCRIPT WORKSPACE (LABEL BINARY MODEL_DIRECTORY)...
```

and it starts `frontend/chat/session.py` as a child process. The two talk over a line protocol, `VERB<TAB>hex(payload)`, on the child's stdin and stdout.

```sh
make chat-ui                  # from the repository root, writes build/chat-ui
make -C frontend/chat/tui     # the same, standalone
python3 -B tests/test_chat_terminal.py
```

## Debug build and mock model

The debug build uses `-O0 -g3` and the address and undefined-behavior sanitizers (`SANITIZE=` turns them off). It runs against `debug/mock_session.c`, a backend that speaks the same wire protocol but runs no model. It thinks for a moment, then answers `You said: <your text>`, and it applies the Settings panel values. Use it to work on the interface without a compiled checkpoint.

| From the repository root | In this folder | Does |
|---|---|---|
| `make chat-ui-debug` | `make debug` | Build `build/debug/chat-ui` and `build/debug/mock-session`. |
| `make chat-debug` | `make run-debug` | Rebuild and open the debug interface on the mock model. |
| `make install-cli-debug` | `make install-debug` | Install `c2si-debug` into `~/.local/bin` (`BINDIR=` to change). |
| | `make uninstall-debug` | Remove it. |

`c2si-debug [WORKSPACE]` rebuilds before it starts, so it always runs the code you last saved. It will not overwrite a file in `BINDIR` that this Makefile did not install.

Zed: `.zed/tasks.json` here (open this folder) and at the repository root (open the whole project) define the same tasks. `compile_flags.txt` gives clangd the include path. `tests/test_chat_mock.py` checks the mock against the protocol.

## Stopping a reply

Esc or Ctrl-C while a reply streams sends a `STOP` frame (empty payload) and keeps the chat open. The backend must end the turn at once, keep what it has already sent, and finish with `DONE`, as it does after any reply. A pending tool confirmation is declined first (`NO`, then `STOP`). If `DONE` has not arrived after 4 seconds, or Ctrl-C is pressed again meanwhile, the interface falls back to the hard cancel: it closes the backend and opens a new session, which keeps the transcript but not the model's history. With no reply running, Ctrl-C exits.

`session.py` reads `STOP` on a thread (`Wire.watch`). It kills the native decoder, since a running generation cannot be cancelled, keeps the partial reply so "Continue" works, and sends `NOTICE` then `DONE`. The decoder restarts on the next request and prefills the whole prompt again. `debug/mock_session.c` stops between words.

## Editing keys

Every key goes through one table in `views/composer/prompt_editor.c`, so adding a shortcut is one line.

| Keys | Action |
| --- | --- |
| Ctrl-A / Ctrl-E | start / end of the line |
| Ctrl-B / Ctrl-F / Ctrl-P / Ctrl-N, arrows | move by character or row |
| Alt-B / Alt-F, Alt-← / Alt-→, Ctrl-← / Ctrl-→ | move by word |
| Ctrl-U / Ctrl-K | cut to the start / end of the line (Ctrl-K at the end joins the next line) |
| Ctrl-W, Alt-Backspace / Alt-D | cut the word before / after the cursor |
| Ctrl-Y | paste the last cut text |
| Up / Down on the first / last row | recall the prompts sent earlier in this run; Down past the newest brings back the draft |
| Ctrl-D | delete a character; exits when the prompt is empty |
| Ctrl-J, Alt-Enter, `\` then Enter | new line |
| Ctrl-S, Alt-A | select the whole prompt; typing or Backspace replaces it, an arrow or Esc ends it |

What a terminal sends decides what works:

- **Alt needs Option as Meta.** Terminal.app: Settings → Profiles → Keyboard → "Use Option as Meta key". iTerm2: Profiles → Keys → "Left Option key: Esc+". Ghostty: `macos-option-as-alt = true`. kitty: `macos_option_as_alt yes`. WezTerm: `send_composed_key_when_left_alt_is_pressed = false`. Terminals that send Esc then the letter work with no setting (Linux terminals do).
- **Cmd never reaches the interface.** Terminals keep every Cmd shortcut for themselves, and Cmd-A selects the whole terminal window, so select-all in the prompt is Ctrl-S, which every terminal delivers. To make Cmd-A do it too, bind it in the terminal to send Ctrl-S (`0x13`): iTerm2 Keys → add `⌘A` → "Send Hex Code" `0x13`; Ghostty `keybind = super+a=text:\x13`; kitty `map cmd+a send_text all \x13`; WezTerm `{ key = 'a', mods = 'CMD', action = act.SendString '\x13' }`. Terminal.app cannot override a menu shortcut. Terminals that report keys in the kitty protocol (`CSI 97;9u`) are understood directly.
- Cmd-← / Cmd-→ (`CSI 1;9D/C`, line start / end) work only where the terminal sends them: kitty and Ghostty do, Terminal.app and iTerm2 need a binding that sends Ctrl-A / Ctrl-E.
- An Escape sent together with the next character in one burst, for example pasted text, is read as Alt with that character. A lone Esc is told apart after 25 ms.

## Layout

| Directory | Contents | Depends on |
|---|---|---|
| `core/` | Buffers, wide text, parsing, file descriptors, signals. | libc |
| `model/` | Plain data: `message`, `settings` (and its parser), `command` table, `catalog`. | `core/` |
| `backend/` | The Python session process: spawn, frame queue, exit handling, wire decoding. | `core/` |
| `app/` | `struct app`, applying backend frames (`session`), user intents (`actions`), key dispatch (`input`), event loop (`loop`). | all of the above, `views/` |
| `views/` | Everything that draws or reads keys, in one folder per section of the screen. | `app/`, `model/`, `core/` |
| `debug/` | Mock backend and the launcher script for the debug build. Not part of the release binary. | `backend/wire`, `core/` |

`core/`, `model/` and `backend/` never include `curses.h`.

## Views

`views/` has one folder per section of the screen. Each view exports `<name>_draw(app, ...)` and, if it takes input, `<name>_handle_key(app, key, special)`. A view reads `struct app`, draws, and changes state only through `app_*` and `session_*` functions or its own fields. Include paths follow the folders: `#include "views/composer/prompt_editor.h"`.

| Folder | Files | Role |
|---|---|---|
| `chat/` | `chat_view`, `header_view`, `status_bar` | Main screen. `chat_view` composes everything and routes keys. The header is the top row (the workspace with `~` for the home folder, cut on the left when it does not fit, and the session state), the status bar is the bottom row (model, Settings hint, context usage) and owns its click regions. |
| `transcript/` | `transcript_view`, `message_row` | The scrolling conversation, one row per message. |
| `composer/` | `composer_view`, `prompt_editor`, `command_menu` | The prompt line: drawing it, editing its text, and the slash-command suggestions above it. |
| `overlays/` | `settings_sheet`, `help_view`, `model_picker` | What opens over or beside the chat: the modal settings panel, the full-screen help and the model list. |
| `shared/` | `menu_list`, `viewport`, `draw`, `theme` | Pieces used by several sections: the selectable list, wrapped scrolling lines, clipped text, text attributes. |

Screens stack as flags on `struct app`: `help` and `panel` (settings) sit above the chat view, `picker` and `confirm` change what it shows. `app/input.c` tries them in that order.

## Conventions

- `snake_case` for files and symbols. A symbol starts with its module: `command_menu_draw`, `child_spawn`, `settings_parse`.
- A header per source file, `#pragma once`, include paths relative to this directory (`#include "core/buffer.h"`).
- Start each `.c` with `#include "core/platform.h"`, which sets the feature macros the wide-character ncurses API needs.
- Warnings are errors, with no exceptions for unused functions.
