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

## Layout

| Directory | Contents | Depends on |
|---|---|---|
| `core/` | Buffers, wide text, parsing, file descriptors, signals. | libc |
| `model/` | Plain data: `message`, `settings` (and its parser), `command` table, `catalog`. | `core/` |
| `backend/` | The Python session process: spawn, frame queue, exit handling, wire decoding. | `core/` |
| `app/` | `struct app`, applying backend frames (`session`), user intents (`actions`), key dispatch (`input`), event loop (`loop`). | all of the above, `views/` |
| `views/` | Everything that draws or reads keys. One screen element per file pair. | `app/`, `model/`, `core/` |
| `debug/` | Mock backend and the launcher script for the debug build. Not part of the release binary. | `backend/wire`, `core/` |

`core/`, `model/` and `backend/` never include `curses.h`.

## Views

Each view exports `<name>_draw(app, ...)` and, if it takes input, `<name>_handle_key(app, key, special)`. A view reads `struct app`, draws, and changes state only through `app_*` and `session_*` functions or its own fields.

| View | Role |
|---|---|
| `chat_view` | Main screen. Composes the views below and routes keys. |
| `header_view` | Top row: name, project folder, status. |
| `transcript_view`, `message_row` | Scrolling conversation, one row per message. |
| `command_menu`, `model_picker`, `menu_list` | The list above the divider. The first two feed `menu_list`. |
| `status_bar` | Model, Settings hint, context usage. Owns the click regions of that row. |
| `composer_view` | Prompt line and prompt editing. |
| `settings_sheet` | Modal settings panel. |
| `help_view` | Full-screen help. |
| `viewport`, `draw`, `theme` | Wrapped scrolling lines, clipped text, text attributes. |

Screens stack as flags on `struct app`: `help` and `panel` (settings) sit above the chat view, `picker` and `confirm` change what it shows. `app/input.c` tries them in that order.

## Conventions

- `snake_case` for files and symbols. A symbol starts with its module: `command_menu_draw`, `child_spawn`, `settings_parse`.
- A header per source file, `#pragma once`, include paths relative to this directory (`#include "core/buffer.h"`).
- Start each `.c` with `#include "core/platform.h"`, which sets the feature macros the wide-character ncurses API needs.
- Warnings are errors, with no exceptions for unused functions.
