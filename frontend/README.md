# User interfaces

| Interface | Current entry point | Responsibility |
|---|---|---|
| [Compiler](compiler/) | `build/c2si`, implemented in [src/main.c](../src/main.c) | Inspect a local checkpoint, compile it and evaluate a binary. `compiler/` is the location for the future interactive compiler TUI. |
| [Chat](chat/run.py) | `python3 frontend/chat/run.py --binary BINARY --model MODEL_DIR --chat` | Read the tokenizer and chat template, render conversation turns, send token IDs to the binary and stream its output. It supports a single prompt, interactive chat and optional metrics. The current text client is the starting point for the chat TUI. |

Chat keeps reasoning on terminal stderr. Use `--show-reasoning` to include it on redirected stderr. If generation reaches the token budget or an end token before a visible answer, the client reports the reason on stderr and leaves the conversation at its last completed turn.

Use the [project quick start](../README.md#compile-and-use-a-local-checkpoint) for a runnable example. Inside the
compiler, [src/frontend/](../src/frontend/) is the checkpoint reader that builds the model's internal representation.
