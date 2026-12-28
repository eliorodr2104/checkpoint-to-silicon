# User interfaces

| Interface | Current entry point | Responsibility |
|---|---|---|
| [Compiler](compiler/) | `build/c2si`, implemented in [src/main.c](../src/main.c) | Inspect a local checkpoint, compile it and evaluate a binary. `compiler/` is the location for the future interactive compiler TUI. |
| [Chat](chat/run.py) | `python3 frontend/chat/run.py --binary BINARY --model MODEL_DIR --chat` | Read the tokenizer and chat template, render conversation turns, send token IDs to the binary and stream its output. It supports a single prompt, interactive chat and optional metrics. The plain CLI remains available for scripts. |
| [Terminal chat](chat/app.py) | `c2si` in the project directory (after `make install-cli`) | Start a local session with the first compiled model in the catalog. The C interface ([chat/tui](chat/tui/)) uses system ncurses. Qwen4 and Inkling can list and read workspace files and propose an edit for approval. |

The row above the input shows the model, its speed, the memory in use and the context. Tab or `/model` opens the model picker. Ctrl-S or `/settings` opens session settings. Use `/effort`, `/ram`, `/context` and `/output` for direct access. For example, `/ram 4` assigns a 4 GiB budget to the native runtime and `/context 8192` sets an 8,192-token limit if the model supports it. The operating system's resident memory can differ from the budget. Use `/output 1024` to allow up to 1,024 generated tokens, including reasoning, within the free context. Changes apply between turns and preserve the conversation and draft.

`/experiments` shows features supported by the selected decoder. Use Tab in either sheet to switch between Settings and Experiments. `/qsa on` enables indexed attention on switchable decoders. `/kv kv5` keeps compact KV in RAM, and `/kv disk5` enables paging on compatible decoders. `c2si chat --qsa --kv-spill` requests both at startup. The cache grows within the process budget. [Disk-backed context](../docs/en/runtime/context-and-cache.md#disk-backed-context-with-compact-kv)

The expert borrowing and scheduler experiments use available slot memory and try to overlap reads with computation. PLE read-ahead applies to compatible per-layer embedding tables. Draft decoding can verify up to two proposed tokens using prompt lookup or a locally staged DSpark head. The decoder reports which KV storage supports prompt lookup. DSpark requires KV0 in RAM. Incompatible changes leave the active settings and conversation intact.

Typing `/` opens the filtered command menu. Use ↑/↓ to select, Tab to complete, Enter to run or Esc to close. Ctrl-G or `/help` lists the controls and the project folder. When the model emits reasoning, the Assistant turn shows `Thinking…`. Ctrl-T or `/think` toggles the dimmed reasoning inside the turn. The native performance summary counts newly processed prompt tokens after reuse and generated tokens after the first token. For turns with tool calls, it sums token counts and native execution times across requests. [Terminal chat controls and measurements](../docs/en/interfaces/cli-and-chat.md#terminal-chat)

The plain chat CLI sends model reasoning to terminal stderr. Use `--show-reasoning` to include it on redirected stderr. If generation reaches the token budget or an end token before a visible answer, the client reports the reason on stderr and leaves the conversation at its last completed turn.

Use the [project quick start](../README.md#compile-and-use-a-local-checkpoint) for a runnable example. Inside the
compiler, [src/frontend/](../src/frontend/) is the checkpoint reader that builds the model's internal representation.
