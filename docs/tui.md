# Terminal chat (TUI) reference

[Back to README](../README.md) · [Detailed guide](en/interfaces/cli-and-chat.md#terminal-chat) · [Compiler CLI reference](spec.md)

## Quick start

```sh
./install.sh
c2si chat --model /path/to/Qwen4-Mixed-16G --save   # once
c2si                                                # in any project folder
```

If C2Si reports a permissions problem, run `chmod +x model` inside the model folder. If it reports quarantine, use `xattr -d com.apple.quarantine model` there **only after verifying the source**. Then retry the command.

With no explicit paths, `c2si` searches the checkout's `data/builds/` and `build/` plus saved paths. If it finds nothing in an interactive terminal, drag the folder or its `model` file into the prompt, or paste its path and press Return. C2Si remembers it in `~/.config/c2si/config.json` by default. Leave the prompt empty to quit.

For a library of compiled models, list its contents without loading weights, then save the directory and open chat.

```sh
c2si chat --models-dir /path/to/models --list
c2si chat --models-dir /path/to/models --save
```

The row above the prompt shows the model, speed, memory and context use. After a reply, check the prefill and decode rates or open `/status` for details. Qwen4 and Inkling can list and read workspace files. Review each proposed diff before pressing **y** to allow the write or **n** to decline.

## Chat options

Run `c2si chat` with any compatible combination of these options. Explicit model paths replace the default search for that run.

| Option | Effect |
|---|---|
| `--model PATH` | Open a compiled model folder or its executable. |
| `--models-dir DIR` | Search a trusted directory recursively. Repeat for multiple directories. |
| `--save` | Remember the supplied `--model` and/or `--models-dir` paths. |
| `--list` | Print discovered model names and executable paths, then exit without prompting. |
| `--workspace DIR` | Use an existing directory for file tools. Defaults to the current directory. |
| `--effort LEVEL` | Request a model-supported level from `none`, `off`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`. |
| `--qsa` | Enable approximate sparse attention on a compatible decoder. |
| `--kv-spill [DIR]` | Use compact KV with a temporary disk cache in an existing directory or the system temp directory. |
| `--no-kv-spill` | Keep KV in RAM. Mutually exclusive with `--kv-spill`. |
| `-h`, `--help` | Show the chat options and exit. |

## Runtime defaults

- **RAM.** Chat sizes the budget from host memory, model weights and memory already in use. For Qwen4 on a 16 GiB Mac, that typically means 9 GiB, or 8 GiB under load. Resident memory can differ from this budget.
- **KV cache and drafting.** Compatible decoders can spill older KV groups to disk (`disk5`) when the context would exceed RAM. With embedded DFlash2 and compatible `disk5` replay, chat enables `/draft dflash2` by default for up to seven adaptive proposals. Use `/draft off` to disable drafting.
- **Attention.** QSA starts off on Qwen4 for full causal attention. Use `/qsa on` for approximate sparse attention on long prompts. See the [chat guide](en/interfaces/cli-and-chat.md#terminal-chat) for overrides and context management.

## Slash commands

Type `/` to filter suggestions. The menu can also include prompts and skills provided by the backend. Type aliases and individual settings in full if they don't appear. For settings, omit the bracketed value to see the available choices. Changes to model settings take effect between turns. Interface changes apply immediately.

| Command | Action |
|---|---|
| `/model`, `/models` | Open the picker. Switching models starts a new session. |
| `/new`, `/clear`, `/reset` | Start a conversation on the loaded model and keep its settings. |
| `/compact [instructions]` | Ask for a summary and continue from it if shorter. |
| `/copy` | Copy the last assistant answer to the clipboard. |
| `/status`, `/help` | Inspect runtime metrics or show shortcuts and the project path. |
| `/settings`, `/experiments`, `/interface` | Open model settings, decoder experiments or interface preferences. |
| `/effort [level]` | Set reasoning effort, for example `/effort low`. |
| `/ram [GiB]` | Set the runtime memory budget, for example `/ram 8`. |
| `/context [tokens]` | Limit prompt and reply together, up to the decoder's maximum. |
| `/output [tokens]` | Set tokens per generation, including reasoning. Long replies can continue automatically. |
| `/kv [format]` | Choose an available RAM format (`kv0` through `kv5`) or compact disk spill (`disk5`). |
| `/qsa [mode]` | Turn sparse attention `on` or `off` where adjustable. |
| `/draft [mode]` | Choose among the offered modes (`default`, `off`, `lookup2`, `dflash2`, `dspark2`). Turn off PLE read-ahead before selecting DFlash2. |
| `/borrow [mode]`, `/scheduler [mode]`, `/ple [mode]` | Turn expert borrowing, early expert reads or embedding read-ahead `on` or `off` where supported. |
| `/think`, `/reasoning [mode]` | Toggle reasoning visibility or explicitly `show` or `hide` it. |
| `/tools` | Toggle tool output in the transcript. |
| `/theme [name]`, `/mouse [mode]` | Choose `terminal`, `dark` or `light`. Set mouse handling `on` for scrolling and menu clicks or `off` for terminal text selection. |
| `/exit`, `/quit` | Quit chat. |

## Keyboard shortcuts

| Keys | Action |
|---|---|
| Enter | Send the prompt or choose a menu item. |
| Ctrl-J, Alt-Enter or `\` then Enter | Insert a line break. |
| ↑ / ↓ | Move through a prompt or menu. At the first or last prompt row, browse history. Moving past the newest entry restores the draft. |
| Tab | Toggle the model picker, complete a slash suggestion or cycle settings pages when browsing settings. |
| Ctrl-P | Toggle the command palette. Type to filter and use Ctrl-U or Ctrl-W to clear the search. |
| Ctrl-G / Ctrl-S | Open or close help / settings. |
| Ctrl-T / Ctrl-O | Toggle reasoning / tool output, including during generation. |
| Esc | Cancel a selection, step back or dismiss a menu. In chat, stop the reply and keep the text already printed. |
| Ctrl-C | Stop a reply. Press again while stopping to start a new session without the displayed history. When idle, cut the draft or quit if empty. |
| Ctrl-Y | Restore the last cut, including a draft cleared with Ctrl-C. |
| Ctrl-D | Quit on an empty prompt. Otherwise delete forward. |
| PgUp / PgDn · mouse wheel | Scroll the transcript or help. With an empty prompt, Home / End jump to the first / latest message. |
| y / n | Approve or decline the displayed file change. |
| ← / → or Ctrl-B / Ctrl-F | Move one character. Backspace or Ctrl-H deletes backward. Delete removes the next character. |
| Ctrl-A / Ctrl-E or Home / End | Move to the start / end of a line. Ctrl-A at line start or Alt-A selects the whole prompt. |
| Alt-B / Alt-F | Move one word left / right. Alt or Ctrl with ← / → also works. |
| Ctrl-U / Ctrl-K | Cut to the start / end of a line. Ctrl-U also clears a numeric setting. |
| Ctrl-W or Alt-Backspace · Alt-D | Cut the previous or next word, respectively. |
| Ctrl-L | Redraw the screen. |

When the terminal forwards these keys, Cmd-P opens the palette, Cmd-A selects the prompt, Cmd-← / Cmd-→ move to line boundaries, Cmd-Backspace cuts to line start, and Shift-Enter or Ctrl-Enter inserts a line break.
