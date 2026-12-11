# Chat TUI design

What the screen looks like and why. The interface keeps its own identity (the gutter that holds a turn together, a
quiet monochrome base) and borrows what works in Claude Code, Codex CLI and OpenCode: tool calls inside the answer,
a status line next to the prompt, slash-command popups. The rules come from Apple's HIG translated to a grid of
cells: one clear hierarchy, every value in one place, color only where it carries meaning.

## Principles

1. **One place per value.** Each fact has a home and is never repeated elsewhere: the model is in the header, the
   activity and speed are on the left of the status line, resources on its right, keys in the footer. Details live
   in one popup (`/status`).
2. **Hierarchy by weight before color.** Normal text for content, bold for who speaks, dim for everything secondary.
   Color adds a second channel, never the only one: everything reads the same with `NO_COLOR`.
3. **One accent.** It marks what is active or actionable: the selected row, the agent label, key names in hints,
   the spinner. Green, yellow and red exist only for states (done, waiting or pressure, failed).
4. **Consistent spacing.** Column 1 is the left margin of every row. Content in the transcript starts at column 3,
   after a gutter at column 1. Popups have a one-cell border and one cell of padding.
5. **Nothing moves on its own.** The layout is computed once per frame from the screen size; a reply never shifts
   the header, the status line or the composer. Narrow screens drop the least important pieces first.
6. **Esc always goes back one step**: selection, then popup, then the running reply.

## Main screen (100 × 30)

```
 C2Si  ~/Projects/demo                                  debug build, no model   ▾ Mock model   ← header
                                                                                                   ← gap
 ╭ You
 │ fix the typo in notes.md
 ╰
 ╭ ● Mock model
 │ Reasoning ▸
 │ I will read the file first.
 │ ✓ read_file   notes.md                                                                  0.2s
 │ ✓ write_file  notes.md                                                                  1.4s
 │ Fixed: "teh" became "the".
 │ 42 tok · 16.0 tok/s                                                                             ← turn footnote
 ╰
                                                                                                   ← transcript ends
 ✓ Ready · 16.0 tok/s                                    RAM 6.2/10G  CPU 4%  GPU 18%  ctx 640/8192 ← status line
 ──────────────────────────────────────────────────────────────────────────────────────────────── ← rule
 › Write a message…                                                                                ← composer
 Enter send  / commands  Ctrl-J newline  F1 help  F3 settings  Ctrl-S select all  Ctrl-O tools      ← footer
```

| Row | Holds | Never holds |
|---|---|---|
| Header | product name, workspace (cut on the left); on the right the session mode from `READY` and the model chip | state, numbers |
| Transcript | turns; tool calls and the speed footnote inside the turn that made them | global state |
| Status line | left: state, spinner, elapsed seconds, tok/s. right: RAM, CPU, GPU, context | keys |
| Rule + composer | the prompt, or the allow/decline question | hints |
| Footer | key hints for what can be done now, keys in the accent | values |

## Status line while a reply runs, and at narrow widths

```
 ⠹ Responding 12s · 15.8 tok/s                           RAM 6.2/10G  CPU 81%  GPU 22%  ctx 1.2k/8.2k
 ⠹ Stopping… 13s                                          RAM 6.2/10G  CPU 9%   ctx 1.2k/8.2k   (70 cols)
 ⠹ 12s · 15.8 tok/s                         RAM 6.2/10G  ctx 15%                               (60 cols)
```

Pieces leave in this order: GPU, CPU, then the context turns into a percentage, then RAM goes; the speed on the
left gives way before the context does. RAM turns yellow under system memory pressure "warn" and red at "critical"; context turns yellow past 80%. A value that is not
known shows nothing in the line and "n/d" in `/status`.

## Status popup (`/status`, F4)

```
 ╭─ Status ────────────────────────────────────────────╮
 │ Model        Mock model · debug build, no model     │
 │ RAM budget   10 GiB                                 │
 │ Backend RAM  6.2 GiB  (footprint, all processes)    │
 │ System RAM   12.8 / 16 GiB · pressure normal        │
 │ Swap         1.1 GiB                                │
 │ CPU          backend 81% · system 34%               │
 │ GPU          22% (whole device)                     │
 │ SME          hardware yes · in use n/d ¹            │
 │ Speed        decode 15.8 tok/s · prefill 128 tok/s  │
 │ SSD wait     n/d ¹                                  │
 │ Expert cache n/d ¹                                  │
 │ Context      1,204 / 8,192 tokens (15%)             │
 │                                                     │
 │ ¹ the runtime does not report it yet                │
 ╰──────────────────────────────────────── Esc close ──╯
```

Sources: model, budget and context come from the backend frames that exist (`READY`, `SETTINGS`, `CONTEXT`); speed
from `STATS` after each reply, or live from the optional `STATUS` frame; RAM, CPU and GPU are read by the interface
from macOS for the backend process and its children (no privileges needed); SME hardware from `sysctl`.

## Command suggestions popup

```
 ╭─ Commands ──────────────────────────────────────────────╮
 │ › /models        Choose a model                 session │
 │   /reset         Start a new conversation               │
 │   /copy          Copy the last answer                   │
 │   /settings      Local model settings             model │
 │   /effort        Change reasoning effort                │
 ╰───────── ↑↓ choose  Tab complete  Enter run  Esc close ─╯
 ⠹ Responding 12s                                         RAM 6.2/10G  ctx 15%
 ────────────────────────────────────────────────────────────────────────────
 › /
```

The popup sits on the transcript, its bottom edge on the status line, left-aligned with the prompt. The group name
is written on the first row of each group. The model picker uses the same frame.

## Settings popup

```
            ╭─ Local model settings ─────────────────────────────╮
            │                                                    │
            │ › Reasoning effort                           low   │
            │   RAM budget                                10 GiB │
            │   Context window                     8192 tokens   │
            │   Output limit                       4096 tokens   │
            │                                                    │
            │ Reasoning level used for the next reply.           │
            ╰ Tab experiments  ↑↓ choose  Enter edit  Esc close ─╯
```

Settings and `/` commands keep working while a reply runs: interface settings apply at once, model settings are
marked "queued" and sent when the reply ends.

## A reply with tool calls

```
 ╭ ● Mock model
 │ I will look at the project first.
 │ ✓ list_files  .                                                                  0.1s
 │ ▾ ✓ read_file  src/main.c                                                        0.3s
 │   │ int main(void)
 │   │ {
 │   │ … 18 more lines
 │ ? write_file  notes.md                                               waiting for you
 │   │ --- a/notes.md
 │   │ +++ b/notes.md
 │   │ +hello
 ╰
 ? Waiting for you                                    RAM 6.2/10G  CPU 3%  ctx 1.2k/8.2k
 ──────────────────────────────────────────────────────────────────────────────────────
 ? Allow write_file?
 y allow  n decline  Esc stop  Ctrl-O tools
```

One line per call: fold marker (when there is output), state glyph, name, short arguments (dim, cut with an ellipsis), duration on the right. Output is
folded; Ctrl-O shows or hides it for every call (`▾` marks an open one), and a finished call shows 12 rows at most,
then "… n more lines". A call waiting for approval always shows
its preview. States: `⠹` running (accent), `✓` done (green), `✗` failed (red), `–` declined (dim), `?` waiting
(yellow). Text the model writes after the calls continues in the same turn, under the same gutter.

## Theme

`views/shared/theme.c` is the only file with colors and glyphs: a table of roles (text, muted, accent, selected,
success, warning, danger, border, thought) with a hex color for dark and for light backgrounds, an 8-color fallback
and the attributes used without color, and a table of glyphs. Colors are written as hex and mapped to the nearest of
the 256 xterm colors at start, because the system ncurses (6.0) cannot address 24-bit color. 16- and 8-color
terminals get the fallback, and `NO_COLOR` (or a terminal without color) gets attributes only: bold, dim, reverse.

## Sizes

- 60 columns: header cuts the workspace on the left, the status line drops GPU and CPU, the footer drops hints from
  the right, popups use the full width minus the margins.
- Fewer than 16 rows: the gap under the header goes. Fewer than 12: the footer goes. Fewer than 8 rows or 12
  columns: only "Resize terminal".
- Every frame is drawn into curses' buffer and sent as a diff, so a resize or a spinner tick does not flicker.
