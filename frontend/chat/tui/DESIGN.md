# Chat TUI design

What the screen looks like and why. The interface keeps its own identity (the gutter that holds a turn together, a
quiet monochrome base) and borrows what works in Claude Code, Codex CLI, OpenCode and pi: tool calls inside the
answer, a status line next to the prompt, slash commands and a command palette. The rules come from Apple's HIG
translated to a grid of cells: one clear hierarchy, every value in one place, color only where it carries meaning.

## Principles

1. **One place per value.** Each fact has a home and is never repeated: the workspace is in the header, the model,
   activity and speed on the left of the status line, resources on its right. Details live in one popup (`/status`).
2. **Hierarchy by weight before color.** Normal text for content, bold for who speaks, dim for everything secondary.
   Color adds a second channel, never the only one: everything reads the same with `NO_COLOR`.
3. **One accent**, cyan in the terminal theme and violet in the fixed ones. It marks what is active or actionable: the
   selected row, the agent label, key names in hints, the spinner. Green, yellow and red mean states (done, waiting or
   pressure, failed) and blue is left out, so the accent never means a state. It is a theme token like every other color.
4. **Consistent spacing.** Column 1 is the left margin of every row. Content in the transcript starts at column 3,
   after a gutter at column 1. Popups have a one-cell border and two cells of padding.
5. **Nothing moves on its own.** The layout is computed once per frame from the screen size; a reply never shifts
   the header, the status line or the composer, and never pulls the view down while you read above.
6. **Esc always goes back one step**: selection, then popup, then the running reply.
7. **Hints only when they help.** There is no key footer. The composer's border shows keys only in states where
   they are not obvious: answering a tool question, a selection, a running reply.

## Main screen (100 × 30)

```
 C2Si  ~/Projects/demo · file tools                                                                ← header
                                                                                                   ← gap
 ╭ You
 │ fix the typo in notes.md
 ╰
 ╭ ● Mock model
 │ Reasoning ▸
 │ I will read the file first.
 │ ✓ read  notes.md                                                                         0.2s
 │ ✓ edit  notes.md                                                                         1.4s
 │ Fixed: "teh" became "the".
 │ Prefill 120 tok · 98.0 tok/s   Decode 42 tok · 16.0 tok/s   Reused 640 tok   First token 1.2 s   ← turn footnote
 ╰
                                                                                                   ← transcript ends
 Mock model  ✓ Ready · 16.0 tok/s                       RAM 6.2/10G  CPU 4%  GPU 18%  ctx 640/8192 ← status line
 ╭────────────────────────────────────────────────────────────────────────────────────────────────╮
 │ › Write a message…   / commands · Ctrl-P palette                                               │ ← composer
 ╰────────────────────────────────────────────────────────────────────────────────────────────────╯
```

| Row | Holds | Never holds |
|---|---|---|
| Header | product name, workspace (cut on the left), the session mode from `READY` in dim where it fits beside the whole path | state, numbers |
| Transcript | turns; tool calls and the speed footnote inside the turn that made them | global state |
| Status line | left: model, state, spinner, elapsed seconds, tok/s. right: RAM, CPU, GPU, KV on the SSD, context | keys |
| Composer box | the prompt, or the allow/decline question; contextual keys in its bottom border | values |

The model is text in the status line, not a button: Tab, `/model` or the palette open the Models card.

## Status line while a reply runs, and at narrow widths

```
 Mock model  ⠹ Responding 12s · 15.8 tok/s               RAM 6.2/10G  CPU 81%  GPU 22%  ctx 1.2k/8.2k
 Mock model  ⠹ Stopping… 13s                              RAM 6.2/10G  CPU 9%   ctx 1.2k/8.2k   (70 cols)
 Mock model  ⠹ 12s · 15.8 tok/s             RAM 6.2/10G  ctx 15%                               (60 cols)
```

The model takes at most a third of the width. Pieces leave in this order: GPU, CPU, KV, then the context turns into a
percentage, then RAM goes; the speed on the left gives way before the context does. RAM turns yellow under system
memory pressure "warn" and red at "critical"; context turns yellow past 80%. `KV 70% on SSD` appears once disk5 has
moved a part of the KV cache out of RAM, where every token reads it back. A value that is not known shows nothing in
the line and has no row in `/status`. The seconds count from the request that runs, a setting included.

## Composer

A box with rounded corners, apart from the transcript. It grows with the text up to half the screen, then scrolls
(arrows at the right edge). Its bottom border carries the keys of the moment:

```
 ╭──────────────────────────────────────────────────────────────────────────────────────────────╮
 │ ? Allow edit?                                                                                │
 ╰──────────────────────────────────────────────── y allow  n decline  Esc stop  Ctrl-O output ─╯
```

At rest the border is empty and the placeholder says where commands are. During a reply it shows `Esc stop  Ctrl-T
reasoning`, with a selection `type replaces  Esc cancel`.

## Popups

Every popup uses one frame (`views/shared/popup.c`): title in the top border, keys in the bottom border, two cells of
padding. Width follows the content between 32 and 84 columns; height follows the content up to a maximum, then the
list scrolls and a `┃` thumb on the right border shows where you are. Cards are centered on the screen.
Explanations are never mixed with choices: they sit at the bottom, under a rule, in dim italic.

### Command palette (Ctrl-P)

```
                  ╭─ Commands and keys ──────────────────────────────────────────╮
                  │ › thm                                                        │
                  │ ──────────────────────────────────────────────────────────── │
                  │ › Theme: terminal, dark, light  /theme                       │
                  │   Show or hide reasoning        /think                Ctrl-T │
                  ╰──────────────────────────── ↑↓ choose  Enter run  Esc close ─╯
```

Every `/` command and every action that is only a key (stop, select the prompt, new line, jump to the latest
message), each with its shortcut. Typing filters by fuzzy match: the letters in order, a bonus at the start of a word
and for letters next to each other. Enter runs, Esc or Ctrl-P closes. The prompt is left as it was.

### Command suggestions (`/`)

```
 ╭─ Commands ──────────────────────────────────────╮
 │ › /new          New conversation        session ┃
 │   /model        Switch model                    ┃
 │   /compact      Summarize to free context       │
 │   /copy         Copy the last answer            │
 ╰─ ↑↓ choose  Tab complete  Enter run  Esc close ─╯

 Mock model  ⠹ Responding 12s                                  RAM 6.2/10G  ctx 15%
```

Above the composer, left-aligned with it, one free row above the status line, at most 8 rows. The group name is on
the first row of each group.

| Command | Does | Key |
|---|---|---|
| `/new` (`/clear`, `/reset`) | New conversation; an idle backend keeps the model loaded and the settings | |
| `/model` | Switch model | Tab |
| `/compact [what to keep]` | Summarize the history to free context | |
| `/copy` | Copy the last answer | |
| `/exit` (`/quit`) | Quit | Ctrl-D |
| `/help` | Keys and commands | Ctrl-G |
| `/status` | Memory, speed, context | |
| `/think` | Show or hide reasoning | Ctrl-T |
| `/tools` | Show or hide tool output | Ctrl-O |
| `/theme` | Theme: terminal, dark, light | |
| `/settings` | Model settings | Ctrl-S |
| `/experiments` | Decoder experiments | |

Each setting also has a hidden direct command (`/effort low`, `/ram 8`, `/context 8192`, `/kv disk5`…), typed in full.

### Models card

```
                               ╭─ Models ───────────────────────────╮
                               │ › Mock model ●                     │
                               │   Other model                      │
                               ╰─ ↑↓ choose  Enter open  Esc close ─╯
```

The model in use is dim with a green `●`; no word is needed.

### Settings

```
                      ╭─ Local model settings ───────────────────────────────╮
                      │                                                      │
                      │ › Reasoning effort       low                         │
                      │   RAM budget             4 GiB                       │
                      │   Context window         8192 tokens                 │
                      │   Tokens per generation  4096 tokens                 │
                      │                                                      │
                      │ ──────────────────────────────────────────────────── │
                      │ Reasoning level used for the next reply.             │
                      ╰── Tab experiments  ↑↓ choose  Enter edit  Esc close ─╯
```

Settings and `/` commands keep working while a reply runs: interface settings apply at once, model settings are
marked "queued" and sent when the reply ends.

### Status (`/status`)

```
 ╭─ Status ─────────────────────────────────────────────────────────────╮
 │ Model         Mock model · file tools                                │
 │ Context       1204 / 8192 tokens (14.7%)                             │
 │ Speed         decode 16.0 tok/s · prefill 128.0 tok/s                │
 │ First token   after 1.2 s · 702 of 811 prompt tokens reused          │
 │ KV cache      1.0 GiB in RAM · 2.3 GiB on the SSD                    │
 │ Expert cache  87% of expert reads from memory                        │
 │ SSD wait      420 ms in the last reply                               │
 │ RAM budget    9.0 GiB                                                │
 │ …                                                                    │
 │ Tools         ls, read, edit, write in the folder · edits ask first  │
 ╰────────────────────────────────────────────────────────── Esc close ─╯
```

What explains the speed comes first, the machine after it. A value nobody has reported has no row: a model without
experts has no expert cache, and nothing is measured before the first reply.

Sources: model, budget and context come from `READY`, `SETTINGS` and `CONTEXT`; speed, reuse, first token, caches and
SSD wait from the `STATUS` frame, live or after each reply; RAM, CPU and GPU are read by the interface from macOS for
the backend process and its children (no privileges needed); SME hardware from `sysctl`.

## A reply with tool calls

```
 ╭ ● Mock model
 │ I will look at the project first.
 │ ✓ ls  .                                                                          0.1s
 │ ▾ ✓ read  src/main.c                                                             0.3s
 │   │ int main(void)
 │   │ {
 │   │ … 18 more lines
 │ ✗ edit  src/main.c                                                               0.7s
 │ ? write  notes.md                                                    waiting for you
 │   │ --- a/notes.md
 │   │ +++ b/notes.md
 │   │ +hello
 ╰
```

One line per call: fold marker (when there is output), state glyph, name, short arguments (dim, cut with an
ellipsis), duration on the right. Output is folded; Ctrl-O shows or hides it for every call (`▾` marks an open one),
and a finished call shows 12 rows at most, then "… n more lines". A call waiting for approval always shows its
preview. States: `⠹` running (accent), `✓` done (green), `✗` failed (red), `–` declined (dim), `?` waiting (yellow).

"Project tools" used to name this in the header without saying what it was. The tools are file tools: the header
says "file tools" (or "chat only" for a model without them) and `/status` lists them.

## Scrolling

The transcript is a viewport over the conversation. Each message caches its height for the current width and show
flags (`layout_key`, a hash of what changes the wrap), so a frame adds the cached heights, skips the messages above
the view and wraps only the ones on screen; with thousands of lines a key costs the same as with ten. PgUp / PgDn
move a page, the wheel three lines, Home / End (on an empty prompt) go to the top and to the latest message. The
view follows new text only when it is already at the bottom; otherwise a ` ↓ Latest  End ` pill sits at the bottom
right of the transcript.

## Markdown and colors in answers

Answers are drawn from a small Markdown subset with curses attributes, never by passing escape sequences through:

| Markdown | Drawn as |
|---|---|
| `#`…`######` headings | bold, the first level underlined |
| `**bold**`, `*italic*`, `_italic_` | bold, italic (where the terminal has it) |
| `` `code` `` | the `code` color |
| ```` ```lang ```` fenced block | the language in dim italic, then the lines indented 2 in the `code` color, cut at the edge, no syntax colors |
| `-`, `*`, `+` and `1.` lists | `•` and numbers, nested by indent up to 16 columns |
| `> quote` | a `▏` bar on every row, in the reasoning color |
| `[label](url)` | the label underlined in the accent, the URL dim after it |
| `| a | b |` tables | columns with `│` and a `┼` rule, up to 8 columns; text again when too wide |
| `---` | a rule |

Colors for agents: `{name}text{/}` colors a phrase on one line. name is a color of the terminal's palette (`black`,
`red`, `green`, `yellow`, `blue`, `magenta`, `cyan`, `white`, `gray`), so an agent writes the color it means and
the terminal's own theme decides the shade, or a theme role: `accent`, `success`, `warning`, `danger`, `muted`,
`strong`, `code`. An unknown name, or a span left open at the end of the line, is
shown as typed. `\` escapes the next character.

Safety: text from the model can never reach the terminal as a control sequence. Every character goes through
`wide_append_utf8`, which turns C0 and C1 controls, DEL, invalid UTF-8 and non-printable characters (bidi overrides
included) into `�` and tabs into a space, before any parsing. Colors come only from the theme table through
`{name}`; the model cannot write a color number, an SGR sequence, a hyperlink or a title.

## Keys

Every action has a Ctrl key that every terminal sends, and, where the terminal reports it, the Cmd key a Mac user
reaches for first:

| Key | Action | Why this key |
|---|---|---|
| Cmd-P, Ctrl-P | palette | Cmd-P as in editors; Ctrl-P as in OpenCode. History moved to Up/Down on the first/last row of the prompt only. |
| Ctrl-G | help | free in readline-style editors; nano uses it for help |
| Ctrl-S | settings | free once `raw()` disables flow control |
| Cmd-A, Ctrl-A Ctrl-A | select the whole prompt | Ctrl-A alone stays "start of line", as in every shell; a second Ctrl-A at the start selects all. Alt-A also works with Option as Meta. Ctrl-Y brings back text a selection replaced. |
| Ctrl-T / Ctrl-O | reasoning / tool output | as in pi |
| Tab | models | the composer has no completion outside `/` |
| Esc | back one step | |
| Ctrl-C | stop the reply; at rest clear the draft, then quit | a shell clears the line too; Ctrl-Y brings the draft back |

### Cmd through the kitty keyboard protocol

A terminal sends a program only what fits in a byte stream, and the legacy encoding has no bit for Cmd. The kitty
keyboard protocol (https://sw.kovidgoyal.net/kitty/keyboard-protocol/) adds one: with it on, keys arrive as
`CSI code ; modifiers u`, where modifiers is 1 + shift 1, alt 2, ctrl 4, super 8. On a Mac, super is Cmd. So Cmd-P
is `CSI 112;9u` and Cmd-A `CSI 97;9u`.

- **Asking.** Before curses starts, `terminal_query_keyboard()` writes `CSI ? u` (the protocol's query) followed by
  `CSI c` (primary device attributes, which every terminal answers), with the tty in raw mode, and reads for up to
  300 ms until the attributes reply arrives. A `CSI ? flags u` before it means the terminal speaks the protocol. A
  terminal that does not, answers only `CSI c`, so the wait ends at once; one that answers nothing costs 300 ms.
- **On and off.** After the alternate screen is entered, `CSI > 1 u` pushes flag 1 ("disambiguate escape codes"),
  the smallest step: Esc, Ctrl and Alt letters and modified keys arrive as `CSI u`, while plain text, Enter, Tab,
  Backspace and arrows keep their legacy bytes. `CSI < u` pops it before the screen is left, at a normal exit, an
  error exit, and from a handler for SIGSEGV, SIGBUS, SIGABRT, SIGFPE and SIGILL that writes the pop and re-raises.
  Each screen keeps its own stack, so even a killed process (SIGKILL) leaves the shell's screen untouched.
- **Reading.** `read_key` collects `ESC [` parameters and a final byte, and `terminal_csi_key` turns them into the keys the rest
  of the interface already knows: Ctrl-letter into the control byte, Alt into `KEY_META`, Shift-Enter and Ctrl-Enter
  into a new line, Shift-Tab into `KEY_BTAB`, Esc (`CSI 27u`) into 27 at once with no 25 ms wait, Cmd into
  `KEY_SUPER | key`. Keypad and private-use keys the interface does not use are dropped, never typed.
- **Hints.** The placeholder, the palette and the help say "Cmd-P" and "Cmd-A" only when the protocol is on in this
  run, and "Ctrl-P", "Ctrl-A Ctrl-A" otherwise. What cannot be detected is whether the terminal keeps a Cmd key for
  itself before the protocol sees it: Rex binds `cmd+a` by default, kitty and Ghostty bind `cmd+a`/`cmd+p` in some
  configurations. The help therefore always lists the Ctrl key next to the Cmd key.
- **Cmd-C, Cmd-V, Cmd-Z.** Left to the terminal. Copy and paste of the screen are the terminal's job (the prompt has
  no clipboard of its own beyond Ctrl-Y), and there is no undo yet; binding them would only break the terminal's
  own copy and paste. What the terminal pastes arrives between two marks (bracketed paste) and is taken as text.
- `C2SI_KITTY_KEYS=0` skips the query: no protocol, Ctrl hints, as before.

Which terminals: kitty, Ghostty, WezTerm (with `enable_kitty_keyboard = true`), foot, Alacritty and iTerm2 (with
"Report keys using CSI u" in the profile) speak the protocol; Rex is built on libghostty, whose key encoder has the
kitty flags. Terminal.app does not. None of them was tried for real: the parser is tested on a pseudo-terminal with
the sequences these terminals are documented to send.

## What came from pi

pi (`badlogic/pi-mono`, the coding agent) was read for its tools, context files, system prompt, compaction and
commands. Adopted, adapted to our wire protocol and the 8K context of a local model:

- **Tools named like pi's:** `ls`, `read(path, offset, limit)` with pi's "[Showing lines A-B of N. Use offset=K to
  continue.]", `edit(path, oldText, newText)` with an exact, unique match and pi's errors (not found, N
  occurrences, empty, unchanged), `write(path, content)`.
- **Context files:** `AGENTS.md` (or `CLAUDE.md`) from the workspace and every folder above it, outermost first, in
  `<project_instructions path=…>` blocks under "Project-specific instructions and guidelines:", after a short
  system prompt that lists the tools and ends with the project folder. 4 KB at most, and no more bytes than half the
  window's tokens; nearest files kept first.
- **Compaction:** `/compact [what to keep]` asks the model for a summary with pi's sections (Goal, Constraints &
  Preferences, Progress, Key Decisions, Next Steps, Critical Context), tool results cut to 2000 characters, and
  replaces the history with it when it is the shorter of the two. The transcript on screen stays.
- **Commands and keys:** `/new`, `/model`, `/compact`, `/copy`, `/settings`, Ctrl-T reasoning, Ctrl-O tools.

Left out, and why:

- **`bash`.** A local model running shell commands needs a sandbox and an approval flow for commands; file edits
  already ask first. Not before a sandbox exists.
- **Several edits in one `edit` call.** The Qwen4 tool frame carries only strings and integers, so `edits[]` would
  need a JSON parameter; one edit per call keeps it to strings.
- **`write` creating parent folders.** Our writes walk the path with `O_NOFOLLOW` and refuse what they cannot check;
  creating folders is a separate decision.
- **Output limits of 2000 lines / 50 KB.** Ours stay at 200 lines and 16 KB, which fits an 8K window, and at two bytes
  for each token that is free in a smaller one.
- **Automatic compaction** when the context fills, **`/resume`**, **sessions as trees**, **`/export`** and
  **model cycling with Ctrl-P**: they need saved sessions or runtime work (see IDEAS.md).

## Theme

`views/shared/theme.c` is the only file with colors and glyphs: a table of named themes, each a list of roles
(text, muted, strong, accent, selected, success, warning, danger, border, thought, code) with a color, an 8-color
fallback and the attributes used without color, and a table of glyphs.

- **`terminal`, the default,** uses the terminal's own palette by index: the 16 ANSI colors and the default
  foreground and background. Whatever theme the terminal has (gruvbox, Solarized, a light one) is the chat's
  theme, with no colors of ours to clash with it. Accent and selection are cyan (gruvbox's aqua), success green,
  warning yellow, danger red, code magenta; muted text, borders and reasoning are bright black (gray); text and
  strong text are the default foreground. Blue is not used.
  8-color terminals lose bright black: muted text falls back to the default color with dim.
- **`dark` and `light`** are fixed colors, written as hex and mapped to the nearest of the 256 xterm colors at start
  (the system ncurses 6.0 cannot address 24-bit color), for terminals whose palette does not suit.
- `/theme name`, the palette and the settings switch at once. Adding a theme is one entry in `themes[]` and its
  name in `model/settings.c`.
- `NO_COLOR`, or a terminal without color, gets attributes only: bold, dim, reverse.

Reading the real palette with OSC 4/10/11 (`ESC ] 11 ; ? BEL` returns the background as `rgb:RRRR/GGGG/BBBB`) was
weighed and left out: the indices already draw in the terminal's colors, so the replies would only help to pick
`dark` or `light` automatically, at the cost of another query with a timeout. It is in IDEAS.md.

## Plugins: what pi has, and a plan for ours

pi extends itself with five kinds of resources (https://github.com/badlogic/pi-mono, `packages/coding-agent/docs`):

| pi resource | What it is | Cost to read here |
|---|---|---|
| Skills | a folder with `SKILL.md`: frontmatter `name` (lowercase, digits, hyphens, ≤ 64) and `description` (≤ 1024), then instructions; pi lists name, description and path in the system prompt and the model reads the file when a task matches; `/skill:name args` loads it by hand | cheap: Markdown, **built** |
| Prompt templates | a `.md` file whose name is the command: `review.md` is `/review`; frontmatter `description`, `argument-hint`; `$1`, `$@`, `$ARGUMENTS`, `${1:-default}`, `${@:N}`, `${@:N:L}` | cheap: Markdown, **built** |
| Themes | JSON with ~50 color tokens; values are hex, OKLCH, a 256-color index or "" for the default | medium: a JSON reader and a mapping from pi's tokens to our 11 roles |
| Extensions | TypeScript modules loaded with jiti in Node ≥ 22: register tools, commands, shortcuts, event hooks, providers and UI widgets | high: needs Node, and pi's API in process |
| Packages | an npm or git package bundling the four above, with a `"pi"` key in `package.json` | follows from the others |

**Built now: skills and prompt templates.** `session.py` reads them at start from the places pi reads, in pi's
order, the first of a name winning: `.pi/skills` and `.agents/skills` in the workspace and every folder above it up
to the repository root, then `~/.pi/agent/skills` and `~/.agents/skills`; `.pi/prompts` in the workspace, then
`~/.pi/agent/prompts`. It sends them to the interface as one `COMMANDS` frame (`name<TAB>description` lines), and
they join the `/` menu (groups "prompt" and "skill") and the palette. Typing one sends the line as typed; the backend
expands it: a template with its arguments filled in, a skill as `<skill name=… location=…>` with its instructions
(cut at 12,000 characters, or 1.5 for each token of a smaller window) followed by the arguments. Safe by
construction: only Markdown is read, at most 64 KB a file and 256 skills a folder, nothing runs, a template named like
an interface command is skipped, and the text reaches the model only when the user types the command, as if they had
pasted it.

Left out on purpose: pi's automatic skill list in the system prompt. 59 skills on this Mac would cost about 2,500
tokens of an 8,192-token window in every turn, and the model's `read` tool cannot open files outside the workspace,
so it could not load a skill it picked. A short list of project skills only (`.agents/skills` in the workspace) is
the next step, once measured on the real model.

**Extensions.** Running pi's own TypeScript extensions needs Node 22 and pi's runtime API in process: a heavy
dependency for a C interface and a Python backend, so not planned. Two lighter ways, in order:

1. **Tools as executables (in the backend).** A folder `.c2si/tools/name` with a small manifest (`name`,
   `description`, parameters as strings) and an executable that reads the arguments as JSON on stdin and writes the
   result on stdout. The backend offers it to the model like `read` and asks for confirmation before each run, as
   for `edit`. Language-free, isolated in its own process, no ABI.
2. **C plugins (in the interface)**, only if a view really needs native code: a `.dylib` with one exported
   function, `const struct c2si_plugin *c2si_plugin(int abi)`, returning a version and a table:

   ```c
   struct c2si_plugin {
       int abi;                                   // C2SI_PLUGIN_ABI, refused if different
       const char *name;
       size_t command_count;
       const struct { const wchar_t *name, *description; void (*run)(void *host, const wchar_t *argument); } *commands;
       void (*draw_panel)(void *host, int top, int left, int rows, int columns);  // optional view, NULL if none
   };
   ```

   The host passes an opaque handle with a few calls (`notice`, `send_prompt`, `theme_attr`). Loaded with `dlopen`
   from `~/.config/c2si/plugins` only, never from a project folder, since a `.dylib` runs with the interface's
   rights.

Order: skills and templates (done) → a measured project-skill list in the system prompt → tools as executables →
pi themes (JSON → roles) → C plugins if a real case appears.

## Sizes

- 60 columns: the header cuts the workspace on the left, the status line drops GPU and CPU, popups use the full
  width minus the margins, the composer's placeholder shortens.
- Fewer than 16 rows: the gap under the header goes. Popups keep one free row above and below and scroll.
  Fewer than 8 rows or 12 columns: only "Resize terminal".
- Every frame is drawn into curses' buffer and sent as a diff, so a resize or a spinner tick does not flicker.
