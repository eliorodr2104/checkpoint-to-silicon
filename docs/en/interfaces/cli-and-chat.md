# Compiler CLI and chat

**English** · [Italiano](../../it/interfaces/cli-and-chat.md) · [Español VE](../../es-VE/interfaces/cli-and-chat.md)

`build/c2si` consumes checkpoints and produces executables. The compiled executable consumes token IDs. The Python chat client translates text to and from that token interface. [Compiler CLI](../../../src/main.c) · [Native entry point](../../../runtime/native.c) · [Chat client](../../../frontend/chat/run.py)

## Terminal chat

With the existing chat Python environment active, run `make install-cli` once from the C2Si checkout. This builds the ncurses interface and installs the `c2si` command in `~/.local/bin`. From any project directory, run

```sh
c2si
```

The chat opens with the first discovered model. You write in the box at the bottom, which grows with the text. The row above it shows the model, what it is doing, its speed, the memory in use and the context. `/status` explains each number and adds the time to the first token, the prompt tokens reused, the expert cache and the KV cache. Open the model picker with Tab or `/model`. Use ↑/↓ to select and Enter to open. Changing models starts a new session.

Open Settings with Ctrl-S or `/settings`. Use `/effort`, `/ram`, `/context` or `/output` to reach a setting directly. For example, `/ram 4` sets a 4 GiB runtime memory budget and `/context 8192` requests an 8,192-token context limit. The limit can go up to the native model maximum. The operating system's resident memory can differ from the runtime budget. Settings apply between turns in the current session and preserve the conversation and any draft. The context limit covers prompt and reply. If the conversation already fills the requested window, the chat tells you and keeps the current limit.

The RAM budget starts at half of the Mac's memory, and at no less than the weights plus 1 GiB. A model with a `.experts` file gets more, since each expert that stays in RAM is one less to read from the SSD for every token: all but 7 GiB of the memory, up to what all its experts take. When more than 6 GiB are in use as the chat starts, it leaves those and 1 GiB more, because the runtime has to give experts up under memory pressure. For Qwen4 that is 9 GiB on a 16 GiB Mac, or 8 GiB when more than 6 are in use, 17 GiB on 24 GiB and 19 GiB on 32 GiB. A `MODEL_MEMORY` or `QWEN_MEMORY` in the shell wins, and `/ram` changes it in the session.

Open `/experiments` or press Tab in Settings. Each row explains what the selected decoder can do. Use ↑/↓ and Enter to change a setting between turns. The conversation is retained. When you open a setting, the highlighted choice is described under the list. Features the decoder lacks are named under "Not in this build".

- **KV cache** selects compact KV in RAM (`kv5`) or a hot tier in RAM with cold groups on disk (`disk5`). The hot tier holds up to 1 GiB. When the KV of the whole context can pass that or the RAM budget, the chat sets `MODEL_KV_SPILL_RAM` to three quarters of what weights, workspace and 1 GiB of experts leave in the budget. On a decoder that supports compact disk spill, `disk5` is the default if a chat resumes only from disk or the context does not fit in RAM. Other decoders start with `kv5`. Pick another format here, pass `--no-kv-spill`, or set `MODEL_KV` in the shell to keep the KV cache in RAM. Setting `MODEL_DRAFT` does not change this choice. With an external drafter (`MODEL_MTP_DIR`) the chat starts with `kv0`, the only format it verifies against. **QSA index** controls sparse attention on packages with an index. The shortcuts `/kv disk5` and `/qsa on` select these independently.
- **Draft decoding** offers **Prompt lookup** to verify up to two tokens from repeated sequences. On a compatible Qwen choose **KV cache → disk5** first, then **Draft decoding → Prompt lookup**. Compare with drafting off on the same prompt and RAM budget. **DSpark** requires compatible local draft weights and FP16 KV in RAM. On a package embedding DFlash (`dflash: true`) with `disk5_dflash_replay`, the chat enables `/draft dflash2` by default (when no `MODEL_DRAFT`/`MODEL_DFLASH=0` override is set and the context stays within any dynamic YaRN limit), with up to 7 adaptive proposals (`MODEL_DRAFT=7 MODEL_DRAFT_ADAPT=1 MODEL_DFLASH_CONF=1`) and aligned disk5 reuse. Disable PLE read-ahead first. Use `/draft off` to return to plain CPU generation (for instance on free prose or Italian, where drafting can be slightly slower).
- **Threads.** The chat passes `MODEL_THREADS` to the runtime only when `C2SI_CHAT_THREADS=N` is set or a one-line file `BINARY.chat-threads` (next to the executable) holds a positive number; the variable wins. Without either, the runtime uses all cores (or a `MODEL_THREADS` you exported yourself).
- **Expert reads.** A local `BINARY.chat-no-prefetch` file holds the measured RAM budget, such as `3G`. With that budget, disk5 and experiments off, chat disables expert read-ahead. An explicit `MODEL_PREFETCH` takes precedence. Changing `/ram` reevaluates the profile.
- **Expert borrowing** lets Inkling use released prefill workspace for extra resident experts. **Expert scheduler** starts useful reads early and considers future visits when choosing what to retain. **PLE read-ahead** starts reading hashed embedding rows before the layer consumes them.

The menu uses the capabilities of the installed executable. [Context storage](../runtime/context-and-cache.md)

Set the maximum size of each generation with `/output 1024`. Reasoning and visible text share that budget, which defaults to the smaller of 4,096 tokens and the executable’s context length.

When history leaves little room for a reply, chat first omits earlier reasoning from the prompt on supported models, then removes the oldest complete turns as needed. It tries to leave the smaller of the output setting and a quarter of the active window available. If the current turn takes more space, it can use the remaining tokens. The current question, tool calls and their results stay together. The terminal keeps the full transcript and shows a notice when older content drops out of the model’s input. This uses no additional inference. The project's instructions, skills and tool results are cut to fit a small window. A file that was cut says from which line to read on.

If a generation reaches its limit, chat can continue the same reply automatically with the exact tokens from the previous chunk. It streams one answer and reports combined timing. If the prefix no longer fits, it can reuse an excerpt of the question and the end of the actual answer, and it tells you when it does. A tool call already in progress needs the exact prefix. Tools still require a complete, validated call and file writes still require your approval.

Chat stops on the model’s end token, lack of progress or exhaustion of the continuation budget. The maximum number of extra tokens per turn is the active context window. If only reasoning is produced, chat continues on exact tokens while there is progress. In that phase, the extra allowance is `/output` bounded between 256 and 4,096 tokens. The chat also stops starting requests after two minutes without visible output in that phase. A request already running can finish. Send “continue” after an incomplete answer to pick up from the visible text. If it stops during reasoning, increase `/output` or lower `/effort`, then resend the question. Esc or Ctrl-C stops a reply. The chat keeps the printed text, the conversation and the session. The decoder starts again with the next request, so that one takes longer. With nothing running, Ctrl-C clears a draft, which Ctrl-Y brings back, and quits when there is none.

Type `/` and start entering a command to filter the list. Use ↑/↓ to select, Tab to complete, Enter to execute or Esc to close. Ctrl-G or `/help` shows the shortcuts and the project path. `/new` starts another conversation on the loaded model and keeps the settings. `/compact` asks the model for a summary and continues from it when it is shorter than the conversation. PgUp and PgDn scroll the transcript or a tool preview.

The current directory is the workspace for file tools. Qwen4 and Inkling can list a directory, read lines and propose a file edit. When it shows a diff, press `y` to approve the proposed write or `n` to decline it.

The Assistant turn shows `Thinking…` while the model emits reasoning. Ctrl-T or `/think` reveals or hides the reasoning during generation and after the turn. It appears within the Assistant turn in gray on 256-color terminals and dim on other terminals. To request more reasoning from Inkling, use `/effort low`.

The context counter shows used tokens and the active limit, or a percentage on a narrow screen. Used tokens include the rendered prompt with history and tool messages, plus tokens generated in the current request. The counter appears when the backend reports a limit.

After a turn the transcript can show `Prefill` and `Decode` token counts and rates. Prefill counts prompt tokens computed in that request after subtracting the reused prefix. Decode counts generated tokens after the first token, including a stop token if the native runtime emits it. A phase shows a rate when its measured time and token count are positive. When a turn makes several native requests around tool calls, the summary sums each phase's tokens and native times before computing its rate. `Reused` counts the prompt tokens a cache already held, and `First token` is the wait after you send the prompt. Tool execution and approval wait times sit outside those native measurements. [Native phase definitions](../runtime/decode-and-prefill.md)

The picker scans `data/builds/` and `build/` in the C2Si checkout. To list a different trusted model directory without loading any weights, run

```sh
c2si chat --models-dir "/path/to/models" --list
```

## Compile a checkpoint

Run this example from the repository root once the compiler, checkpoint and corpora are available.

```sh
MODEL_DIR=data/models/qwen2.5-0.5b-instruct
build/c2si inspect "$MODEL_DIR"
build/c2si compile "$MODEL_DIR" -o build/qwen --target host --reduction 70 --corpora data/corpora
build/qwen info
```

Run `build/c2si inspect "$MODEL_DIR" --metadata-only` to check the safetensors headers and, for sharded checkpoints, the weight index. This can diagnose missing shards, malformed headers, or truncated files before a recipe is available. The result covers the checkpoint schema and leaves forward execution and lowering unchecked.

If the checkpoint ships its tokenizer in a separate directory, pass that directory explicitly. For example, `build/c2si tokenize "$MODEL_DIR/tokenizer-compat" --ordinary < input.txt` reads the local `tokenizer.json` and treats added-token spellings as ordinary text. The tokenizer export defines its declared control IDs. Verify the vendor’s chat encoder separately.

Use `build/c2si tokenize TOKENIZER_DIR --segments segments.json` for an already formatted prompt. The file is an array of objects with a `text` string and a `control` boolean. Set `control` to `true` for trusted delimiters and to `false` for user content. The tokenizer encodes each segment separately before concatenating the IDs.

The segment command also reads JSON from stdin with `--segments -` and accepts a direct tokenizer JSON path, such as a saved `OUTPUT.tokenizer.json`.

- `inspect` shows the recognized composition. `tokenize` turns text into `COUNT ID ...`. Compiler `score` evaluates those IDs with the original C reference.
- `compile` searches a quality target on eligible dense models. For MoE, provide a size choice with `--budget` or `--reduction`, or a width plan with `--bits FILE`. `--quality` sets the allowed perplexity increase. `--target host` measures eligible runtime choices on this Mac. A named or saved profile supplies target settings without that host tuning pass.
- `--memory GIB` budgets compilation and native evaluation. `--cache DIR` reuses compatible calibration segments. `--sensitivity FILE` stores the reusable sensitivity measurements. The explicit stages are `bits`, `quantize`, `lower` and `link`. `--keep-build DIR` saves `schedule.h`, `forward.h`, `weights.bin` and any expert payload for relinking. `gate` evaluates an existing executable. `link` uses the saved schedule and payload for a runtime-only rebuild.
- Use `build/c2si link schedule.h weights.bin OUTPUT --target m4` to restore the CPU target from a retained M4 build. `link` accepts the same named targets and saved JSON profiles as `compile`. `--target host` identifies this Mac and uses the tuning defines already saved in the schedule. The three-argument form uses `-mcpu=native`.
- For a new schedule from an existing calibration, use `lower --bits FILE --cache DIR --cache-only on --reconstruct off`. This requires compatible calibration records for every segment. A missing or malformed record stops lowering before the compiler can recalibrate that segment.
- To propose mixed expert projection widths from a retained sensitivity table, run `bits --domain-alloc candidates --projection-candidates on --sensitivity FILE --require-pooled on`. The compiler checks the table before any sensitivity forward. It can recover missing per-domain errors from the calibration rows. The JSON contains proposed plans for a later search evaluation.
- Use `--verification sample` for one held-out row per served domain in both prefill and decode. The report separates the sample and the native/C search agreement. A sample can finish with the binary retained even if a domain exceeds its limit. `passed_quality_gate` stays false. The default `--verification full` runs the full gate.
- Use `--verification search` to compare the native binary with its quantized C reference on the search panels alone. The compiler skips both sides of the held-out evaluation. Its report records native/C agreement and leaves the full gate deferred.
- The outputs include the executable, `OUTPUT.json` or the explicit `--report` path, and available tokenizer files alongside the binary. MoE uses `OUTPUT.experts`. Check the exit status and report. An executable can remain after a failed checkpoint quality gate.

[All compiler options](../../spec.md) · [Pipeline and outputs](../compiler/pipeline.md) · [Report and gate code](../../../src/compile.c)

## Send token IDs directly

```sh
printf '4 11 12 13 14\n' | build/qwen generate 2
printf 'generate 2 4 11 12 13 14\n' | build/qwen serve
```

`generate MAX_TOKENS` emits `TOKEN ID` lines and terminates with `METRICS` and a JSON object. Its optional sampler arguments are `TEMPERATURE TOP_K TOP_P SEED`. A `serve` request starts with `generate MAX_TOKENS` or `bench PREFILL_TOKENS`, followed by `COUNT ID ...`. Read through the metrics line before sending another request. `bench` runs the supplied continuation and `score` emits evaluation lines for supplied sequences. `logits PREFIX_TOKENS` writes raw FP32 vocabulary scores. [Input and output code](../../../runtime/native.c) · [Prefill and decode](../runtime/decode-and-prefill.md)

## Chat in the terminal

Install the Python dependencies from `tools/requirements.txt`. This example points the client at the compiled binary and its matching checkpoint metadata.

```sh
python3 frontend/chat/run.py --binary build/qwen --model "$MODEL_DIR" --chat --greedy --metrics
```

Prepare the local codec once before tokenization, compilation or chat with a downloaded Qwen4-35B-A3B checkpoint.

```sh
python3 tools/stage_qwen4_tokenizer.py "$MODEL_DIR"
```

The script checks the assets from revision `e45bb9529f2e6c3f4c2c91984926a3e1619f296d`. It verifies 248,044 ordinary byte ranks, completes the 276 control IDs and stages `c2si-tokenizer/` and `tokenizer-source.json`. The declaration selects ordinary text for corpus tokenization. A repeat run verifies and reuses the same files. No vendor files are overwritten and no vendor Python is run. Native chat covers text messages and reasoning effort.

For Qwen4 text chat, use a local codec whose `tokenizer_config.json` declares `"c2si_chat_protocol": "qwen4-text-v1"` or the vendor's `Qwen4Tokenizer` class. The client handles text turns for the system, developer, user and assistant and passes each segment to `c2si tokenize`. It supports `--effort off|low|high|xhigh`, with `high` as the default. Use `--raw` for unformatted ordinary text.

With an explicit `tokenizer-source.json`, a successful compile saves the model and generation config with the selected tokenizer files as `OUTPUT.*.json`. Keep the executable, its `OUTPUT.json` or `report.json`, and the associated files together. Point `--model` at that directory to use the saved bundle. The client checks the asset digests and the executable's vocabulary, stop tokens and context limit for the declared Qwen4 profile.

Pass the checkpoint directory explicitly with `--model`. The client reads unprefixed tokenizer filenames from that directory. The compiler writes companions with the output binary name as a prefix.

The client uses the checkpoint's tokenizer and chat template, streams the generated text, and keeps one native process for greedy turns. Sampling uses a separate `generate` process per turn. Use `--prompt` for one reply or `--max-tokens` to limit the reply. A blank line or Ctrl-D exits. `/reset` clears the conversation. For a model picker, scrollable chat and project tools, use the terminal chat above. [Client options](../../../frontend/chat/run.py) · [Interface directories](../../../frontend/README.md) · [Dependencies](../../../tools/requirements.txt)

## Trace one sentence from terminal to executable

1. **Messages to IDs.** Inside `main`, `reply` applies the checkpoint template and then tokenizes with `add_special_tokens=False`. The template already contains role markers. The client checks for a nonempty prompt, valid vocabulary IDs and room for a response. Changing the template can therefore turn identical visible text into a different numerical request. [Preparing the request](../../../frontend/chat/run.py#L157)
2. **IDs to predictions.** `Engine.request` sends the ID count and IDs. It retains a `serve` process for greedy requests and starts `generate` with request options for sampling. In native code `run_tokens` distinguishes the prompt from a supplied continuation, checks reuse and enters prefill and decode. [Sending to the process](../../../frontend/chat/run.py#L41) · [Native entry point](../../../runtime/native.c#L4003)
3. **Predictions to text.** `Engine.stream` reads each `TOKEN` line, holds incomplete UTF-8 sequences and interprets reasoning and answer markers. A `METRICS` line ends a greedy request. The client appends the visible answer to conversation history and renders the next prompt from the template. [Reading the response](../../../frontend/chat/run.py#L63) · [When the prefix can be reused](../runtime/context-and-cache.md)

---

[Handbook](../README.md) · [Previous · Model support](../support/matrix.md) · [Next · Roadmap](../roadmap/README.md)

If a request ends before producing a visible answer, the client reports whether it exhausted the token budget or emitted an EOS token. Interactive history keeps completed replies. Reasoning goes to the terminal on stderr. Use `--show-reasoning` to include it when redirecting stderr.
