# Checkpoint to Silicon — C2Si

[English](docs/en/README.md) · [Italiano](docs/it/README.md) · [Español VE](docs/es-VE/README.md)

*C2Si, pronounced “see to see”.* **The model gives the executable its shape.**

The repository name is `checkpoint-to-silicon`. The compiler command is `c2si`.

`c2si` compiles a local Hugging Face language model for inference on Apple Silicon. It reads the checkpoint’s configuration and tensors, chooses how to store the weights, and generates a macOS arm64 executable with a schedule specialized for that model. A dense model carries its weights in the executable. A mixture-of-experts (MoE) model keeps the expert weights in a companion `OUTPUT.experts` file for streaming.

## The thesis

What does a Mac gain when the compiler knows the model before a single token arrives? In decode, producing one token can require another trip through hundreds of megabytes of weights. A precision chosen for each matrix or expert can reduce that traffic while preserving the predictions that matter. In prefill, a batch of prompt positions reuses each matrix. That changes which hardware earns its keep. On an M4 the compiler can run suitable matrix products on the CPU's SME unit or use Metal on eligible GPU paths. The generated driver carries the model's order of operations, including Inkling's trained loop. Its learned coefficients remain packed numerical data.

The Qwen2.5-0.5B comparison gives both sides of the argument. CPU decode without drafts reached 185–230 tokens/s against roughly 168–172 for Ollama on GPU. At 512 prompt tokens Ollama had the fastest prefill, while SME used less energy per prompt token than Metal in our binary. A second dense model compiled within its EN/IT quality limit. Larger routed models add expert I/O and, for Inkling, repeated layer visits. The chapters trace these findings from the weight file to the instructions and the evidence still needed to generalize them. [Read the thesis](docs/en/thesis/README.md) · [Results and conditions](docs/en/measurements/results.md)

### Trace a learned weight into the binary

Inkling stores 128 experts per layer. In the 10.91 GB build, expert 3 of layer 8 occupies a ternary block in the expert file. When the router selects it, the runtime expands that block in a slot and uses its three projections. Expert 31 in the same layer has no weight extent and is masked before selection. The generated driver visits layer 8 three times with shared coefficients and separate attention state.

Follow the [annotated layer in English](docs/en/thesis/inkling.md), [in italiano](docs/it/thesis/inkling.md) or [en Español VE](docs/es-VE/thesis/inkling.md). The chapter connects entries from the generated headers to the C that writes and consumes them. The [measurement protocol](docs/en/measurements/protocol.md) explains how to tell weight error from an error in native execution.

## What happens to a model

1. **Read its structure.** The frontend matches a supported recipe and binds the tensors to operations such as attention, normalization, expert routing and residual connections. The composition records which layers run, in which order, and which weights they share. Inkling, for example, stores 24 layers and applies them 48 times per token.
2. **Measure a reference.** The compiler tokenizes calibration and evaluation text with the checkpoint’s tokenizer. It measures the original model and estimates which matrices and experts are most sensitive to compression.
3. **Transform a candidate.** Dense allocation can assign 3–6 bits to each matrix. For MoE, the allocator normally chooses 2, 3 or 4 bits per routed expert. It can also consider pruning or packed ternary experts when enabled. The quantizer rotates eligible matrices, packs their coefficients into small integer codes and fits the scales against calibration data. The build writes the result separately from the original checkpoint.
4. **Generate and tune the executable.** Lowering emits the calls, dimensions, weight offsets and execution order for this model. The numerical coefficients remain packed data. The generated driver and shared kernels compile to native instructions. The host tuner measures supported alternatives such as thread count, SME thresholds and KV cache format and links the selected defaults.
5. **Check the actual binary.** The normal compile compares its predictions with the quantized C model and with the original reference in both prompt processing (prefill) and token generation (decode). The JSON report records the result. A binary file can exist after a failed quality check. Read the exit status and report before treating it as validated.

Follow an input checkpoint through the [compiler pipeline](docs/design/compiler-pipeline.md), see exactly [which weights change](docs/design/weight-transforms.md), or inspect [what executes in the native runtime](docs/design/runtime.md).

## Install the chat

The terminal chat (TUI) runs on Apple Silicon (macOS arm64). You need Python 3.9 or later and Apple's Command Line Tools (`xcode-select --install`). Run the installer from the repository root.

```sh
./install.sh
```

The installer creates or reuses `.venv`, installs the Python dependencies, builds the compiler and TUI, and installs `~/.local/bin/c2si`. Set `C2SI_VENV` or `BINDIR` to override the environment or command directory. Keep the checkout in place and follow the installer's `PATH` instructions if needed.

The prebuilt decoder targets **macOS 14.4+**. Compiling models with `build/c2si` requires **macOS 15+** for `BLASSetThreading`.

## Download a compiled model

**Qwen4-Mixed-16G** · Download link pending publication on Hugging Face Hub.

The full package takes about **24.4 GiB (26.2 GB)** on disk. Keep `model` (2.0 GiB), `model.experts` (13.8 GiB), `model.ple` (8.6 GiB) and the JSON and tokenizer files (about 9 MB) together in one folder. You can put it anywhere.

- **Hardware.** We recommend an M4, M5 or later with at least 16 GiB of unified memory. The decoder has run on an M4 with macOS 27. It checks for SME2 at runtime, but M2 and M3 remain untested on physical hardware. M1 lacks I8MM and is unsupported.
- **Verification.** The executable is ad-hoc signed and **not notarized**. Only run a package from a source you trust. Compare the downloaded files with the SHA-256 checksums in `model.json`. The launcher checks for missing files without hashing the large weight files.
- **License.** Check and retain the base model's license and notices when redistributing a compiled package. Qwen4-35B-A3B uses Apache-2.0.

### Point C2Si at the model

After downloading the folder, substitute its actual path below. This saves the path and opens chat.

```sh
c2si chat --model /path/to/Qwen4-Mixed-16G --save
```

If C2Si reports a permissions problem, run `chmod +x model` inside the model folder. If it reports quarantine, use `xattr -d com.apple.quarantine model` there **only after verifying the source**. Then retry the command.

With no explicit paths, `c2si` searches the checkout's `data/builds/` and `build/` plus saved paths. If it finds nothing in an interactive terminal, drag the folder or its `model` file into the prompt, or paste its path and press Return. C2Si remembers it in `~/.config/c2si/config.json` by default. Leave the prompt empty to quit.

For a library of compiled models, list its contents without loading weights, then save the directory and open chat.

```sh
c2si chat --models-dir /path/to/models --list
c2si chat --models-dir /path/to/models --save
```

## Terminal chat

Run **`c2si`** in your project directory. Chat opens the first discovered model. Press **Tab** to pick another, then use **↑ / ↓** and **Enter**. Type a prompt and press **Enter** to send it.

The row above the prompt shows the model, speed, memory and context use. After a reply, check the prefill and decode rates or open `/status` for details. Qwen4 and Inkling can list and read workspace files. Review each proposed diff before pressing **y** to allow the write or **n** to decline.

### Chat options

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

### Runtime defaults

- **RAM.** Chat sizes the budget from host memory, model weights and memory already in use. For Qwen4 on a 16 GiB Mac, that typically means 9 GiB, or 8 GiB under load. Resident memory can differ from this budget.
- **KV cache and drafting.** Compatible decoders can spill older KV groups to disk (`disk5`) when the context would exceed RAM. With embedded DFlash2 and compatible `disk5` replay, chat enables `/draft dflash2` by default for up to seven adaptive proposals. Use `/draft off` to disable drafting.
- **Attention.** QSA starts off on Qwen4 for full causal attention. Use `/qsa on` for approximate sparse attention on long prompts. See the [chat guide](docs/en/interfaces/cli-and-chat.md#terminal-chat) for overrides and context management.

### Slash commands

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

### Keyboard shortcuts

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

## Build and inspect

Use macOS on Apple Silicon with `make` and Apple’s `xcrun clang`. The Makefile builds the compiler for the Mac it runs on (`make MCPU=apple-m2` overrides it). The compiler uses system frameworks including Accelerate and IOKit. Building GPU-enabled output also requires the Metal compiler available through `xcrun`.

```sh
make -j1
build/c2si inspect data/models/qwen2.5-0.5b-instruct
```

Existing scripts can call the same executable through `build/modelc`. The example assumes the checkpoint is present in `data/models/`. To try inspection with a small deterministic fixture, use Python with NumPy installed:

```sh
python3 tools/make_tiny_inkling.py data/models/tiny-inkling2
build/c2si inspect data/models/tiny-inkling2
```

## Compile and use a local checkpoint

For this dense example, provide the checkpoint and the English and Italian calibration/evaluation corpora. The compiler reads `wiki-{train,valid,test}.txt` and `it-{train,dev,test}.conllu` under `data/corpora/`. MoE builds also use the `code`, `math` and `reasoning` splits. The [corpus preparation tool](tools/make_corpora.py) documents the inputs for those three sets.

```sh
build/c2si compile data/models/qwen2.5-0.5b-instruct -o build/qwen \
  --target host --reduction 70 --corpora data/corpora
build/qwen info
python3 frontend/chat/run.py --binary build/qwen --model data/models/qwen2.5-0.5b-instruct --chat --metrics
```

For the [terminal chat](#terminal-chat), [install the TUI](#install-the-chat) and run `c2si` from your project directory. If you already have the chat Python environment active, `make install-cli` builds and installs the interface.

The chat tool uses `tokenizers` and `jinja2`, listed in [tools/requirements.txt](tools/requirements.txt). The native executable also accepts token IDs directly. Use `--keep-build DIR` on the compiler to retain the selected weights and schedule for a later `c2si link`. The [CLI reference](docs/spec.md) covers the other options.

## Evidence on the M4

These end-to-end runs used a 70% size reduction relative to FP16. Perplexity change is relative to each checkpoint reference. Prefill used a 512-token prompt.

| Model | Weight payload | Native perplexity change, EN / IT | Prefill | Decode | Compile time |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B-Instruct | 296 MB | +3.26% / +3.72% | 2,691 tok/s | 259 tok/s | 24 min |
| Qwen2.5-1.5B-Instruct | 926 MB | +1.24% / +2.85% | 555 tok/s | 98 tok/s | 83 min |

### Qwen2.5-0.5B with Ollama

A separate M4 campaign compared the 296 MB q70 build with Ollama's 397 MB Q4_K_M. Prefill used a resident model. Decode depends on the drafting policy and prompt mix.

| Runtime and mode | Prefill, 128 tokens | Prefill, 512 tokens | Decode |
|---|---:|---:|---:|
| q70, SME prefill and CPU decode | 2,312 tok/s | 2,617 tok/s | 185–230 tok/s without drafts, 280 with greedy drafting on eight prompts |
| q70, Metal | 2,026 tok/s | 2,862 tok/s | 138 tok/s |
| Ollama Q4_K_M, GPU | 2,125 tok/s | 3,104 tok/s | ~168–172 tok/s |

Ollama led the 512-token prefill in this comparison. The q70 CPU path had the higher observed decode rate even with drafts disabled. Ollama on CPU recorded about 143 tok/s in decode. System load varied. Ollama's perplexity on the project panels and a matched 1.5B comparison remain open. [Measurement tables](docs/measurements/evidence.md#resident-prefill-and-ollama) · [Comparison harness](tools/bench_compare.py)

### Measurements on real MoE checkpoints

| Build on M4 | Stored size | Observed throughput | Quality against the published checkpoint |
|---|---:|---|---|
| Qwen4-35B-A3B, mixed precision (`Qwen4-Mixed-16G` + embedded `incoai` DFlash2) | 25.8 GB including experts and PLE (`model` 2.0 GB, experts 14.8 GB, PLE 9.2 GB); 1M context via QSA link + `disk5` | At 9 GiB (`MODEL_PREFILL=neon`, 128 tok, `diff=0`): **29.9 tok/s** harmonic mean across 11 texts (**+19%** vs 25.1 without drafts) — JSON **48.4** (peak 50.1), copy **41.5**, GSM8K reasoning **32.3–34.7**, code **31.2**, prose 24.3, Italian 23.1. Live TUI Italian chat (`disk5`, SME, default TUI settings): **136.8 tok/s** prefill on 8,467 tokens and **26.4 tok/s** decode over 700 tokens. | Token-exact parity against drafts off on the same prefill path; `MODEL_QSA=0` retains exact full causal attention up to 1,048,576 positions. [Drafters](docs/measurements/qwen4-drafters-m4.md) · [disk5 scan](docs/measurements/qwen4-disk5-scan-m4.md) |
| Qwen3-30B-A3B, mixed precision | 12.61 GB including experts | EN prefill 147–186 tok/s at 1,024 tokens. Teacher-forced decode 29.0–29.7 tok/s EN and 34.9–36.6 IT at a 6 GiB expert budget, untuned. | All five native decode panels passed. Code prefill reached **+5.23%** perplexity against a +5% limit. The other four prefill panels passed. |
| Inkling 2 Mini, uniform 4-bit matrix plan | 13.99 GB including experts | Prefill 21.5–27.4 tok/s at 1,024 tokens. At a 6 GiB expert budget, greedy decode without drafts reached 5.96 tok/s EN and 6.69 IT under concurrent load. | Eight short EN/IT rows gave a native-to-quantized-C gap of +0.0055 nat/token. This covers a subset of the full gate. |
| Inkling 2 Mini, historical mixed-precision profile | 10.90 GB including experts, from a 19.5 GB checkpoint | 14.5 tok/s greedy decode, drafts off, 127 tokens after a 26-token prompt, `MODEL_MEMORY=8`. | Short decode profile. |
| Inkling 2 Mini, original retained mixed-precision executable | 10.91 GB including experts | Full held-out scoring with an 8 GiB guard. Peak sampled group RSS was 7.14 GiB. | All five domains passed the +5% point-estimate gate in both modes. Code reached **+4.285%** in prefill and **+4.600%** in teacher-forced decode. [Independent gate](docs/measurements/evidence.md#full-held-out-inkling-gate) |

On the retained 10.91 GB Inkling build, a fresh 29-token Italian prompt produced the same 32 greedy tokens at each total RAM cap. The fixed-weight runtime relink decoded at **6.00 tok/s with 4 GiB, 10.56 with 6 GiB and 16.18 with 8 GiB** at its default settings. A separate comparison at 4 GiB reduced the expert prefetch horizon from eight to two. Requested expert bytes fell from 14.90 to 10.96 GB and decode rose from 6.35 to 6.90 tok/s. The original executable's separate native search panel recorded +5.46% code perplexity. Its full held-out gate covers 320 prefill rows and 80 stepwise decode rows. The relink has its own checksum and greedy-token checks. [Matched runtime measurements on M4](docs/measurements/inkling-runtime.md) · [Gate data](docs/measurements/inkling-gate.json)

In the 12.61 GB Qwen3 build, 2,011 of the 6,144 routed experts received 2 bits, 2,323 received 3 bits and 1,810 received 4 bits. Attention, the head and the embedding used 4 bits. This is one measured allocation at one storage budget.

On the same 16 GiB Mac, Ollama 0.40.21 recognized the 10.15 GB Inkling GGUF. Its default CPU loader triggered memory pressure, and the explicitly CPU-only configuration without weight repacking reached the 7.5 GiB RSS stop before returning a token. The trials establish startup memory costs. An Inkling throughput ratio against Ollama is still open. [Ollama startup trials](docs/en/measurements/results.md#could-ollama-serve-the-same-inkling-prompt-within-the-memory-budget)

Prompt lengths, memory settings and decode protocols differ across these builds. The [measurement log](docs/measurements/evidence.md) records the full protocols. The [roadmap](docs/en/roadmap/README.md) tracks model qualification and compiler development. The [architectural review index](docs/roadmap/README.md#architectural-review) maps each original ID and priority to its implementation and acceptance criteria.

## Repository map

| Path | Purpose |
|---|---|
| [frontend/](frontend/) | User interfaces. The terminal model picker and text chat client live in `chat/`. `compiler/` is reserved for the planned compiler TUI. |
| [src/](src/) | Compiler. `frontend/` and `ir/` describe the input. `reference/`, `analysis/` and `quant/` measure and transform it. `lower/`, `target/`, `emit/` and `eval/` produce and validate the native executable. |
| [runtime/](runtime/) | Code compiled into the model binary. `tech/` contains the shared CPU kernels. The Metal sources support eligible GPU paths. |
| [tests/](tests/) | Unit, integration and parity tests. [fixtures/](tests/fixtures/) holds the small versioned width tables and runtime headers. |
| [tools/](tools/) | Corpus and fixture preparation, reference comparisons, benchmark and replay tools. |
| [bench/](bench/) | Standalone kernel microbenchmarks and experimental ANE probes. |
| [docs/](docs/README.md) | Documentation index with a source map, implementation guides, measurement protocols, research and measured results. |
| `build/` | Local compiler binaries, objects, tests and reusable reference/tuning caches. |
| `data/` | Local `models/`, `corpora/`, width plans in `bits/`, and retained model artifacts in `builds/`. A fresh checkout contains the source tree. These inputs and outputs are supplied locally. |

## Tests

`make runtime-check` syntax-checks the native CPU and Metal host sources using versioned fixtures. It requires the Apple toolchain and works without model downloads. `make test` runs the compiler and runtime tests. `make features` checks capabilities across dense, MoE and looped tiny models. The full suites require the checkpoint paths in the [Makefile](Makefile), local corpora and the generated tiny checkpoints. Missing checkpoints fail by default. `MODELC_ALLOW_SKIP=1` explicitly permits a partial run and prints which model checks were skipped.
