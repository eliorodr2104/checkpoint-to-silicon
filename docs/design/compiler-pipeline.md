# From checkpoint to native executable

Run `build/c2si compile MODEL_DIR -o OUTPUT` with a local Hugging Face model directory. Dense models can start
with the default quality search. For a mixture of experts (MoE), supply `--budget BYTES`, `--reduction PCT`, or
`--bits BITS.json`. The corpus directory defaults to `data/corpora`. The default quality limit is a 5% increase
in perplexity on each served panel. [CLI and defaults](../../src/main.c)

## 1. Read the checkpoint and describe the model

The frontend reads `config.json` and maps the safetensors file or its indexed shards read-only. It validates dimensions
and binds each tensor to an operation. The composition records the embedding and readout, norms, attention,
MLP or expert projections, residual operations, and any loop transitions. It distinguishes stored layers from
their applications, so a loop can visit the same weights multiple times. Inkling 2 Mini applies 24 stored
layers 48 times per token. Its MoE router selects 8 of 128 experts per token in each MoE application.
Inkling also has convolutional state, sliding and global attention, and packed source experts that the
reference widens when needed.
[Frontend](../../src/frontend/model.c), [composition](../../src/ir/composition.h), [packed experts](../../src/frontend/nvfp4.c)

## 2. Establish the reference and choose widths

The compiler tokenizes the corpora with the checkpoint tokenizer and runs an FP32 reference. The gate
reference uses the original checkpoint before measured norm folds or loop overrides. Separate search panels
guide the size search. Defaults cover English and Italian, plus code, math, and reasoning for MoE. With
`--languages`, lowering can omit unused readout rows while preserving token IDs and retaining required tokens.
MoE keeps its three domain panels. `--focus` gives other served panels twice the NLL allowance.
[Compiler](../../src/compile.c), [evaluation](../../src/eval/eval.c)

Calibration rows supply the inputs used to measure quantization error. Dense allocation uses per-matrix
sensitivity at 3–6 bits from held-out logit divergence and can apply measured norm folds. MoE allocation uses
routing-weighted expert error and layer sensitivity. Each expert's gate, up, and down share one width, normally 2–4 bits.
The size budget includes core and expert payloads. `--reduction` uses two bytes per checkpoint tensor element as
its baseline. `--sensitivity FILE` reuses measurements when the inputs
match. `--bits` loads a width plan directly. `MODELC_MOE_CALIBRATION_BOOST=code:2` adds code training rows while
keeping the ordinary gate panels and limits. [Dense sensitivity](../../src/analysis/sensitivity.c),
[MoE sensitivity and allocation](../../src/analysis/moe.c), [compiler options](../../src/compile.c)

## 3. Calibrate, quantize, and score the candidate

Calibration taps attention and feed-forward inputs and pools the second moments across visits to each stored
matrix. The readout uses final reference activations, and a separate embedding uses nearest rounding for lookup.
The routed MoE path calibrates individual experts on their assigned tokens. Inkling shares layer-input moments
for expert gate/up and uses an identity moment for down.
Sequential calibration advances activations through the weights already quantized. The compact quantizer uses
Hadamard rotation and 64-column groups, feeds rounding error back through later columns, and repairs the stored
scales and offsets. `--reconstruct on` adds dense block-level header and norm-gain fitting and requires a
whole-model reference. Router refitting is standard for the supported plain MoE path and experimental opt-in
on looped Inkling through `MODELC_MOE_REFIT=1`. [Calibration](../../src/quant/calibrate.c),
[Quantizer](../../src/quant/quant.c), [compiler](../../src/compile.c)

The quantized C model runs on the search panels. The default dense build tries additional width plans when
the measured quality suggests a better size. The `--stop` rule can end this search when the expected saving
is small. For an eligible shared loop, `--loop-passes 2|3|4` changes the candidate's applications after measuring
the original baseline and width sensitivity. `--cache DIR` reuses compatible calibrated segments on the
mapped path. `--memory GIB` sizes compiler work and budgets native children from the remaining allowance.
[Compiler](../../src/compile.c), [calibration cache](../../src/quant/calibrate.c)

## 4. Lower and link

Lowering packs weights and writes `schedule.h`, `forward.h`, and `weights.bin`, plus `weights.bin.experts` for
MoE. The schedule specifies dimensions, weight offsets, and state. The generated driver calls shared runtime
kernels. Plain running-sum compositions use the simpler driver, while block residuals and loops use the
general driver, with state assigned per layer application. The linker embeds the core payload into a macOS
arm64 executable and places the expert payload beside it. [Lowering](../../src/lower/lower.c),
[general driver](../../src/lower/general.c), [linker](../../src/emit/link.c)

## 5. Tune the linked runtime and check quality

The default `--target host` probes the Mac and measures the linked model. Tuning compares supported pool,
KV, SME, expert-streaming, and Metal choices, and estimates prefill thresholds and draft verification cost.
The compiler writes the selected defaults into the schedule and links again. Named M2/M3/M4 targets and JSON
profiles use profile defaults. `--prefer speed` chooses a different automatic backend policy from the default
`eco`. The native gate still executes the result locally, which requires compatible hardware.
[Target profiles](../../src/target/target.c), [tuning](../../src/lower/tune.c), [compiler](../../src/compile.c)

The final binary must agree with the quantized C model on search-panel NLL. The gate then checks native
prefill and token-by-token decode against the checkpoint reference and reports perplexity, KL divergence,
and top-token agreement. A quality failure returns status 2. The compiler retains a failed candidate if its
native and C scores agree, and removes the executable if they disagree. Successful host builds also measure
speed and energy. [Gate](../../src/eval/eval.c), [report and exit handling](../../src/compile.c)

## Outputs and runtime limits

- `OUTPUT` embeds the core weights. Keep `OUTPUT.experts` beside it for MoE. The compiler copies available
  tokenizer and chat-template files as `OUTPUT.tokenizer.json`, `OUTPUT.tokenizer_config.json`, and
  `OUTPUT.chat_template.jinja`. Runtime commands accept token IDs, and the tokenizer files support the text tools.
- `OUTPUT.json` or `--report FILE` records widths, payload size, search and gate results, hashes, tuning, and
  available performance measurements. `--keep-build DIR` retains the selected lower artifacts in a new
  directory. `c2si link DIR/schedule.h DIR/weights.bin OUTPUT` can rebuild from those artifacts directly.
- Qwen2/3 dense and Qwen3 MoE use the shared CPU runtime. SME requires compatible Apple Silicon. Full Metal
  prefill and split execution require an eligible dense composition. Inkling runs a CPU driver with optional
  partial Metal offloads on supported operations and hardware. Hybrid builds require `MODELC_METAL_HYBRID=1`
  at link time and explicit runtime selection. [Runtime](../../runtime/native.c), [Metal setup](../../src/emit/link.c)
- Eligible Inkling builds advertise `dspark` in `OUTPUT info`. With drafts enabled, `MODEL_MTP_DIR=DIR` and
  `MODEL_KV=0` select the optional drafter using the matching config, `mtp.safetensors`, and original BF16 readout.
  The target verifies proposals before accepting them. Prompt lookup remains available without the sidecar.
  [Capability checks](../../src/lower/general.c), [draft runtime](../../runtime/tech/mtp.c)

When resuming after a compiler change, `MODELC_REFERENCE_CACHE_FROM=SHA256:/absolute/path/to/old-modelc`
selects the saved compiler as the producer of **both** original-checkpoint reference measurements. Supply its
SHA-256 and the original arm64 executable. Gate and search reuse still require the matching checkpoint,
configuration, ordered row inputs, host and thread settings, plus valid record checksums. A missing or
invalid reference stops the run before recomputation. Candidate scores still come from the current compiler.
The complete report records the selected producer's SHA-256 under `sha256.teacher_producer`.

The [weight guide](weight-transforms.md) follows individual tensors through compression. The [runtime guide](runtime.md)
follows the emitted calls during inference. See the [compiler spec](../spec.md) for the commands and
[current status](../en/roadmap/README.md) for open full-model checks.
