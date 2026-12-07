# Inside the native runtime

Each compiled model is a macOS arm64 executable. It reads token IDs, applies the generated forward pass, and
returns tokens, logits, scores, or measurements. The core weights are read-only numeric operands embedded in the
Mach-O `__MODEL` segment. For a mixture of experts (MoE), `BINARY.experts` supplies the expert operands separately.
[Native runtime](../../runtime/native.c), [linker](../../src/emit/link.c)

## The boundary between compiler and runtime

The composition in `src/ir` describes operations, tensor bindings, and the order of layer applications.
`src/lower` produces `schedule.h` with dimensions, operand offsets, formats, and a prefetch plan, and
`forward.h` with calls into the selected technology kernels. The simpler driver covers running-sum stacks such
as dense Qwen and Qwen3 MoE. Inkling uses the general driver for block attention residuals, loop transitions, and
state allocated per application. Multiple applications of a looped layer reuse its stored weights.
[Composition](../../src/ir/composition.h), [simpler driver](../../src/lower/lower.c),
[general driver](../../src/lower/general.c)

`src/target` supplies CPU features and a build profile. `src/lower/tune.c` measures a finite set of supported
settings on the host's built model and records choices such as thread counts, prefill crossovers, and KV format.
`src/emit` compiles the generated C driver together with `native.c` and links the payload and any selected Metal
library. At execution, the runtime chooses among the compiled paths using request shape, capabilities, and
`MODEL_*` overrides. [Target profiles](../../src/target/target.c), [tuning](../../src/lower/tune.c),
[linker](../../src/emit/link.c), [compiler stages](compiler-pipeline.md)

## Binary protocol and control flow

- `BINARY info` reports model dimensions, supported KV layouts, tuning defaults, Metal capabilities, expert file
  size, and DSpark compatibility. `BINARY --help` describes the command and settings interface.
- `generate MAX_TOKENS`, `bench PREFILL_TOKENS`, and `logits PREFIX_TOKENS` read `COUNT ID ID ...` on stdin.
  Generation streams `TOKEN` lines, the benchmark uses the supplied continuation, and `logits` writes raw FP32
  scores. `score` accepts multiple rows and reports per-row and aggregate next-token loss.
- `serve` keeps weights and session state open. It accepts `generate MAX COUNT ...`, `bench PREFILL COUNT ...`,
  and `verify PREFILL STEP COUNT ...` until EOF. Each request ends with a JSON `METRICS` record. Text tokenization
  and chat formatting are in the companion tool. [Protocol](../../runtime/native.c), [text frontend](../../frontend/chat/run.py)

In `native.c`, `main` loads the executable's data, selects backends, and dispatches the command. `run_tokens`
coordinates prompt reuse, prefill, generation or forced decode, and metrics. `score_plan` walks the same model
over supplied rows. The generated `block_step` calls technology kernels and the readout for each block of tokens.
The same file owns quantized matrix dispatch, the worker pool, KV allocation, expert residency, and profiling.
[Runtime core](../../runtime/native.c)

## Technology kernels

| Area | Runtime sources and responsibilities |
| --- | --- |
| Input and output | [Embedding and readout](../../runtime/tech/embed.c) handle token lookup, projection to vocabulary, and score capping where configured. [Norms](../../runtime/tech/norm.c) handle RMS normalization across the model width or within attention heads. |
| Attention | [Attention](../../runtime/tech/attention.c) prepares projections and computes tiled attention with masking, softmax, and the value product. [SME attention](../../runtime/tech/sme_attention.c) adds SME paths, including grouped int8 scores. |
| Feed-forward | [Dense FFN](../../runtime/tech/ffn.c) schedules gate/up and down. [MoE](../../runtime/tech/moe.c) chooses experts, groups tokens, overlaps reads, and accumulates the routed outputs. |
| State and control | [Convolution](../../runtime/tech/conv.c) maintains local history. [Residuals](../../runtime/tech/residual.c) implement running-sum writes and Inkling's learned reads of saved streams. [Loop control](../../runtime/tech/loop.c) mixes messages from previous passes. |
| Matrix and math helpers | [BF16 projections](../../runtime/tech/bf16.c), [table operands](../../runtime/tech/table.c), [fused SME](../../runtime/tech/sme_fused.c), and [vector expf](../../runtime/tech/expf.h). |
| Drafting | [MTP](../../runtime/tech/mtp.c) manages the optional DSpark drafter and its request-scoped state. |

DeltaNet, hyper-connections, and hashed n-grams have standalone technology tests. The drivers accept a defined
set of operations and shapes. The current general driver requires attention and MoE, and checks for `ROPE_NONE`
in its attention blocks. [DeltaNet](../../runtime/tech/deltanet.c), [hyper-connections](../../runtime/tech/hyper.c),
[hashed n-grams](../../runtime/tech/ngram.c), [technology tests](../../tests/test_tech.c),
[general driver checks](../../src/lower/general.c)

## Matrix work, caches, and the pool

- **Packed weights.** Compact quantized matrices store codes in four-row tiles with per-group headers and FP16
  row units. NEON uses `USDOT` with quantized activations and applies scales and offsets. The optional 3/4-bit
  table layout maps codes to signed int8 levels with `TBL` and uses `SDOT`. Eligible SME2 paths use `SMOPA`
  on int8 or int16 operands. BF16 projections have their own kernels. [Matrix dispatch](../../runtime/native.c),
  [packing layout](../../src/quant/quant.h), [table kernels](../../runtime/tech/table.c)
- **Reuse and fusion.** Projections sharing an input can share its preparation and pool round. The runtime can
  fuse gate/up activation and prepare the down input, and keep small one-token phases on the main thread. The
  pool divides work into units, lets workers steal remaining units, and uses the next matrix phase's plan for
  weight prefetch. SME panel and fused paths have shape and token-count checks. [Pool and dispatch](../../runtime/native.c),
  [fused SME](../../runtime/tech/sme_fused.c)
- **Sequence state.** Positional KV commits pages as context grows. The runtime exposes FP16 and compressed
  formats, including KIVI and compact. Inkling's global attention uses positional KV and its sliding-window
  attention uses bounded FP16 rings, alongside separate convolution rings. Rewinding and prompt reuse respect
  the retained window and quantization-group boundaries. Eligible exact replay can keep the committed prompt
  and its first greedy token. [Context design](../en/runtime/context-and-cache.md), [cache and reuse](../../runtime/native.c)
- **Expert state.** The sidecar puts frequently used experts in a mapped prefix. Other experts fill reusable
  slots with asynchronous reads, with prefetch and eviction driven by use. `MODEL_MEMORY` charges core, KV,
  workspaces, and experts together. `MODEL_BUDGET` limits the expert tier subject to the one-token slot floor.
  `METRICS` distinguishes prefill and decode and reports resident/compressed memory, reuse, and expert cache activity.
  [Expert streaming](../../runtime/tech/moe.c), [memory and metrics](../../runtime/native.c)

## Backend eligibility and evidence

The binary requires Arm I8MM for `USDOT` (Apple M2 or later). SME is selected only when the build and host
support SME2 and a kernel's conditions are met. Full or split Metal prefill is available for eligible dense stacks
such as the tested tiny Qwen2. The lowering checks the whole layer sequence, attention shapes, and weight
formats. Qwen3 with q/k norms, MoE, and looped Inkling use the CPU driver. `MODEL_PREFILL=auto` uses the compiled
thresholds and preference, and `MODEL_PREFILL=neon` selects NEON for prefill. Decode defaults to CPU. SME and NEON
can use different activation precision, and KV formats change stored values, so these choices can affect scores.
[Capability rules](../../src/lower/lower.c), [startup checks](../../runtime/native.c)

`prefill.metal` contains the dense full-path shaders. `metal_ops.metal` and `metal_experts.metal` supply partial
offloads. `metal.m`, `metal_loop.m`, and `metal_experts.m` create pipelines, bind buffers, and manage dispatch and
synchronization. The headers define the C API and the buffer argument layouts shared with the shaders.
Eligible builds can link hybrid Metal with `MODELC_METAL_HYBRID=1`, then
select it with `MODEL_PREFILL=hybrid` and `MODEL_HYBRID_OPS`. The CPU retains state and routes unsupported work
to its kernels. [Dense shaders](../../runtime/prefill.metal), [hybrid shaders](../../runtime/metal_ops.metal),
[expert shaders](../../runtime/metal_experts.metal), [Metal host](../../runtime/metal.m), [C API](../../runtime/metal.h),
[shader arguments](../../runtime/metal_ops.h)

Compatible Inkling binaries can enable DSpark with `MODEL_MTP_DIR=DIR` and `MODEL_KV=0`. The directory supplies
the matching config, MTP weights, and original BF16 readout. The target verifies proposals before committing them.
Automatic depth uses acceptance and cost, with prompt lookup as the standard drafter when the sidecar is absent.
[Draft runtime](../../runtime/tech/mtp.c), [generation](../../runtime/native.c)

The recorded tiny M4 tests cover dense GPU and split execution, Inkling SME window attention, selected hybrid
operations, and synthetic DSpark greedy parity. In the 512-token tiny Inkling test with five hybrid operations,
CPU and hybrid medians were 35.24 and 150.83 ms with matching scores on the tested rows. Full Inkling GPU
execution, real-weight MTP performance, and a complete native quality verdict for the exploratory real build
remain open. [Hybrid measurements](../measurements/evidence.md#small-fixtures-and-targeted-comparisons),
[overall verification](../roadmap/inkling.md#ink-gate)
