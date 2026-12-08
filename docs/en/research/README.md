# Research questions and findings

**English** · [Italiano](../../it/research/README.md) · [Español VE](../../es-VE/research/README.md)

The experiments ask which savings survive a change from the original checkpoint to a smaller executable on Apple Silicon. To read a result, identify what changed, what stayed fixed, and which observation could overturn the conclusion. A local projection error, native/C agreement, held-out perplexity and wall time answer different questions. [Thesis](../thesis/README.md) · [Measurement protocol](../measurements/protocol.md) · [Detailed evidence](../../measurements/evidence.md)

## How much weight error can calibration absorb?

GPTQ uses calibration statistics to propagate the effect of rounding into coefficients that remain to be fitted. C2Si allocates widths using sensitivity estimates and validates the shipped candidate on held-out panels. The two measured dense Qwen builds passed their native English and Italian checks. The coldest quarter of experts in one Inkling layer gave comparable KL for ternary and 2-bit, with higher error for pruning.

The measured Qwen3 MoE executable nevertheless exceeded the code prefill limit. A promising layer needs a full candidate at the same packed byte budget and native checks on every served panel. [GPTQ paper](https://arxiv.org/abs/2210.17323) · [Expert options](../compiler/weights/experts.md) · [Model results](../measurements/results.md)

The structural probes answer a narrower question. `structure_measure` zeros attention-output and FFN-down projections to simulate skipping a layer, then separately zeros the weakest FFN channels by activation-weighted size. Those tests measure output divergence while the reference keeps its original shapes. `structure_ratios` compares the estimated KL per byte saved to that of giving up a bit in the current plan. [Structural probe](../../../src/analysis/sensitivity.c#L384)

Low-rank and delta probes use a local projection-error ratio, with a different denominator. The low-rank estimate budgets two FP16 factors with the bytes saved by dropping a bit and measures the residual singular-value tail. The delta probe quantizes the residual. A final storage comparison must also count the two bytes of scale per row. [Low-rank proxy](../../../src/analysis/sensitivity.c#L239) · [Delta probe](../../../src/analysis/sensitivity.c#L190) · [Report ratios](../../../src/compile.c#L341)

Weight count alone cannot tell you how much calibration is enough. An input moment from 4,096 observations has rank at most 4,096 before damping, below the 4,864 dimensions of Qwen2.5-0.5B's down input. In the recorded calibration, held-out error for that projection was 1.8–5.7 times its calibration error. [Calibration row selection](../../../src/compile.c#L36)

A routed expert can see only a fraction of the token observations, and a trained loop can contribute multiple visits to shared weights. Tokens divided by total parameters hides both effects. Fitting codes or a small correction against those observations has a different data requirement from adapting layers to a new shared structure.

The measured dense layer-sharing and factorization attempts lost at equal bytes. Evidence for a new structural rewrite would be a lowered candidate that beats the equally sized mixed-precision baseline on independent rows. [Calibration by application](../../../src/quant/calibrate.c) · [Structural results](../../measurements/evidence.md#what-did-not-transfer-to-the-runtime)

## Where does Inkling spend time on each visit?

oMLX keeps routed experts in slots across visits to the same stored layer. In its M4 Pro trial, limiting residency made a 14.8K prompt fit, but the 41-token prompt decoded more slowly at 50% residency. On an M4 Air with all Inkling Mini experts resident, streamlx cut kernel launches by 44% and measured 17.81 → 18.61 decode tok/s. Expert residency and kernel fusion can be tested independently. The C2Si comparison holds the experts selected by the router fixed when measuring residency, and evaluates precision changes against the original teacher. [Implementations, benchmarks and model variants](loop-serving.md) · [Local depth and width measurements](../../measurements/inkling-loop.json)

On the C2Si M4 with a 4 GiB cap, the three-pass model spent about 79% of measured decode time waiting for experts at a 1,024-token prompt. Fusing the convolution after the MLP with the residual addition preserved every output and history byte in 154 synthetic steps. Across eight alternating samples, median operator time was 1.396 µs for the current calls and 1.446 µs for the fused loop. These results direct the next experiment toward keeping the repeatedly selected expert weights resident. [Native counters and fusion measurements](../../measurements/inkling-loop.json)

## Which hardware benefits each phase?

On the tested dense Qwen workload CPU decode and GPU prefill each led on part of the range. On tiny Inkling, the hybrid check compares per-row scores at fixed KV formats and inspects actual Metal command counts and device time. Selected offloads agreed with the equivalent CPU path in the tested rows, while the combined path took longer once dispatch and waits were included.

A faster kernel or a matching score is evidence for one operation. An end-to-end win needs lower wall time at matched inputs and quality. Energy comparisons also need both reported channels. [Execution units](../hardware/execution-units.md) · [Hybrid check](../../../tests/check_hybrid.py) · [Energy accounting](../hardware/memory-and-energy.md)

The Core ML probes put synthetic dense operations into a Core ML program. The per-channel int8 result concerns one matrix product at 256 input positions. The format probe uses a stack of synthetic FFNs and inspects the compute plan's preferred device for its convolutions. Tested group-of-64 formats fell back to the CPU. A supported product establishes one shape and layout.

An ANE inference result would require device placement and wall time for the rest of the graph, including attention, context updates, routing and synchronization. C2Si's native runtime currently uses CPU and Metal. [Core ML format probe](../../../bench/ane/ane_formats.py#L46) · [ANE evidence](../../measurements/evidence.md#what-did-not-transfer-to-the-runtime)

## Where does the memory go as context grows?

The KIVI paper quantizes keys per channel and values per token with an asymmetric 2-bit scheme. C2Si adopts that layout distinction with its own arithmetic. `kivi_pack` uses symmetric int8 keys with one scale per channel over a complete group of 128 positions by default. Format 4 keeps the FP16 cache and adds these codes above the configured context threshold. Format 5 instead stores completed keys in int8, values in int8 per row and recent keys in an FP16 ring.

The model's separate local attention rings keep FP16. The paper's memory and throughput figures apply to its implementation. Here, format 4 can add resident bytes even if reading the codes speeds up decode. [KIVI paper](https://arxiv.org/abs/2402.02750) · [Key packer](../../../runtime/native.c#L673) · [Compact writer](../../../runtime/native.c#L714) · [Context and cache](../runtime/context-and-cache.md)

Rewinding a request can land in a partial group or outside a retained window. `restart_position` checks the legal restart boundary. The native tests compare greedy output on repeat and rewind with a fresh request across KV formats. A token mismatch under the same settings would invalidate that reuse case even if it timed faster.

At long context, compare native loss, latency and actual mapped or resident memory to FP16. Expert read bytes and virtual-memory events help identify whether RAM was displaced into reads elsewhere. [Restart code](../../../runtime/native.c#L2998) · [Native rewind test](../../../tests/test_inkling_native.c#L139) · [Memory protocol](../measurements/protocol.md)

## When does speculation save work?

Prompt lookup copies the continuation of an earlier matching suffix of token IDs. The native repeating-prompt test checks that at least one proposal is accepted and that the greedy IDs equal the drafts-off run. The DSpark fixture uses a controlled BF16 sidecar to exercise accepted and rejected proposals, two `serve` turns and missing-sidecar fallback.

Those are tests of the target's verification and state recovery. They give no throughput result for the official drafter on varied text. [Speculative decoding paper](https://arxiv.org/abs/2211.17192) · [Prompt lookup](../../../runtime/native.c#L3195) · [Prompt-lookup test](../../../tests/test_inkling_native.c#L348) · [DSpark check](../../../tests/test_dspark_schema.py#L110)

The replay tool can estimate the break-even point from verification costs and assumed acceptance. Real speed also includes proposal work, rejected suffixes and the set of expert weights a larger verification block touches.

On real-weight DSpark, first compare greedy IDs with `MODEL_DRAFT=0`, then measure accepted tokens and total decode time on nonrepeating inputs at a matched memory budget. A valid drafter can break even or lose if those costs outweigh the saved passes. [Replay and cost model](../../../tools/replay.py) · [Depth policy](../../../runtime/native.c#L3256) · [Runtime verification](../runtime/decode-and-prefill.md)

## How much repeated compilation can be avoided?

Calibration depends on the state left by earlier quantized operations. A compatible cache segment restores both the packed codes and the activation state that follows them. Tiny comparisons checked the recovered candidate, and the capped real Inkling run restored all 24 calibrated layers before performing its C search. The resumed time measures that remaining work.

A claim of cache equivalence can be checked against a cold build's payload and scores under the same inputs and options. A cold-time comparison also needs the actual teacher, sensitivity, calibration, tuning and gate work on each side. [Calibration cache](../../../src/quant/calibrate.c) · [Pipeline](../compiler/pipeline.md) · [Cold and resumed evidence](../../measurements/evidence.md#compilation-with-constrained-memory)

## How does this relate to other compilers?

MLC LLM compiles a model library for a target such as Metal. Llamafile packages inference for distribution in a single file. C2Si studies the joint effect of calibrated weight widths, a model-specific execution schedule and the execution unit on latency, energy and prediction error on Apple Silicon. The measured Ollama comparison covers the named M4 workloads. Ollama quality on the same held-out tokens remains open. [MLC LLM](https://github.com/mlc-ai/mlc-llm/blob/main/docs/compilation/compile_models.rst) · [Llamafile](https://github.com/mozilla-ai/llamafile) · [Measured workload](../measurements/results.md)

---

[Handbook](../README.md) · [Previous · Results](../measurements/results.md) · [Next · Model support](../support/matrix.md)
