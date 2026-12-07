# Research questions and findings

**English** · [Italiano](../../it/research/README.md) · [Español VE](../../es-VE/research/README.md)

These studies use a common test of the compiler's trade-offs. Match the input sequence and quality policy, then identify the stage and hardware being measured. The results chapter gives the recorded numbers and scopes. Public papers explain method choices, and project measurements establish the behavior on this implementation. [Measurement protocol](../measurements/protocol.md) · [Measured results](../measurements/results.md) · [Detailed evidence](../../measurements/evidence.md)

## How much weight error can calibration absorb?

GPTQ uses calibration statistics to propagate the effect of rounding into coefficients that remain to be fitted. C2Si pairs it with an allocation across widths and checks native prefill and decode against the original checkpoint. The two measured dense Qwen builds passed their native English and Italian checks. More aggressive expert options need finer evidence. A single-layer Inkling probe made ternary competitive with 2-bit for the coldest experts, while pruning increased the local error. At full-model scale the measured Qwen3 MoE build missed the code prefill limit. Strong cross-layer sharing and FP16 factors also reduced bytes at a substantial perplexity cost on the tested dense model. [GPTQ paper](https://arxiv.org/abs/2210.17323) · [Expert options](../compiler/weights/experts.md) · [Measured results](../measurements/results.md) · [Detailed evidence](../../measurements/evidence.md)

## Which hardware benefits each phase?

In the measured dense Qwen comparison, CPU decode and GPU prefill each led on part of the workload. On tiny Inkling, selected Metal offloads matched the scores of the equivalent CPU path in the tested rows, but dispatch and synchronization made the combined path slower. The separate Core ML probe ran per-channel int8 on ANE and fell back to the CPU for tested group-of-64 formats. These probes establish which operations ran. The full-model comparison also needs the cost of data movement and the energy from both reported channels. [Execution units](../hardware/execution-units.md) · [Energy](../hardware/memory-and-energy.md) · [Hybrid integration check](../../../tests/check_hybrid.py) · [ANE probe](../../../bench/ane/ane_formats.py)

## Where does the memory go as context grows?

The KIVI paper motivates different layouts for quantized keys and values. C2Si uses grouped int8 keys in its positional cache formats and separate FP16 windows for local attention. The restart tests exercise another cost of compression. Compact-group boundaries and overwritten windows constrain where the runtime can restart, and requesting a repeated prompt can reuse work only while the matching state is valid. For MoE, context competes with the expert working set for RAM, so expert read bytes and virtual-memory counters describe different sources of latency. [KIVI paper](https://arxiv.org/abs/2402.02750) · [Context and reuse](../runtime/context-and-cache.md) · [Native checks](../../../tests/features.sh)

## When does speculation save work?

Speculative decoding verifies several proposed tokens with the target. For prompt lookup, repeated text provides proposals without another checkpoint. In a real MoE workload, verifying a longer proposal can touch more experts and change the balance between compute and reads. Tiny DSpark tests cover acceptance, rejection and fallback with synthetic weights. Acceptance and net end-to-end speed with real draft weights and nonrepeating inputs remain open. [Speculative decoding paper](https://arxiv.org/abs/2211.17192) · [Runtime verification](../runtime/decode-and-prefill.md) · [Native Inkling test](../../../tests/test_inkling_native.c)

## How much repeated compilation can be avoided?

Calibration depends on the outputs of previously fitted operations. Compatible cached segments restore both packed codes and the activation state that follows them. This preserves the candidate across a resume, as the tiny cache tests check, and all 24 calibrated Inkling layers were recovered on the real capped build. A cold build still pays for the reference, sensitivity, calibration and native work it needs. Report completion and quality for each measured stage. [Compiler pipeline](../compiler/pipeline.md) · [Calibration cache](../../../src/quant/calibrate.c) · [Detailed evidence](../../measurements/evidence.md)

## How does this relate to other compilers?

MLC LLM compiles a model library for a target such as Metal. Llamafile packages inference for distribution in a single file. C2Si asks a narrower experimental question on Apple Silicon: how do calibrated weight widths, a model-specific execution schedule and the choice of execution unit jointly change latency, energy and prediction error? The numerical comparison in this repository uses Ollama on the named M4 workloads. [MLC LLM](https://github.com/mlc-ai/mlc-llm/blob/main/docs/compilation/compile_models.rst) · [llamafile](https://github.com/mozilla-ai/llamafile)
