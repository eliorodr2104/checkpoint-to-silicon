# A compiler for one model and one machine

**English** · [Italiano](../../it/thesis/README.md) · [Español VE](../../es-VE/thesis/README.md)

## Thesis

For single-stream language-model inference on Apple Silicon, the compiler can make the CPU competitive in generation by reducing the weight traffic while meeting a measured quality limit. Prefill and decode exercise the same model at different shapes. Backend choice belongs to the workload and the checkpoint. An evaluation of this claim has to cover the shipped bytes, latency by phase, prediction error, energy and the cost of producing the binary.

## Why specialization can help

A dense decoder reads much of its weight payload to produce one token. The amount transferred divided by the sustained bandwidth gives the transfer time for those bytes. The time for a complete token also includes attention, synchronization and small operations. In prefill, a block of prompt tokens uses each matrix together, spreading the cost of reading it across positions. SME and Metal can then benefit from matrix throughput, subject to operand preparation and synchronization costs. In a routed model, what the runtime reads depends on the token, which experts are resident and how often the schedule visits them. A trained loop keeps one copy of a matrix while performing a product on every visit. [Runtime phases](../runtime/decode-and-prefill.md) · [Hardware dispatch](../hardware/execution-units.md) · [Context and residency](../runtime/context-and-cache.md)

The compiler exploits these differences in two places. Calibration spends more bits where weight error matters to predictions. Lowering records the operation order, layouts and dimensions so the shared kernels can work directly with the selected formats. Packed coefficients and generated instructions have different roles. The result can lose accuracy, so the quality comparison uses the checkpoint on held-out tokens. Native/C agreement separately checks that the binary implements the candidate. [Compiler pipeline](../compiler/pipeline.md) · [Weight transformations](../compiler/weights/mixed-precision.md) · [Quality protocol](../measurements/protocol.md)

## What the evidence supports

In the M4 comparison with Qwen2.5-0.5B, the CPU path decoded faster than the tested Ollama GPU configuration with drafts disabled. Ollama led prefill at 512 tokens. In the energy comparison between our backends, SME used less energy per prompt token than Metal at that length. The 1.5B dense build also passed its native English and Italian quality checks. These results establish a useful operating point on the tested machine. A quality-matched comparison with Ollama across both model sizes remains open. [Measured results](../measurements/results.md) · [Energy accounting](../hardware/memory-and-energy.md)

The real MoE results narrow the claim. Qwen3-30B-A3B passed all five decode panels in the recorded build and missed the code prefill limit. Inkling shows that total size and working set can diverge, and that loop visits can make a compact model expensive per token. Its recorded native sample and its C candidate evaluation cover different parts of qualification. A model can fit the storage target and still miss a panel or need more time for expert I/O. [Model evidence](../measurements/results.md) · [Expert allocation](../compiler/weights/experts.md) · [Support limits](../support/matrix.md)

## Chapters

1. [Compiler and formats](../compiler/pipeline.md) follows the checkpoint through reference measurement, fitting and linking. [Mixed precision](../compiler/weights/mixed-precision.md) and [experts](../compiler/weights/experts.md) explain what changes in the operands.
2. [Runtime phases](../runtime/decode-and-prefill.md), [cache](../runtime/context-and-cache.md), [execution units](../hardware/execution-units.md) and [assembly and C](../hardware/assembly-and-c.md) connect the generated plan to the operations that run.
3. [Memory and energy](../hardware/memory-and-energy.md), [protocol](../measurements/protocol.md) and [results](../measurements/results.md) define and report the measurements. [Research findings](../research/README.md) records where the tested methods reach their limits.
