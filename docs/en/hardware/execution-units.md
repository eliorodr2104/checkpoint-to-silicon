# Execution units

**English** · [Italiano](../../it/hardware/execution-units.md) · [Español VE](../../es-VE/hardware/execution-units.md)

The compiled binary requires Arm I8MM for its quantized `USDOT` path. It selects among built-in CPU and Metal paths using the operations and layouts in the generated schedule, host capabilities, and request shape. `"$BIN" info` reports the binary's capabilities. [Startup and dispatch](../../../runtime/native.c), [GPU eligibility](../../../src/lower/lower.c)

| Unit | Role in C2Si |
| --- | --- |
| CPU and NEON | Packed matrix products, decode, short prefill, and operations that manage state. Performance and efficiency cores participate through the worker pool. |
| SME2 | Matrix and attention kernels on supported builds and hardware. Multi-token work can reuse operands across lanes. Tile shape, precision, and conversion cost determine eligibility and benefit. |
| GPU and Metal | Full-layer and CPU/GPU split prefill for eligible dense schedules. Other eligible builds can opt into hybrid prefill for selected operations, with CPU-owned state. |
| Apple Neural Engine (ANE) | Core ML experiments under `bench/ane`. The compiled runtime currently dispatches to CPU and Metal. |

[CPU and SME kernels](../../../runtime/tech/sme_fused.c), [Metal host](../../../runtime/metal.m), [ANE experiment](../../../bench/ane/ane_formats.py)

In the recorded M4 tests, tiny Qwen2 exercised full and split Metal prefill. Tiny Inkling exercised selected hybrid operations. With five offloads enabled at 512 tokens, the measured medians were **35.24 ms on CPU** and **150.83 ms in hybrid mode**, with matching scores on the tested rows. This run includes host dispatch and synchronization. A real-size Inkling comparison is still open. [Hybrid results](../../measurements/evidence.md)

The ANE audit measured 11.8 TFLOP/s equivalent for a single Core ML matrix product at 256 tokens with per-channel int8 weights. The tested group-of-64 formats fell back to CPU. This is a feasibility probe of weight layouts. End-to-end decode, attention, and MoE were outside its measured workload. [ANE measurements](../../measurements/evidence.md), [FFN benchmark source](../../../bench/ane/ane_ffn.py)
