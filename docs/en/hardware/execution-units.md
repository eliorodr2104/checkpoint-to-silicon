# Execution units

**English** · [Italiano](../../it/hardware/execution-units.md) · [Español VE](../../es-VE/hardware/execution-units.md)

The compiled binary uses Arm I8MM for its quantized `USDOT` path. The model's schedule carries the dimensions, operations and packed layouts needed by the runtime. Dispatch uses that information together with the host's capabilities and the current request. `"$BIN" info` reports the binary's capabilities and baked tuning settings. [Generated schedule](../../../src/lower/lower.c) · [Startup and dispatch](../../../runtime/native.c)

| Unit | Role in C2Si |
|---|---|
| CPU and NEON | Packed matrix products, decode, short prefill and state management. The worker pool can use both performance and efficiency cores. |
| SME2 | Matrix and attention kernels on compatible builds and hosts. Multi-token work reuses operands. Tile shape, precision and operand conversion affect the crossover with NEON. |
| GPU and Metal | Full-layer or CPU/GPU split prefill on eligible dense schedules. Eligible looped builds can opt into selected GPU operations with CPU-owned state. CPU decode is the default. |
| Apple Neural Engine (ANE) | Core ML feasibility experiments in `bench/ane`. The shipped runtime dispatches to CPU and Metal. |

[CPU and SME kernels](../../../runtime/tech/sme_fused.c) · [Metal host](../../../runtime/metal.m) · [ANE layouts](../../../bench/ane/ane_formats.py)

## From target profile to request dispatch

1. **Profile the target.** `--target host` calls `target_probe`. It reads CPU features, core counts, cache and page geometry, memory and GPU information. Short microbenchmarks measure integer dots, SME throughput where available, and memory bandwidth. The SSD experiment belongs to the standalone `probe` command and can be disabled with `--ssd off`. Named targets and saved JSON profiles supply capabilities without a host benchmark. [Target code](../../../src/target/target.c)
2. **Measure on the model.** Host compilation links an initial executable, then exercises it on fixed token sequences. The tuner compares thread and pool choices, eligible KV layouts, SME shapes and precisions, and prefill paths. It uses latency, energy and, where numerics change, quality checks. It writes the resulting thresholds and knobs into the schedule before the final link. Named or saved targets use built-in tuning defaults. [Compiler link flow](../../../src/compile.c) · [Host tuner](../../../src/lower/tune.c)
3. **Choose per request.** `MODEL_PREFILL=auto` uses speed or energy thresholds according to `MODEL_PREFER=speed|eco`. One-shot and persistent serving can have different GPU thresholds because startup and weight mapping have different costs. The runtime checks hardware, schedule and KV eligibility and considers the block length. `MODEL_PREFILL=neon` fixes the CPU vector path for a comparison. `MODEL_PREFILL=cpu` permits SME on eligible work. Hybrid is an explicit mode on binaries built with hybrid support. [Runtime phases](../runtime/decode-and-prefill.md) · [Dispatch source](../../../runtime/native.c)

## What the hardware tests cover

The recorded tiny Qwen2 test exercised full and split Metal prefill. Tiny Inkling exercised selected hybrid operations. With five GPU operation groups enabled at 512 tokens, medians were **35.24 ms on CPU** and **150.83 ms hybrid**, with matching scores on the tested rows. End-to-end time includes dispatch and synchronization. A real-size Inkling comparison is still open. [Hybrid test](../../../tests/check_hybrid.py) · [Measured results](../measurements/results.md)

The ANE audit measured 11.8 equivalent TFLOP/s for one Core ML matrix product at 256 tokens with per-channel int8 weights. The tested group-of-64 layouts fell back to CPU. This probe covers a single operator and layout. Decode, attention and MoE require separate end-to-end measurements. [ANE measurements](../../measurements/evidence.md#what-did-not-transfer-to-the-runtime) · [FFN benchmark source](../../../bench/ane/ane_ffn.py)

See the [thesis](../thesis/README.md), [assembly and C](assembly-and-c.md) and [memory and energy](memory-and-energy.md).

---

[Handbook](../README.md) · [Previous · Context and cache](../runtime/context-and-cache.md) · [Next · Assembly and C](assembly-and-c.md)
