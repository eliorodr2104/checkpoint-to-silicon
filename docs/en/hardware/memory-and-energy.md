# Memory and energy

**English** · [Italiano](../../it/hardware/memory-and-energy.md) · [Español VE](../../es-VE/hardware/memory-and-energy.md)

Apple Silicon shares the memory system among CPU, GPU and accelerators. Stored weights, bytes read per step, resident pages and the configured allowance measure different costs. KV and scratch grow with the request. Routed weights also generate explicit file reads. [Runtime phases](../runtime/decode-and-prefill.md) · [Context and cache](../runtime/context-and-cache.md)

## Four budgets in different parts of the pipeline

| Setting | Accounting |
|---|---|
| Compiler `--budget` | Weight payload in bytes. For a routed model, this includes core weights and the expert file. The compiler checks it after lowering. Record linked executable bytes separately. |
| Compiler `--memory` | Compiler working allowance in GiB. Calibration and reference scoring can use file-backed scratch. Before native work, the compiler subtracts its footprint and leaves room for request buffers. Tuning may divide the remainder between live candidates. |
| Runtime `MODEL_MEMORY` | Joint allowance for model image, fixed state, workspace, KV and experts. A bare number is GiB. With an explicit cap, the runtime accounts for active allocations and can reduce expert residency as KV grows. |
| Runtime `MODEL_BUDGET` | Expert-only allowance. A bare number is bytes. It governs the mapped prefix plus slots, within the remaining joint allowance when both settings apply. The chosen router path still requires its minimum usable slots. |

[Compiler budget check](../../../src/compile.c) · [Native child allowance](../../../src/eval/bench.c) · [Runtime accounting](../../../runtime/native.c)

## Inspect residency and I/O

`METRICS` gives current RSS, compressed bytes and physical footprint, process peak RSS, KV capacity and the configured allowance. RSS includes resident file-backed pages. Footprint is macOS task accounting. The 4 GiB Inkling run used an external group guard on both measures because compiler memory policy and per-process residency can diverge. Report the measured metric, sampling interval and whether a guard stopped the run. [Measured compilation](../../measurements/evidence.md#compilation-with-constrained-memory) · [Runtime metrics](../../../runtime/native.c)

The expert file starts with a mapped hot prefix. The runtime reads the remainder on demand with `pread` and `F_NOCACHE` into aligned slots. Record prefix and slot hits, misses, rounds, explicit bytes and read time separately for prefill and decode.

The file cache can still serve requests. A byte count from this path is an explicit I/O count. VM page-ins and minor faults are separate counters. `MODEL_PROFILE=1` adds phase and process VM data. [Expert storage](../compiler/weights/experts.md) · [Tier and profile implementation](../../../runtime/native.c)

## Compare energy over matched work

The benchmark samples the inference PID's `ri_energy_nj` at request boundaries. This process figure covers CPU and SME activity. When requested and available, IOReport supplies the energy delta from the whole device's GPU channel, with a settling interval. Report both channels individually. `tools/energy.c` can also sample system CPU, GPU, ANE and DRAM channels. Simultaneous work affects system counters, and some channels can be stale. The tool reports channel availability and whether certain counters updated. [Benchmark accounting](../../../src/eval/bench.c) · [Energy tool](../../../tools/energy.c)

Match input and output token counts, prompt reuse, backend, warm-up, and background load. Average watts are joules divided by elapsed seconds. Energy efficiency uses joules divided by tokens in the measured phase. The compiler's decode benchmark subtracts a prefill-only request using the same prompt and divides by teacher-forced decode steps. The historical **38.8 mJ/token** for Metal decode came from the CPU-side process counter. Compare it only as a CPU-side number. [Measurement protocol](../measurements/protocol.md) · [Resident measurements](../../measurements/evidence.md#resident-prefill-and-ollama)

## One measured comparison

The following historical Qwen2.5-0.5B comparison on a base M4 includes the reported process and GPU channels. At 512 tokens, the faster prefill path used more energy per token. [Measured results](../measurements/results.md)

| Workload | Path | Tokens/s | mJ/token |
|---|---|---:|---:|
| Decode | NEON | 235 | 56.7 |
| Decode | Metal | 128 | 64.9 |
| 512-token prefill | SME | 2,460 | 3.26 |
| 512-token prefill | Metal | 3,350 | 4.4–4.9 |

For a local memory probe, use a fixed `tokens.txt` line in `COUNT ID ...` format with enough tokens for both phases and inspect `METRICS`. The 2 GiB allowance is an example for binaries that fit it.

```sh
MODEL_MEMORY=2G MODEL_PROFILE=1 "$BIN" bench 32 < tokens.txt
```

[Thesis](../thesis/README.md) · [Execution units](execution-units.md) · [Detailed evidence](../../measurements/evidence.md)

---

[Handbook](../README.md) · [Previous · Assembly and C](assembly-and-c.md) · [Next · Measurement protocol](../measurements/protocol.md)
