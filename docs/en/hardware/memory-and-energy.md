# Memory and energy

**English** · [Italiano](../../it/hardware/memory-and-energy.md) · [Español VE](../../es-VE/hardware/memory-and-energy.md)

On Apple Silicon, CPU, GPU, and accelerators share the memory system. Packed weight size, bytes read per step, resident memory, and the configured memory budget describe different costs. Experts on disk add explicit I/O. KV and scratch allocations grow or shrink with the request. The runtime budgets those allocations through `MODEL_MEMORY`. `METRICS` reports RSS and compressed bytes along with the configured allowance. [Memory accounting](../../../runtime/native.c), [cache layout](../runtime/context-and-cache.md)

## What the counters cover

- `MODEL_PROFILE=1` adds timing and process VM counters. On XNU the major-fault field used here counts page-ins, and minor faults are reported separately. Explicit expert reads have their own counters. Resident/compressed memory, faults, and bytes read from the sidecar answer different questions. [Metrics implementation](../../../runtime/native.c)
- Benchmark process energy comes from `ri_energy_nj`. GPU energy comes from IOReport's system-wide GPU channel when available. Divide the measured joules by the tokens in the corresponding phase to get energy per token. This accounting covers the reported process and GPU channels. Wall-plug and component-specific energy require their own measurements. [Benchmark accounting](../../../src/eval/bench.c), [energy tool](../../../tools/energy.c)

## One measured comparison

These are historical results for a Qwen2.5-0.5B build on a base M4. Energy includes the reported process and GPU channels.

| Workload | Path | Tokens/s | mJ/token |
| --- | --- | ---: | ---: |
| Decode | NEON | 235 | 56.7 |
| Decode | Metal | 128 | 64.9 |
| 512-token prefill | SME | 2,460 | 3.26 |
| 512-token prefill | Metal | 3,350 | 4.4–4.9 |

The faster prefill path in this test used more energy per token. The result changes with the workload, backend, and system load. For a local memory probe, use a fixed `tokens.txt` of `COUNT ID ...` with enough tokens for both phases, then inspect `METRICS`.

```sh
MODEL_MEMORY=2G MODEL_PROFILE=1 "$BIN" bench 32 < tokens.txt
```

The 2 GiB allowance is an example for binaries that fit it. Report fresh and reused prompts, the exact memory cap, and which energy channels were available when comparing runs. [Measured M4 results](../../measurements/evidence.md), [profiling](../../../runtime/native.c)
