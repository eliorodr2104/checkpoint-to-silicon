# Measuring a compiled model

**English** · [Italiano](../../it/measurements/protocol.md) · [Español VE](../../es-VE/measurements/protocol.md)

[Certifying a compiled model](certification.md)

Imagine a compiled model produces a worse score than its checkpoint. Is the damage in the stored coefficients, the generated implementation, or the test inputs? The comparisons below hold one part fixed at a time so that each difference has a useful interpretation.

## Trace the three paths

```mermaid
flowchart TD
    W["Published checkpoint"] --> R["Reference on fixed token IDs"]
    W --> C["Fitted numerical candidate in C"]
    C --> B["Linked native executable"]
    C --> F["Same search rows: native/C fidelity"]
    B --> F
    R --> Q["Reserved prefill and decode: quality loss"]
    B --> Q
```

## Set up the comparison

State the hypothesis and the baseline before measuring. A quantizer comparison fixes checkpoint, calibration and evaluation inputs, effective vocabulary, and a size or quality target. A kernel comparison fixes the payload, token sequences, and output mode. An engine comparison also records each engine's weight format and quality on the same tokens. Capture the build revision, host, toolchain, exact flags, thread limits, background load and memory allowance. Label the checkpoint scale and identify synthetic inputs.

Use paired runs with the same prompts, output limits and cache state. Record warm-up separately. For timing and energy, alternating A–B–B–A helps balance drift. Give repetition count, units and dispersion or range with the reported summary. Keep failed attempts and inconvenient workloads in the record. [Thesis](../thesis/README.md) · [Runtime benchmarks](../../../src/eval/bench.c)

## Measure quality and implementation fidelity

Mean next-token negative log-likelihood (NLL) is measured in nats on the same target tokens. Perplexity is `exp(mean NLL)`. A relative change is `100 × (exp(NLL_candidate − NLL_reference) − 1)`. The ordinary +5% perplexity limit is about +0.04879 nat/token. Report each served language and task panel. KL summarizes how probabilities move. In these panels it uses the teacher's top tokens and a single bin for the remaining mass. Top-1 agreement records how often the argmax stays the same.

| Stage | Reference and observed outcome |
|---|---|
| Sensitivity | Compare a local change with the checkpoint on fixed inputs. Report the changed matrix, layer or experts and the resulting error. |
| C search | Score the quantized C candidate on the three search panels. The normal MoE search uses five groups (English, Italian, code, math and reasoning), each with six 512-token rows in each of three splits, for 90 rows and 45,990 predictions. The search informs format choices. |
| Native/C agreement | Score the same search tokens with the final linked executable. Report the maximum absolute mean-NLL gap across the evaluated groups, against 0.025 nat/token. Retain the C result even if the native check fails. |
| Full native gate | Compare the executable directly with the source on reserved texts. The ordinary gate uses 64 prefill rows and 16 stepwise decode rows of 512 tokens per evaluated group. Report each side separately with its paired row differences and uncertainty. |
| Reduced check | Report exactly which native rows ran, why the full gate was deferred and which criteria are still open. One 512-token row for each of the five MoE groups gives 2,555 predictions per side. |

The full gate is sensitive to the input split, vocabulary mask, prefill path and decode settings. Record all four and keep the raw report. The format-sensitivity and native/C thresholds answer different questions from checkpoint quality after linking. [Evaluation code](../../../src/eval/eval.c) · [Gate regression](../../../tests/test_gate.c) · [Reduced checks](../../roadmap/compiler.md#cmp-sample)

To preserve the original checkpoint’s answers for a full gate, run `c2si gate-teacher MODEL_DIR OUT --gate-rows DIR --memory 4`. The output contains ordered token IDs, next-token loss sums and prediction counts for each row and top-16 log probabilities for each evaluated domain. Record its SHA-256 alongside the checkpoint identity. Keep the artifact with the evaluation data because it contains the held-out token IDs. This command measures the original reference. For a candidate compiled with gate provenance, run `c2si gate --teacher TEACHER_SHA:/absolute/path BINARY --candidate-report REPORT_SHA:/absolute/path`. Substitute the two SHA-256 digests recorded when the files were produced. The evaluator checks the executable, sidecars and logit mask against the report, then scores all 64 prefill rows and their first 16 in tokenwise decode per domain. It stages private clones on the same APFS volume as the binary. Earlier reports need the ordinary gate with the original checkpoint.

## Measure work and energy by phase

| Workload | Record |
|---|---|
| Fresh prefill | Supplied, reused and newly computed prompt tokens, backend and wall time. State whether loading, mapping or pipeline creation is included. Divide newly computed tokens by elapsed prefill time. |
| Teacher-forced decode | Prompt length, supplied continuation, per-step or block execution and actual predicted token count. `bench` exercises a supplied continuation. |
| Free generation | Output tokens, wall time after the prompt, greedy or sampling settings, stopping condition, and draft proposals and acceptance. A different continuation can change work and expert routing. |
| Resident serving | Fixed request sequence, reuse state, cache occupancy, expert slot and prefix budgets, read bytes and rounds, and cold-start time where relevant. |

Measure energy over the same work interval as throughput. Report joules and mJ per token with the denominator for that phase. Record availability of process energy (`ri_energy_nj`), IOReport GPU energy and separate system measurements. GPU channels include activity elsewhere on the device. Keep CPU-only figures separate from CPU-plus-GPU or system-wide figures. [Runtime phases](../runtime/decode-and-prefill.md) · [Memory and energy counters](../hardware/memory-and-energy.md)

## Record disk, memory and compilation time

Record source checkpoint bytes, lowered core payload, linked executable, expert sidecar and total shipped bytes. Use decimal MB/GB for file sizes and binary MiB/GiB for memory. For memory, record the configured limit, the group of processes and sampling interval, observed RSS and physical footprint peaks, and whether the guard stopped the measurement. Track KV, expert residency and scratch separately where available. Mapped bytes and temporary disk workspace deserve their own totals. [Context and residency](../runtime/context-and-cache.md)

For compile comparisons, report the time from the same entry point, then break it into reference, sensitivity, calibration, C search, lowering, link, tune and native validation where available. List every reused cache, including calibrated layers and whether the gate teacher was already present.

Compare payload digests, the native results and the executable digest where linking conditions allow it. A resumed run measures the remaining stages under its particular cache and memory state. [Compiler pipeline](../compiler/pipeline.md) · [Cache protocol](../../roadmap/compiler.md#cmp-cache) · [Measured results](results.md)

---

[Handbook](../README.md) · [Previous · Memory and energy](../hardware/memory-and-energy.md) · [Next · Results](results.md)
