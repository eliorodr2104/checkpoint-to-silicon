# Measured results on Apple M4

**English** · [Italiano](../../it/measurements/results.md) · [Español VE](../../es-VE/measurements/results.md)

The experiments use a base Apple M4 with 16 GB of unified memory. Each result names the checkpoint, workload and output measured. Historical builds and small fixtures establish different parts of the thesis. [Thesis](../thesis/README.md) · [Measurement protocol](protocol.md) · [Evidence record](../../measurements/evidence.md)

## Can the compiler compress and run two dense checkpoints?

The two historical Qwen2.5 end-to-end runs targeted a 70% reduction from the FP16 weight baseline. Both met the +5% native perplexity target on the tested English and Italian text. Prefill used 512-token inputs. The build column includes the compiler's work for each run. [Dense evidence](../../measurements/evidence.md#dense-models) · [Compiler pipeline](../compiler/pipeline.md)

| Model | Weight payload | Native ΔPPL EN / IT | Prefill | Decode | Build |
|---|---:|---|---:|---:|---:|
| Qwen2.5-0.5B-Instruct | 296 MB | +3.26% / +3.72% | 2,691 tok/s | 259 tok/s | 24 min |
| Qwen2.5-1.5B-Instruct | 926 MB | +1.24% / +2.85% | 555 tok/s | 98 tok/s | 83 min |

The 0.5B run's C candidate had +3.28% EN and +3.19% IT. The reported native/C NLL gap was 0.0052 nat/token. Agreement with the C candidate measures implementation fidelity. The native perplexity column measures degradation against the checkpoint. The two build times cover different checkpoints and are individual observations.

<a id="comparison-with-ollama-on-qwen25-05b"></a>

## Where did the CPU and GPU trade places?

A separate resident 0.5B lab run compared a 296 MB q70 payload with Ollama's 397 MB Q4_K_M under variable load. The q70 CPU decode path reached 185–230 tok/s with drafting disabled, against about 168–172 for Ollama GPU. q70 Metal decode reached 138 tok/s. Greedy drafting on eight prompts reached 280 tok/s in a separate workload. Token rates from drafting depend on acceptance and the output sequence. [Resident comparison](../../measurements/evidence.md#resident-prefill-and-ollama) · [Comparison harness](../../../tools/bench_compare.py)

| Prompt tokens | q70 SME prefill, tok/s | q70 Metal prefill, tok/s | Ollama GPU prefill, tok/s | q70 SME / Metal / NEON, mJ/prompt token |
|---:|---:|---:|---:|---|
| 128 | 2,312 | 2,026 | 2,125 | 2.6 / 3.1 / 12.2 |
| 512 | 2,617 | 2,862 | 3,104 | 2.7 / 4.5 / 15.2 |
| 1,024 | 2,510 | 2,953 | 3,204 | 3.0 / 4.9 / 18.2 |

SME led at 128 tokens. Ollama GPU led at 512 and 1,024. The energy columns cover q70 process plus GPU energy only. In this campaign q70's native perplexity rose by +4.13% EN and +4.23% IT. Ollama's matched quality on the same tokens remains unmeasured. [Energy counters](../hardware/memory-and-energy.md)

<a id="partial-moe-results"></a>

## How do expert residency and learned loops change the result?

The 12.61 GB mixed-width Qwen3-30B-A3B tested at a 6 GiB expert allowance, before host tuning, gave 147–186 tok/s of English prefill at 1,024 tokens and 29.0–29.7 tok/s in teacher-forced English decode. All five native decode panels passed. Code prefill reached +5.23% PPL against a +5% limit. The limit covers both modes for qualification. [Routed-model evidence](../../measurements/evidence.md#routed-weights-and-trained-loops)

A separate all-4-bit Qwen3-30B-A3B run (15.50 GB experts plus an 846.6 MB executable) varied the expert allowance in the order 6/8/10/10/8/6 GiB while the system load varied from 5 to 9.6. On a 1,024-token prompt followed by 256 supplied tokens, English decode went from 20.1–20.2 tok/s at 6 GiB to 29.3–33.1 at 8 GiB, then fell to 10.6–13.4 at 10 GiB.

The last budget gave 99.4% expert hits, yet mapped pages were under pressure. Expert allowance excludes the executable and KV. [Expert storage and residency](../compiler/weights/experts.md) · [Context and cache](../runtime/context-and-cache.md)

Inkling 2 Mini showed the cost of 48 applications from 24 stored layers. The 13.99 GB uniform 4-bit build measured 21.5–27.4 tok/s at 1,024-token prefill and 5.96 EN / 6.69 IT tok/s in greedy decode without drafts, with a 6 GiB expert allowance and concurrent load. Native/C agreement of +0.0055 nat/token covered eight 128-prediction EN/IT rows.

The historical 10.90 GB mixed-precision build used a 26-token prompt and 127 freely generated greedy tokens, drafts disabled, `MODEL_MEMORY=8`. It reached 14.5 tok/s, with 49.3 ms of worker phases and 19.4 ms of serial work per token. The uniform and historical mixed measurements differ in prompt, memory settings and load. The 10.91 GB retained executable has a separate held-out result. [Full gate](../../measurements/evidence.md#full-held-out-inkling-gate) · [Profile counters](../../../runtime/native.c)

## Real Inkling compilation under a 4 GiB cap

This campaign used four compiler workers, one BLAS thread, 12,800 calibration tokens and a 10.9 billion byte weight budget. The teacher used the decoded published checkpoint. It took 1 h 32 min 20 s for 320 gate rows and 34 min 28 s for 90 search rows. The sensitivity table was reused.

The RSS guard stopped two attempts around 4,000 MiB. The first preserved 20 of 24 calibrated layers, and the second preserved all 24. [Compilation evidence](../../measurements/evidence.md#compilation-with-constrained-memory) · [Resumption criteria](../../roadmap/compiler.md#cmp-memory)

The resumed run loaded all 24 layers in 162.74 s, scored the 90 candidate-C rows in 26 min 44 s at up to 1.80 GiB RSS, lowered in 31.91 s and made its initial link in 10.3 s. Lowered core and expert weights totalled 10,899,679,488 bytes. The initial executable plus experts totalled 10,907,837,344 bytes. The times describe the resumed stages. The sizes distinguish the weight budget from distribution size.

| Search, 9,198 predictions per group | EN | IT | Code | Math | Reasoning |
|---|---:|---:|---:|---:|---:|
| Checkpoint NLL, nat/token | 2.168016 | 2.383075 | 1.028545 | 1.051392 | 1.547802 |
| Candidate-C NLL, nat/token | 2.193731 | 2.422514 | 1.082381 | 1.065706 | 1.544760 |
| ΔPPL | +2.605% | +4.023% | +5.531% | +1.442% | −0.304% |
| KL (reference top 16 + pooled remainder), nat/token | 0.030510 | 0.044794 | 0.045970 | 0.016482 | 0.015006 |

Code exceeds +5% on C search. The table covers the candidate before native validation. The separate native record tracks agreement with C and the scope of any checkpoint comparison. [Native validation](../../roadmap/inkling.md#ink-gate)

The final native search gave +5.46% perplexity on code and a maximum difference from the C scorer of 0.0016 nat/token. On five held-out rows the maximum increase across domains was +3.133% in prefill and +3.001% in decode. A separate 3 GiB greedy chat took 2.659 s to the first token and then generated 31 further tokens at 4.64 tok/s. All 32 tokens were spent in reasoning. The request produced no visible answer. [Results by domain and measurement conditions](../../measurements/evidence.md#native-scores-and-free-generation-under-the-memory-cap)

## How did the retained Inkling executable score on held-out text?

The original 10.91 GB executable passed all five domains in both modes. Prefill evaluated 64 rows per domain. Stepwise teacher-forced decode evaluated the first 16 of those exact rows. Each row contributes 511 predictions. There were 204,400 evaluations across 163,520 distinct scored positions. Peak sampled group RSS was 7.14 GiB with the 8 GiB guard. The relink has separate runtime measurements. [Protocol and artifact identity](../../measurements/evidence.md#full-held-out-inkling-gate)

| Perplexity change against the checkpoint | EN | IT | Code | Math | Reasoning |
|---|---:|---:|---:|---:|---:|
| Prefill | +1.432% | +3.916% | +4.285% | +0.620% | −0.319% |
| Decode | +0.552% | +3.796% | +4.600% | +0.849% | −0.577% |

The pass rule uses the +5% limit on the point estimates. The one-sided 95% upper bounds for code were +5.043% in prefill and +6.978% in decode. On the same first 16 code rows, prefill was +4.383% against the checkpoint and decode was +4.600%. The perplexity increase from prefill to decode on those inputs was +0.207%. [Per-row data](../../measurements/inkling-gate.json)

## What happened when Inkling ran in llama.cpp at 8 GiB?

On an Apple M4, C2Si and llama.cpp with the Omko IQ2_XXS GGUF each processed the same 64 Wiki input IDs and emitted 32 greedy tokens in one completed CPU arm apiece. The generated IDs differed. The first token arrived in 1.62 s and 5.23 s respectively. The remaining 31 tokens took 1.74 s and 2.44 s. A second llama.cpp load crossed the memory cap at 8,206.9 MiB of sampled process-tree RSS, so the guard stopped it and the code prompt was skipped. The run did not complete an ABBA block. The two quantizations have no matched quality result. [Timing, memory and energy receipts](../../measurements/evidence.md#inkling-external-memory-stop)

## Could Ollama serve the same Inkling prompt within the memory budget?

Ollama 0.40.21 registered the 10.15 GB Omko IQ2_XXS GGUF in an isolated store on a 16 GiB Apple M4. A real request to `/api/generate` started its bundled runner. The planned timed request had 64 input tokens and 32 output tokens in a 2,048-token context. All three attempts stopped during initialization, before the first returned token.

| CPU configuration | Outcome | Peak group RSS / footprint |
|---|---|---:|
| Default weight repacking | macOS reported memory pressure while loading. The runner requested a 5,003 MiB CPU repack buffer. | 7.73 / 4.32 GiB |
| Repacking disabled, batch 64 | Model tensors loaded. Context creation returned HTTP 500 while initializing Metal, even with zero GPU layers. | 7.46 / 0.37 GiB |
| Repacking disabled, batch 64, device explicitly set to none and KV offload disabled | The group crossed the 7.5 GiB early RSS stop during memory mapping. The outer limit was 8 GiB. | 7.53 / 0.36 GiB |

No additional swapouts were observed. macOS returned to normal pressure and the dedicated processes exited. The successful registration establishes that Ollama recognizes the architecture. Throughput, energy and output quality require a completed request. Separate earlier C2Si runs at 6 GiB processed the planned Wiki prompt at 25.87 tok/s in prefill and 11.43 tok/s in decode, and the code prompt at 21.61 and 7.97 tok/s. The two native measurements per prompt used 31 decode steps after the first token. [Startup traces and native reference timings](../../measurements/inkling-ollama-comparison.json)

## What did the smaller tests establish?

- **Compiler reuse.** One paired tiny Inkling experiment, at a 3 MB target with two workers, one BLAS thread and the gate teacher already cached, took 127.74 s cold and 39.25 s warm. The gate and runtime probes ran both times. The final executable, expert file and lowered inputs matched by SHA-256, with identical gate statistics. This measures a matched fixture and cache setup. [Cache requirements](../../roadmap/compiler.md#cmp-cache)
- **Bounded scoring and full quality checks.** A separate integrated tiny run took 89.97 s with a cached gate teacher. A fresh-reference run took 108.05 s. Both used the same target and cap and produced matching weight payloads. The integrated run passed all five panels with 64 prefill rows and 16 decode rows per group, maximum native/C gap 0.003369 nat/token. These times include several stages and measure no full-size checkpoint. [Fixture evidence](../../measurements/evidence.md#small-fixtures-and-targeted-comparisons)
- **Partial GPU offload.** Tiny looped Inkling with five offloaded operation groups gave matching per-row scores at KV formats 0, 4 and 5 with a one-byte expert budget. Paired 512-token medians were 35.24 ms on CPU and 150.83 ms hybrid. At 1,037 tokens they were 70.45 and 297.41 ms. End-to-end timing includes device dispatch and synchronization. [Hybrid test](../../../tests/check_hybrid.py) · [Prefill qualification](../../roadmap/inkling.md#ink-prefill)
- **Sliding-window boundaries.** Tiny native rows of 509–512 tokens repeated identically 20 times at one and four requested threads. A separate 252–255-position tile test agreed with the FP32 oracle within 2e−5. These tests cover correctness at the ring boundary and scratch limits. [Ring regression](../../../tests/test_sme_ring.c)

## Where did an optimization lose?

Replacing adjacent layers of Qwen2.5-0.5B with shared pairs increased perplexity by 81% in English and 217% in Italian after two million distillation tokens. Tested factorizations also lost to per-matrix quantization at equal bytes. Those controls used a checkpoint trained with independent layers. Inkling's learned loop reuses weights as part of the original model. [Weight transformations](../../design/weight-transforms.md)

On the M4 ANE, one matrix product at 256 input positions reached 11.8 equivalent TFLOP/s with per-channel int8 weights. The tested 64-value group formats ran on CPU. The measurement qualifies one operator and layout. [Core ML experiments](../../../bench/ane/) · [Research findings](../research/README.md)

---

[Handbook](../README.md) · [Previous · Measurement protocol](protocol.md) · [Next · Research questions](../research/README.md)

## Short matched runtime comparison

A runtime-only relink took 13.73 s with the original weights. At 4 GiB and four CPU threads, fresh 16-token prefill reached about 11 tok/s. On the fixed 16-step continuation the generated Q4 kernel measured 5.19 tok/s against 5.18 with the generic kernel. The chained controller schedule measured 4.43 against 5.10 tok/s with the chain disabled. The checksums agreed. [Measurements and conditions](../../measurements/evidence.md#retained-inkling-runtime-comparisons)

## Why does the RAM cap change Inkling throughput?

On a fixed sequence of 16 prompt and 16 continuation tokens the retained M4 binary decoded 5.19, 8.96 and 15.02 tok/s at 4, 6 and 8 GiB respectively. Time waiting for expert reads fell from 2.30 to 0.32 seconds. The assembly and phase counters explain which reads can overlap with computation. [Instructions, counters and reproduction](../../measurements/inkling-runtime.md)

## How does the Qwen4-Mixed-16G certificate compare with third-party scores?

The certificate scored the compiled build on seeded subsets (seed 1729, chat prompt, reasoning off, 8 GiB). A standard run used 100 GSM8K, 100 IFEval and 140 MMLU-Pro items. A later extended run was stopped after GSM8K and IFEval: MMLU-Pro lost about three hours of work and no public certificate exists. The standard sample is contained in the extended one. No BF16 run on the same items exists, so every certificate comparison is `NO_REFERENCE`. The 106 GB original does not run on this Mac.

| Benchmark | Standard (n) | Extended (n) | Original BF16, third parties | Same model at 4 bit, third parties |
|---|---|---|---|---|
| GSM8K strict | 97.0% (91.5–99.0), 100 | 96.2% (94.1–97.6), 500 | 93.3, 95.3, 97.2 | 96.9–97.1 |
| IFEval prompt-strict | 80.0% (71.1–86.7), 100 | 79.9% (76.3–83.0), 541 | 77.4, 79.3, 79.9 | none found |
| MMLU-Pro | 75.7% (69.3–82.1), 140 | interrupted | 73.2, 78.2, 81.9 | none found |

The third-party values come from community model cards and forum posts that differ in harness, shots, token cap and sample, so they set a range and not a baseline. The only matched pairs are GSM8K on 1,319 items: 97.19% BF16 against 97.12% NVFP4 and 96.89% INT4. [Values and sources](../../measurements/qwen4-certificate-vs-third-party-m4.json)

All three scores sit inside the range reported for the original. GSM8K at 500 items is 1.0 points below the 97.2% full-set BF16 figure, with an interval that includes it. The intervals cannot exclude a loss of about three points on GSM8K, four on IFEval or nine on MMLU-Pro (the last from the small standard sample). The direct measurement against the original is the numerical gate: perplexity changed by -0.2% to +3.2% across five domains, within the 5% limit, with KL 0.04–0.12 nat and top-1 agreement 82–93%. [Certification](certification.md)
