# Apple M4 measurements

These are measurements from a base Apple M4 Mac with 16 GB of unified memory. Each comparison names its checkpoint, mode and workload. Model artifacts and corpora are supplied locally. The [measurement protocol](../en/measurements/protocol.md) explains the reference loss, memory counters and distinction between generated and teacher-forced tokens.

## Dense models

Two end-to-end compiler runs used a 70% reduction relative to an FP16 weight baseline and 512-token prompts. The English and Italian figures are the changes in perplexity of the **native executable** against the corresponding checkpoint.

| Checkpoint | Weight payload | EN / IT | Prefill | Decode | Compile |
|---|---:|---|---:|---:|---:|
| Qwen2.5-0.5B-Instruct | 296 MB | +3.26% / +3.72% | 2,691 tok/s | 259 tok/s | 24 min |
| Qwen2.5-1.5B-Instruct | 926 MB | +1.24% / +2.85% | 555 tok/s | 98 tok/s | 83 min |

## Resident prefill and Ollama

A separate experiment used the 296 MB q70 Qwen2.5-0.5B and Ollama's 397 MB Q4_K_M. The model was resident, and the machine load varied. Throughput is in prompt tokens per second. Energy is process CPU plus GPU energy in millijoules per prompt token.

| Prompt tokens | q70 SME | q70 Metal | Ollama GPU | q70 NEON | q70 energy, SME / Metal / NEON |
|---:|---:|---:|---:|---:|---|
| 128 | 2,312 | 2,026 | 2,125 | 1,405 | 2.6 / 3.1 / 12.2 |
| 512 | 2,617 | 2,862 | 3,104 | 1,273 | 2.7 / 4.5 / 15.2 |
| 1,024 | 2,510 | 2,953 | 3,204 | 1,051 | 3.0 / 4.9 / 18.2 |

CPU decode on q70 reached 185–230 tok/s with drafting disabled. Greedy drafting on eight prompts reached 280 tok/s. GPU decode reached 138 tok/s on q70 and roughly 168–172 tok/s on Ollama. Ollama on CPU reached roughly 143 tok/s. The q70 native perplexity change in this particular campaign was +4.13% EN and +4.23% IT. A matched quality result for Ollama on the same panels is outstanding. [Comparison harness](../../tools/bench_compare.py)

<a id="inkling-external-memory-stop"></a>

## Inkling on CPU with the same input IDs and an 8 GiB guard

[Trial settings, artifact identities, timings and memory receipts](inkling-llama-comparison.json)

The Apple M4 trial paired the fixed-weight C2Si runtime relink with the text-only Omko IQ2_XXS GGUF in llama.cpp `59b716523` (1.1.0-dev). Each engine used four inference threads, FP16 KV, fresh context, no drafting and greedy generation. The request ceiling was 2,048 tokens. C2Si was compiled for up to 32,768 and llama.cpp was configured for 2,048. After a separate warm-up in each process, the first arm of each engine processed the same 64 Wiki input IDs without prefix reuse and generated 32 tokens at the limit. The llama.cpp tokenizer returned the exact C2Si IDs for the raw text. Their generated IDs differed. The native relink matched ten archived score rows. The two packages used different quantizations and had no matched quality evaluation. [GGUF and source model](https://huggingface.co/omko-ai/Inkling-2-Mini-llama_cpp-GGUF/tree/dc501c2cbee752270689129b84382340142986c7)

| Completed arm | Prefill, ms | First token, ms | After first token, ms | Whole request, ms | Peak tree RSS / footprint, MiB | Process energy / system GPU, J |
|---|---:|---:|---:|---:|---:|---:|
| C2Si | 1,620.8 | 1,621.3 | 1,742.4 | 3,363.8 | 8,072.0 / 3,657.1 | 37.2632 / 1.0915 |
| llama.cpp | 5,225.8 | 5,226.6 | 2,440.4 | 7,667.3 | 7,995.1 / 5,655.2 | 103.3142 / 2.5036 |

These are single observations. Prefill comes from each engine's counter. First-token, after-first-token and request latency are measured by the client. The after-first interval covers the remaining 31 emitted tokens. The energy window covers each complete request after warm-up. `ri_energy_nj` covers the engine process. IOReport GPU energy covers the whole host. PMGR CPU, ANE and DRAM counters did not advance, so no complete system energy was observed. One-minute load averages moved from 1.71 to 2.06 during the C2Si arm and from 2.06 to 2.51 during the llama.cpp arm. [Energy instrument](../../tools/energy.c)

The second llama.cpp process was stopped during load after 3.17 s. Its tree RSS sample was **8,605,597,696 bytes** (8,206.9 MiB), 15,663,104 bytes above the 8 GiB cap. The 100 ms sampled guard uses a stop threshold of 8,489,271,296 bytes (8,096 MiB). This load crossed both limits between observations. Peak tree footprint for that attempt was 196,283,608 bytes. The process did not reach a measured request. The final C2Si arm and the code prompt were skipped. The trial produced no complete ABBA block and no qualified speed or energy comparison.

The C2Si package used 947,775,744 embedded weight bytes and a 9,951,903,744-byte expert sidecar. SHA-256 prefixes are `13787ade49270eaa2` for the binary, `e7b337d879c13f0f` for embedded weights and `632a561fce5cf339` for the sidecar. The 10,147,725,184-byte GGUF begins `2c06c77bb3adeb76`. The normalized Wiki input digest begins `d241d49d28747cfc`, and generated-ID digests begin `885ba48b9bb67dd1` and `647f33d2ed706251`. The raw comparison manifest and Wiki receipt digests begin `5aca16d3dcc6660e` and `ad5e2df8f0f5845a`.

## Routed weights and trained loops

| Checkpoint and payload | Workload | Result and coverage |
|---|---|---|
| Qwen3-30B-A3B, 12.61 GB core and experts | Untuned, 6 GiB expert budget, 1,024-token prefill | EN prefill 147–186 tok/s. Teacher-forced decode 29.0–29.7 tok/s EN and 34.9–36.6 IT. All five native decode panels passed. Code prefill reached +5.23% against a +5% limit. |
| Inkling 2 Mini, 13.99 GB core and experts | Uniform 4-bit matrix plan, 6 GiB expert budget, concurrent load | Prefill 21.5–27.4 tok/s at 1,024 tokens. Greedy decode without drafts 5.96 tok/s EN and 6.69 IT. Eight short EN/IT rows gave a native/C gap of +0.0055 nat/token. |
| Inkling 2 Mini, 10.90 GB core and experts | Mixed precision, 26-token prompt, 127 generated tokens, greedy, drafts off, `MODEL_MEMORY=8` | 14.5 tok/s. At 68.7 ms per token, 49.3 ms were in worker phases and 19.4 ms were serial. This checkpoint has 24 stored layers and 48 applications per token. |

The Qwen3 allocation assigned 2,011 experts to 2 bits, 2,323 to 3 bits and 1,810 to 4 bits. On Inkling, the coldest quarter of experts in a layer-8 probe gave KL divergence of about 0.0027 for two bits, 0.0028 for ternary and 0.0038 for pruning. The probe tests one layer. The full held-out gate measures quality across the linked model. [Per-expert width analysis](../../src/analysis/moe.c) · [Full held-out gate](#full-held-out-inkling-gate)

The profiler attributed approximately 2.56 GB of weight operands per token to 405 pool phases in the mixed-precision Inkling decode. Dividing by the elapsed time gives effective rates of 37 GB/s over the whole token and 52 GB/s within the worker phases. Physical DRAM traffic would require a hardware-counter measurement. Both the serial time and the bytes read matter when estimating the benefit of a faster kernel. [Runtime profiler](../../runtime/native.c)

## What did not transfer to the runtime

On Qwen2.5-0.5B, replacing adjacent layers with shared pairs increased perplexity by 81% in English and 217% in Italian even after two million distillation tokens. At equal bytes, the tested factorization and sharing candidates also lost to per-matrix quantization. These experiments concern a dense checkpoint trained with independent layers. Inkling's learned loop has different semantics. [Weight transformations](../design/weight-transforms.md)

A Core ML test on the M4 measured one matrix product at 256 input positions. Per-channel int8 weights reached 11.8 TFLOP/s equivalent on the ANE. The tested 64-value group formats fell back to the CPU. The measurement covers this operator and layout. [Core ML experiments](../../bench/ane/)

## Compilation with constrained memory

The real Inkling 2 Mini run used `--memory 4`, four compiler workers, one BLAS thread, a 10.9 billion byte weight budget and 12,800 calibration tokens. The teacher used the decoded published checkpoint, including the NVFP4 and MXFP8 expert weights. The 320-row teacher reference took 1 h 32 min 20 s. The separate 90-row reference took 34 min 28 s. The stored sensitivity table was reusable.

The resident-memory guard stopped two attempts around 4,000 MiB RSS. The first preserved 20 of 24 layers. The second preserved all 24. With page release and a tiled readout, the following attempt restored the 24 layers in 162.74 s, then scored 90 candidate-C rows in 26 min 44 s. Peak RSS through scoring was 1.80 GiB. Lowering took 31.91 s and initial linking 10.3 s. The retained core weight payload was 947,775,744 bytes and the expert payload was 9,951,903,744 bytes, totalling 10,899,679,488 bytes against the weight budget. The linked core executable occupied 955,933,600 bytes. With its expert sidecar, distribution size before host tuning was 10,907,837,344 bytes. These stage times cover specific work and cache conditions.

| Candidate-C perplexity relative to the published source | EN | IT | Code | Math | Reasoning |
|---|---:|---:|---:|---:|---:|
| 90 search rows | +2.605% | +4.023% | +5.531% | +1.442% | −0.304% |

The default quality limit is +5% per served panel. Code exceeds it in this search. The linked executable also has a separate held-out evaluation. [Full held-out gate](#full-held-out-inkling-gate) · [Reference cache checks](../../tests/test_gate.c) · [Calibration](../../src/quant/calibrate.c)

### Native scores and free generation under the memory cap

The final link took 8.5 s after 2 h 34 min 50 s of host tuning. Core executable and expert sidecar occupied 10,907,837,344 bytes. Peak sampled group RSS was 3,901 MiB. On the same 90 search rows the native executable took 769.94 s. Its maximum gap from the candidate C scorer was 0.0016 nat/token, within the 0.025 agreement limit. Code exceeded the configured +5% perplexity limit against the checkpoint on both implementations.

| Native perplexity change against the checkpoint | EN | IT | Code | Math | Reasoning |
|---|---:|---:|---:|---:|---:|
| Search, 18 rows per domain | +2.53% | +4.17% | +5.46% | +1.39% | −0.14% |
| Held-out sample, prefill | +2.903% | +3.133% | +2.796% | −0.235% | +0.058% |
| Held-out sample, decode | +3.001% | +2.257% | +2.997% | +0.149% | −0.028% |

The sample scored the same five 512-token rows in both modes, one per domain, yielding 511 next-token predictions per row and 2,555 per mode. Scoring took 46.71 s in prefill and 467.71 s in teacher-forced decode. Each domain has one sampled row. [Full held-out gate](#full-held-out-inkling-gate)

A separate free-generation check used the official template, a 29-token Italian prompt, greedy selection, drafting off and a 3 GiB runtime limit. Prefill took 2.597 s and the first token arrived at 2.659 s. After that first token the runtime took 6.680 s for 31 decode steps (**4.64 tok/s**). The 32-token allowance expired in the reasoning segment, with no EOS or visible answer. Total elapsed time was 9.36 s and peak sampled group RSS was 2,679 MiB. This single request measures latency at that cap. An answer-quality comparison requires completed visible replies. [Chat frontend](../../frontend/chat/run.py) · [Inkling qualification](../roadmap/inkling.md#ink-gate)

The retained executable also completed a fresh Italian chat request through the user CLI at 8 GiB. Asked “Quanto fa 7 + 5? Rispondi solo con il numero.” with greedy decoding and reasoning effort set to `none`, it returned `12`. Prefill of 29 prompt tokens took 1.34 s. The model emitted 75 tokens in total, with 4.59 s spent decoding after the first token. The first visible answer byte arrived 9.50 s after CLI launch, including startup and tokens hidden by the chat frontend. Peak sampled process-group RSS was 7.59 GiB. This checks one complete user-visible turn on the retained executable. [Request and memory observations](inkling-follow-up.json)

### Full held-out Inkling gate

The original retained 10.91 GB executable passed the independent five-domain gate on Apple M4 with its frozen checkpoint reference. The executable is 955,933,600 bytes and its expert sidecar is 9,951,903,744 bytes. The data identifies the executable and packed operands by SHA-256. The fixed-weight relink has separate parity and throughput evidence. [Gate data and fingerprints](inkling-gate.json) · [Relink comparisons](inkling-runtime.md)

Each row contains 512 fixed input tokens and contributes 511 next-token predictions. Prefill evaluated 64 rows per domain. Teacher-forced decode evaluated the first 16 of those exact rows, one token at a time. The 320 prefill rows yielded 163,520 distinct scored positions. Decode evaluated 40,880 of those positions again, for **204,400 evaluations** in total. The frozen tokenizer, input IDs and checkpoint scores apply to both modes. The held-out gate and the 90 search rows have separate inputs and verdicts. [Protocol](../en/measurements/protocol.md#measure-quality-and-implementation-fidelity) · [Evaluation code](../../src/eval/eval.c)

| Perplexity change against the checkpoint | EN | IT | Code | Math | Reasoning |
|---|---:|---:|---:|---:|---:|
| Prefill, 32,704 predictions per domain | +1.432% | +3.916% | +4.285% | +0.620% | −0.319% |
| Decode, 8,176 predictions per domain | +0.552% | +3.796% | +4.600% | +0.849% | −0.577% |

The pass rule applies the +5% limit to each point estimate. The one-sided 95% upper bounds for code are +5.043% in prefill and +6.978% in decode. These bounds describe uncertainty across the paired rows. On the same first 16 code rows, prefill was +4.383% against the checkpoint and decode was +4.600%. On those inputs, decode perplexity was +0.207% relative to prefill. The JSON includes NLL and fidelity totals for all 400 row records. [Per-row data and matched-mode statistics](inkling-gate.json)

The run used the tuned prefill defaults, CPU decode, compact KV (`MODEL_KV=5`), and disabled drafting and expert skipping. The runtime budgets were 7,808 MiB total and at most 6,144 MiB for experts, with one scorer at a time. The external 8 GiB process-group guard had a 96 MiB reserve. Peak sampled group RSS was 7,312.28 MiB and peak footprint was 3,564.19 MiB. The gate took 5,440.06 s including the checkpoint, input and reference checks by the gate process. [Settings and memory observations](inkling-gate.json)

### Expert widths in the linked Inkling build

The retained schedule of this 10.91 GB build gives a direct check on which low-width options were selected. Count each entry once in `model_experts[MODEL_LAYERS][MODEL_EXPERTS]` in `schedule.h`. Its pair contains a byte offset and a format tag. Count the tag even when the offset is zero, since an ordinary live expert can start at byte zero. The 24 stored layers contain 128 entries each. The 48 runtime applications revisit some of those entries.

| Emitted representation | P0, removed | T1, ternary | Affine 2-bit | Affine 3-bit | Affine 4-bit | Total |
|---|---:|---:|---:|---:|---:|---:|
| Experts | 237 | 267 | 233 | 952 | 1,383 | 3,072 |

The 2,835 surviving entries have distinct starting offsets in the expert file. In layer 8, zero-based IDs 31, 3, 26, 2 and 0 illustrate the five formats in the order shown above. The attention-state indices for the three visits to this layer are 7, 17 and 27 in `model_run` in the generated `forward.h`.

These observations identify the representation and sharing in the linked artifact. They cannot assign a fraction of the code-panel perplexity change to any individual choice. [Follow layer 8](../en/thesis/inkling.md) · [How to inspect the width table](../en/compiler/weights/experts.md) · [Table writer](../../src/lower/lower.c#L108)

### Second lowering from the Inkling calibration cache

The Apple M4 comparison uses two relinks with the same runtime source, packed weights, tuning defaults and native link target. A reuses the retained headers from the original 10.91 GB build. B regenerates `schedule.h` and `forward.h` from its width plan and calibration cache, with Q4 and RMSNorm generation, NEON width dispatch, read/normalization coalescing, a block interpreter and a workspace plan enabled. Both binaries have a different digest from the original executable covered by the full quality gate. The new core (947,775,744 bytes) and experts (9,951,903,744 bytes) matched the original by SHA-256 both after lowering and after linking. The generated plan retains all 48 model visits and shares read-only bindings across repeated visits, reducing the stored binding rows from 48 to 36. Each visit keeps its own runtime state. [Full quality gate](#full-held-out-inkling-gate) · [Compiler options](../../src/lower/general.c) · [Header and payload fingerprints](inkling-lowering-qualification.json)

| Phase | Wall time | Peak sampled process-tree RSS | Peak sampled footprint |
|---|---:|---:|---:|
| Cache-only lowering | 195.63 s | 1,466.59 MiB | 197.84 MiB |
| New link | 18.85 s | 1,949.58 MiB | 1,015.82 MiB |

The lowering restored the head, embeddings and all 13 calibration segments. It reported 118.2 s reading from the cache and skipped **7,903,641,600 bytes** of saved activation carry after validating the records. The linker subphase accounted for 6.8 s of the 18.85 s link command. The RSS and footprint guard was 4,000 MiB under a 4 GiB cap. The wall times cover each complete command. Artifact verification and inference are separate. The earlier resumed build clocked its cache restore and lowering separately and covered different work. This run measures the current cache-only path as executed. [Constrained-memory compilation](#compilation-with-constrained-memory) · [Cache-only regression](../../tests/check_lower_cache.py)

| Package and generated files | A, retained headers (bytes) | B, new lowering (bytes) | B − A (bytes) |
|---|---:|---:|---:|
| `schedule.h`, with tuning | 117,997 | 111,751 | −6,246 |
| `forward.h` | 16,031 | 47,777 | +31,746 |
| `__TEXT,__text` | 557,932 | 470,480 | −87,452 |
| `__bss` | 242,031,960 | 250,420,584 | +8,388,624 |
| `__common` | 0 | 0 | 0 |
| Executable file | 956,203,376 | 956,121,360 | −82,016 |

The Mach-O text and zero-fill section sizes describe the linked package. The row-pool measurement below counts allocated runtime buffers. The two describe different parts of memory usage. After qualification, the runner removed 10,899,949,699 logical bytes across five temporary lowering files. The package, expert sidecar, archived headers and receipts were retained. Logical file lengths do not measure free blocks reclaimed by the filesystem. [Section sizes, symbols and cleanup receipts](inkling-lowering-qualification.json)

A and B reproduced the first archived row per domain in prefill and in stepwise decode, with zero reported NLL, KL or top-1 change. That is 2,555 predictions per mode for each executable. The separate short quality check on 64 fresh Wiki tokens and 16 supplied decode tokens used 6 GiB total, four workers, KV format 0 and the generated Q4 kernel. A and B agreed on the logit checksum, as did all four dispatch/workspace cells within B. The checks include both planned and unplanned pool allocation, using direct calls and the interpreter. [Gate provenance](inkling-gate.json) · [Checksums by cell and artifact](inkling-lowering-qualification.json)

| B’s workspace and dispatch | Allocated row pool | Median prefill (ms) | Median decode (ms) |
|---|---:|---:|---:|
| Direct, unplanned | 15 buffers / 135 MiB | 2,671.74 | 1,649.65 |
| Direct, planned | 14 buffers / 126 MiB | 2,666.16 | 1,648.74 |
| Interpreted, unplanned | 15 buffers / 135 MiB | 2,667.94 | 1,654.33 |
| Interpreted, planned | 14 buffers / 126 MiB | 2,665.65 | 1,648.67 |

The matrix alternated all four cells in four blocks, with one timed fresh process per cell in each block. Planning saved one 9 MiB row buffer in both modes. Decode changes crossed zero across blocks for every switch. For example, interpreter minus direct with the planned workspace ranged from −10.11 to +103.01 ms. Across the two package ABBA blocks, A → B changed pool allocation from 16 to 14 buffers (144 → 126 MiB). Prefill was slower in both package blocks (+76.11 and +20.45 ms). Decode changed by +8.69 and −6.04 ms. Peak sampled group RSS was 5,415.23 MiB for the matrix and 5,417.45 MiB for the package comparison, with a 6 GiB cap and 96 MiB reserve. These short decode timings vary by block. Long-context, Metal and draft comparisons and energy measurements remain open for the new lowering. [Matching and block order](../../tools/bench_ablation.py) · [Per-block observations](inkling-lowering-qualification.json)

## Memory budgets for streamed MoE models

On the base M4, C2Si ran the same frozen prompt and 16 supplied decode tokens for each memory budget within each model. With a 64-token prompt, Qwen4 decoded at 6.24, 12.92 and 17.13 tok/s at 3, 6 and 8 GiB. Inkling with expert scheduling enabled reached 4.46, 11.00 and 16.16 tok/s. The logical expert bytes requested during the 16 decode steps fell as more experts fit in memory.

The Qwen 64-token timings use requests to the same server after one warmup. Each Inkling time comes from the first request to a fresh server. Each model used its own tokenizer and input IDs. The receipt includes prefill, decode, sampled memory, the 256-token runs and separate scheduler controls on Inkling. [M4 memory-budget measurements](moe-memory-6g-8g.json)

## Retained Inkling runtime comparisons

The M4 relink reused the final tuned schedule and packed weights from the 4 GiB build. It generated single-token Q4 kernels for widths 1,152, 2,304 and 3,072. Linking took 8.7 s inside a 13.73 s invocation. Peak sampled process-group RSS was 1,947 MiB. The two retained headers and the embedded core were unchanged by SHA-256. The new executable is 955,933,728 bytes, 128 bytes larger than the original. Its expert sidecar is an APFS clone of the same 9,951,903,744-byte payload.

Each comparison used the same executable, core, sidecar and 32 token IDs. Each fresh process consumed 16 prompt tokens and 16 teacher-forced decode steps. The runtime used four threads, CPU decode, NEON prefill, KV format 0 and a total memory setting of 4 GiB. Drafts, skip and prefix reuse were off. Each switch was tested alone in two ABBA blocks, giving four timed requests per setting. The separate output checksums before and after timing agreed in both comparisons. Peak sampled group RSS during inference was 3,370 MiB. Energy and time to the first generated token were outside this protocol. [Paired measurement protocol](../../tools/bench_ablation.py)

| Single switch | Median prefill, off → on (tok/s) | Median decode, off → on (tok/s) | Paired change in decode time by ABBA block |
|---|---:|---:|---:|
| Generated affine Q4 | 10.97 → 11.01 | 5.18 → 5.19 | −0.37%, −0.22% |
| Chained message controllers | 10.82 → 10.79 | 5.10 → 4.43 | +17.88%, +19.81% |

The Q4 difference was under half a percent on this input. With controller chaining on, two decode requests took 3.14 s and the other two took 4.26 and 4.39 s. The median time the main thread spent waiting for expert reads rose from 2.29 s to 2.87 s. Both settings requested about 10.05 GB from the expert file over the 16 decode steps. These counters include reads served by the operating system cache. The association warrants measuring expert residency and wait time together before promoting the chain. The earlier 14.5 tok/s result used an 8 GiB setting and free generation. [Expert I/O counters](../../runtime/native.c) · [Decode scheduling](../roadmap/runtime.md#run-persistent-sched)

### Held-out runtime qualification with the retained payload

A separate M4 relink at `8c5d1ac` reused the original 10.91 GB build’s core and expert hashes. Its archived score check reproduced five original prefill rows and five original decode rows exactly as reported. The full held-out quality gate remains scoped to the original executable. The qualification matrix kept one timed ABBA block per case and reached 30 qualified cases of 32 with no output divergences. Peak sampled runner-plus-child RSS was 7,742 MiB. On 64+16-token Wiki, code and reasoning, prefetch depth eight → two cut logical decode reads by 24–33% across 4/6/8 GiB. The matched 1,024-token prefill at 8 GiB gave 89.47 tok/s on CPU with SME allowed and 77.63 using the Metal message-gate hybrid. The official DSpark sidecar preserved greedy output on Wiki and code and reduced speed at both 6 and 8 GiB. These pilots leave default selection and sustained latency open. [Protocol, tables and interpretation](inkling-runtime.md#held-out-fixed-weight-runtime-qualification) · [Raw per-block export](inkling-native-qualification.json)

## Small fixtures and targeted comparisons

| Comparison | Observation | Scope |
|---|---|---|
| Cold tiny Inkling host compile | 108.05 s including a 16.92 s fresh gate reference and 36.6 s of tuning. With the gate reference cached, the integrated run took 89.97 s. Core and expert payloads matched by SHA-256. | 3 MB weight target, two workers. All five panels passed with 64 prefill rows and 16 decode rows per panel. |
| GPU offload on a tiny looped composition | At 512 tokens with five operations enabled, medians were 35.24 ms on CPU and 150.83 ms hybrid. At 1,037 tokens they were 70.45 ms and 297.41 ms. | One-byte expert budget. Compared per-row scores at KV formats 0, 4 and 5. Device dispatch and synchronization are part of the end-to-end time. |
| Sliding-window attention | Rows of 509–512 tokens repeated identically 20 times at one and four requested threads. A separate 252–255-position tile test agreed with the FP32 oracle within 2e−5. | The repeatability checks exercise the ring boundary and tile scratch on the tiny model. |
| Vocabulary filtering | The real Inkling tokenizer retained 122,224 IDs using `--languages en,it`, including all 60 special IDs. | A tokenizer measurement. Whole-model size, speed and per-panel loss for that subset require a matching build. |

The repository includes the [hybrid parity check](../../tests/check_hybrid.py), [ring regression](../../tests/test_sme_ring.c), [tiny Inkling generator](../../tools/make_tiny_inkling.py) and [checkpoint comparison tool](../../tools/check_inkling.py).

### Synthetic Qwen4 compile at 512 positions

The four-layer fixture ran the normal `c2si compile --verification search` path
for the Apple M4 target. The two BF16 checkpoint shards use 2,450,384 bytes.
Calibration used one 512-token input per domain and fixed mixed widths.
The three DeltaNet layers use 4, 3, 2, 3 and 4 bits for QKV, Z, A, B and the
output projection. C and native each scored 90 synthetic rows and 45,990
next-token predictions, or 9,198 per domain. The native run used NEON, FP16
KV, and one requested worker. [Fixture and commands](../../tests/check_qwen4_native.py)

| Synthetic domain | BF16-input C NLL | Packed C NLL | Native NLL |
|---|---:|---:|---:|
| English | 5.771421 | 5.771620 | 5.771626 |
| Italian | 5.769644 | 5.769917 | 5.769924 |
| Code | 5.769081 | 5.769341 | 5.769342 |
| Math | 5.768836 | 5.768979 | 5.768975 |
| Reasoning | 5.768231 | 5.768365 | 5.768363 |

The largest difference between the packed C and native scorers was 0.000007
nat/token across domains. The separate native mode regression exceeded its
2e-06 nat/token limit. Native prefill and tokenwise decode differed by
2.95e-06 nat/token at the 512-position limit and by up to 1.79e-05
on three short rows. Decode scores agreed with the raw incremental logits.
Repeating the original prompt after an alternate suffix reproduced
cold-process greedy output. The mapped core used
1,118,768 bytes. The executable, expert file and PLE file used
1,651,040, 262,144 and 32,832 bytes respectively.
The receipt hashes those files, the C-equivalent packed operands, the exported
tokenizer, and the source configuration. The independent gate and the real 35B
checkpoint remain pending. [Hashes, settings and per-domain NLL](qwen4-tiny-compile.json)

A diagnostic relink of the same packed operands reproduced both archived row
scores on the eight-token input. The first projections and the recorded
recurrent-scan inputs matched byte for byte. The first difference was
2.18e-11 in the first DeltaNet scan. Both native scans were
within 2.69 × 10⁻¹¹ of an independent FP64 recurrence on their recorded
inputs. At position 6 of this input, the third recurrent
layer's rotated output-projection input straddled 57.5 and rounded to
57 in prefill and 58 in decode. That position
accounts for 99.87% of the row's
NLL difference. The grouped attention output matched an independent oracle
with the recorded keys and values rounded to FP16 within 3.54 × 10⁻⁸ in both
modes. These results explain the mode difference for this one short input.
[DeltaNet kernels](../../runtime/tech/deltanet.c) · [Diagnostic counters](qwen4-tiny-compile.json)

The same scan kernels were timed separately on one CPU thread in balanced
ABBA order. Both started from an identical nonzero recurrent state. The tiny
case reused recorded scan inputs. The wider case used synthetic inputs.
These medians cover the scan itself, excluding projections and end-to-end
inference time.

| Head width × value heads | Tokens | Direct scan | Chunked scan |
|---|---:|---:|---:|
| 32 × 4 | 7 | 15.75 µs | 41.63 µs |
| 32 × 4 | 511 | 168.50 µs | 661.00 µs |
| 128 × 32 | 7 | 373.17 µs | 576.67 µs |
| 128 × 32 | 16 | 794.17 µs | 580.83 µs |
| 128 × 32 | 32 | 1,579.00 µs | 1,334.50 µs |

For the first seven recorded scan rows, the direct scan reproduced the
tokenwise DeltaNet output byte for byte and agreed with the independent
FP64 recurrence to within 1.92 × 10⁻¹¹. The runtime exposes
`MODEL_DELTANET_DIRECT_TOKENS` to select the direct scan up to a measured
block size. Its default of one keeps longer blocks on the chunked scan.
The retained tiny fixture reproduced the archived prefill scores and
tolerance failure at the default. A limit of seven produced identical
prefill and tokenwise score lines on all three short rows and kept the
archived prefill scores on the 512-position input. A limit of 512 also
matched the tokenwise scores on that input. The timing crossover depends
on shape and block length. [Scan timing and score comparison](qwen4-tiny-compile.json)

With the checkpoint generator's pinned Transformers implementation and CPU
PyTorch available, reproduce the compile from the repository root. The test
records a receipt before returning a failure if the separate native mode
check exceeds its limit.

```sh
make -j1 build/c2si build/test_qwen4_native
python3 tools/make_tiny_qwen4.py --indexer-budget 512 build/qwen4-fixture-512
python3 tests/check_qwen4_native.py --fixture build/qwen4-fixture-512 \
  --c2si build/c2si --peer build/test_qwen4_native --out build/qwen4-fixture-trial \
  --entry compile --run
```
