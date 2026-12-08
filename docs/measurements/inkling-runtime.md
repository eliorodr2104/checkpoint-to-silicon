# Where Inkling spends time under a RAM cap

The retained M4 executable from revision `be21cb8` provides two independent sources of evidence. Its arm64 instructions identify work the binary can perform. The native counters identify which work grew when the same token sequence ran with less RAM. The experiment used the same packed operands, four CPU threads, NEON prefill, CPU decode, FP16 KV, and no drafting, skipping or prompt reuse. Each request started a fresh process. Four timed observations per condition give the medians below. Filesystem and SSD caches were left in their normal state.

[Italiano](../it/measurements/inkling-runtime.md) · [Español VE](../es-VE/measurements/inkling-runtime.md)

## Following an expert miss

1. The router chooses an expert. The tier checks its resident prefix and its slots. Multiple visits to a shared layer can request weights that an intervening visit evicted.
2. On a miss, `_read_slot` calls `_dispatch_async` at `0x100072900`. The submitted block calls `_pread` at `0x10007294c` for the packed extent. A ternary extent also needs unpacking before publication. Byte counts cover requested expert data. They do not measure physical NAND traffic or arithmetic time.
3. When the arithmetic needs that slot before it is ready, `_expert_wait` reaches `_os_sync_wait_on_address` at `0x100006a7c`. More resident expert bytes can eliminate a read and its wait. The elapsed prefill or decode interval already includes time waiting on the critical path.

| Runtime cap | Prefill tok/s | Decode tok/s | Logical expert reads, prefill / decode GB | Main-thread expert wait, prefill / decode ms |
|---:|---:|---:|---:|---:|
| 4 GiB | 11.01 | 5.19 | 4.279 / 10.053 | 1,137 / 2,296 |
| 6 GiB | 15.32 | 8.96 | 2.937 / 5.024 | 722 / 1,018 |
| 8 GiB | 17.96 | 15.02 | 2.393 / 2.009 | 553 / 322 |

Each row processed 16 prompt tokens and the same 16 teacher-forced continuation steps. At 4 GiB the process spent roughly 2.30 of 3.08 decode seconds in recorded expert waits. At 8 GiB that fell to 0.32 of 1.07 seconds. This identifies which dependency to change first on this trace. The 4 GiB sample came from a separate A/B session, so ordering and host load are less tightly matched across 4 and 6 GiB.

The separate greedy Italian prompt had 29 input tokens and generated 32 tokens, including the first prediction from prefill. At 6 GiB it reached **17.44 prefill / 10.89 decode tok/s**, and at 8 GiB **22.03 / 16.15**. The 31 decode steps requested 7.301 and 3.088 GB of expert reads respectively. These short prompts cover neither sustained long-context throughput nor energy. [Protocol and earlier qualification](evidence.md#retained-inkling-runtime-comparisons)

## How the emitted instructions affect the next comparison

The executable contains 524,280 bytes in `__TEXT,__text`, 947,775,744 bytes in `__MODEL,__weights`, and 242,030,600 bytes of virtual `__bss`. The external expert file is 9,951,903,744 bytes. The virtual BSS extent cannot be added to observed RSS as a separate charge.

| Text symbol | Byte span to the next text symbol | What it contains |
|---|---:|---|
| `_quant_rows_at` | 120,472 | Affine row dispatch specialized by width, token tile and residual inputs. It contains 10,416 static USDOT instructions. |
| `_fused_unit` | 53,936 | Fused projection work distributed to a pool unit. |
| `_sme_dequant` | 48,996 | SME operand preparation for multiple packed formats. |
| `_table_rows` | 48,856 | Table-format row kernels. |
| `_block_run` | 43,300 | Linked driver for the lowered block schedule. |

The spans include compiler padding. Static instruction counts establish code size. They do not identify cycles or instruction-cache stalls. Short decode spends enough time on expert waits to obscure a change to arithmetic throughput. The same-weight comparisons below vary I/O policy and memory separately. Testing the emitted packed-width mask requires new lowering.

- **Expert reads.** Start the first demand batch while preparing activations, skip speculative routing when all slots are pinned and wait for one eligible eviction victim. This changes when data becomes ready while preserving the original expert and accumulation order. [RUN-EXPERT-LOCALITY](../roadmap/runtime.md#run-expert-locality)
- **Code size.** Inspect the packed widths that actually reach row dispatch, including ternary experts expanded into two-bit slots. Compare the emitted text and the same logit sequence before measuring the application. [CMP-KERNEL-IR](../roadmap/compiler.md#cmp-kernel-ir)
- **Block dispatch and workspace.** On a newly lowered general driver, `MODELC_BLOCK_PROGRAM=1 MODELC_MEMORY_PLAN=1` enables two controls in one executable. Check `block_program_available` and `workspace_plan_available` in `info`. `MODEL_BLOCK_PROGRAM=0` selects direct calls and `1` selects interpretation. `MODEL_REUSE_WORKSPACE=0` uses the row pool without planning and `1` uses the same compiler-assigned slots in either dispatch mode. Compare one control at a time with the other fixed, keeping weights, input IDs and the memory cap the same. The retained timings above predate this configuration. [MODEL-ABLATION](../roadmap/models.md#model-ablation)

On the standalone NEON dispatch fixture, emitting just the used affine and table widths reduced text from 154,984 to 57,396 bytes. The two paths produced 540,672 identical output bytes. The fixture establishes an instruction-footprint reduction. Real throughput depends on the active formats, instruction cache and time spent waiting for experts. [Width dispatch regression](../../tests/test_neon_dispatch.c)

## Reproducing the evidence

Set `bin` to the retained qualification executable. No model execution is required for these three inspections.

```sh
xcrun llvm-objdump --section-headers "$bin"
nm -n "$bin"
xcrun otool -tvV "$bin" | less
```

The local receipts are `q4.json` (role B at 4 GiB), `memory-6g-8g.json` and `memory-6g-8g-generation.json` under `data/builds/inkling-4g/qualification-runtime/`. The binary SHA-256 begins `7675152e50e6af40`. The common sidecar SHA-256 begins `632a561fce5cf339`. For future measurements, `tools/bench_compare.py ablate` accepts `--memory 6G --candidate-memory 8G` with a single executable. It checks each process's reported cap and output parity before computing the ABBA summary. Use the same input IDs and explicit controls for each run. [Comparison harness](../../tools/bench_ablation.py)

## Fixed-weight relink on M4

Runtime revision `8b828e1` linked in 13.83 seconds with a sampled group peak of 1,947 MiB under the 4 GiB build cap. The same 947,775,744 embedded weight bytes and 9,951,903,744 expert bytes are present in both binaries. The new executable is 955,950,496 bytes. Its machine-code section grew from 524,280 to 530,764 bytes. The old lowered schedule has no packed-width specialization mask or mixed-projection plan.

Each arrow compares the retained executable at `be21cb8` with the relink in the same ABBA block. Each number is the median of two timed requests per executable after one untimed warm-up per configuration. Each request starts a new process. Fixed decode consumes the same 16 continuation tokens after 16 prompt tokens. Greedy generation consumes a 29-token Italian prompt and emits the same 32 tokens, including the first prediction from prefill. The process-group peak covers the whole A/B comparison at that cap. The JSON contains all four timed requests and the parity checks.

| Runtime cap | Fixed prefill, tok/s | Fixed decode, tok/s | Greedy prefill, tok/s | Greedy decode, tok/s | Peak group RSS, MiB |
|---:|---:|---:|---:|---:|---:|
| 4 GiB | 10.96 → 11.05 | 5.16 → 5.15 | 12.95 → 13.01 | 6.15 → 6.00 | 3405 |
| 6 GiB | 15.27 → 15.31 | 8.99 → 8.96 | 17.27 → 17.27 | 10.70 → 10.56 | 5372 |
| 8 GiB | 17.83 → 17.87 | 14.04 → 13.84 | 22.04 → 22.14 | 16.10 → 16.18 | 7233 |

At 4 GiB both binaries requested about 10.06 GB of expert reads in the fixed continuation and spent about 2.33 s waiting for them. The 8 GiB runs requested about 2.01 GB. The small runtime differences overlap the observed spread on the short decode. Request energy includes process startup and both phases. GPU energy is system-wide and CPU, ANE and DRAM counters require a live PMGR sample. The original executable passed the independent five-panel gate. This relink comparison checks fixed-sequence logits and greedy output. [Held-out gate](evidence.md#full-held-out-inkling-gate)

### How does the prefetch horizon interact with the RAM cap?

| Matched intervention | Prefill, tok/s | Decode, tok/s | Decode expert reads, GB |
|---|---:|---:|---:|
| Fixed decode, 4 GiB, prefetch 8 → 2 | 10.64 → 10.96 | 5.11 → 5.30 | 10.06 → 7.57 |
| Greedy, 4 GiB, prefetch 8 → 2 | 12.89 → 12.89 | 6.35 → 6.90 | 14.90 → 10.96 |
| Fixed decode, 4 GiB, prefetch 0 → 2 | 10.49 → 10.87 | 5.46 → 5.65 | 7.50 → 7.57 |
| Fixed decode, 4 GiB, adaptive disabled → enabled at horizon 2 | 10.92 → 10.96 | 5.71 → 5.55 | 7.57 → 7.57 |
| 128-token prefill, 6 GiB, SME worker epilogue disabled → enabled | 35.49 → 35.37 | 10.08 → 10.13 | 2.03 → 2.02 |
| 128-token prefill, 4 GiB, previous → relinked runtime (NEON) | 28.51 → 28.55 | 5.45 → 5.47 | 4.71 → 4.71 |
| Greedy, 6 GiB, prefetch 8 → 2 | 15.81 → 17.25 | 10.65 → 11.36 | 7.31 → 5.03 |
| Greedy, 8 GiB, prefetch 8 → 2 | 21.93 → 22.06 | 16.14 → 16.45 | 3.09 → 1.90 |
| Greedy, 4 GiB, prefetch 0 → 2 | 13.05 → 12.17 | 6.81 → 7.03 | 10.87 → 10.96 |

The retained schedule tuned expert residency with a 512 MiB allowance. Its settings apply below 768 MiB. At 4 GiB total, the runtime assigned 2.60 GiB to experts, outside that range. The default horizon therefore became the router’s top-k of eight. Reducing the horizon affects when and how many compressed extents are read. It leaves routing and all packed weights unchanged. In these trials the fixed-sequence logit checksum and greedy tokens matched across horizons. The adaptive policy at horizon two chose its normal mode on all 752 decisions per request. This sample establishes no benefit from switching between modes. The SME trial executed 3,597 capped batches per candidate request with identical output checksums. Its prefill rate stayed within the spread of the control. Neither experiment justifies a new default across models.

On the 29-token prompt, reducing the horizon from eight to two raised median decode by 8.6% at 4 GiB, 6.6% at 6 GiB and 2.0% at 8 GiB. Logical expert reads fell at all three caps. At 4 GiB the main thread spent 3.03 s waiting for experts during decode, down from 3.39 s. Each comparison has two timed requests per setting on one prompt. Longer conversations may visit a different sequence of experts.

The fixed-continuation logit checksum was collected in separate parity requests to keep its cost out of the timings. Each timed greedy request also records its own token digest. The PMGR energy counter supplied no live sample in the 60 timed requests.

[Per-request counters, energy, output digests and memory guards](inkling-runtime-samples.json)
