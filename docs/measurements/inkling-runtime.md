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

The spans include compiler padding. Static instruction counts establish code size. They do not identify cycles or instruction-cache stalls. Short decode spends enough time on expert waits to obscure a change to arithmetic throughput. For this reason the next fixed-weight A/B varies the I/O schedule, generated code and memory cap independently.

- **Expert reads.** Start the first demand batch while preparing activations, skip speculative routing when all slots are pinned and wait for one eligible eviction victim. This changes when data becomes ready while preserving the original expert and accumulation order. [RUN-EXPERT-LOCALITY](../roadmap/runtime.md#run-expert-locality)
- **Code size.** Inspect the packed widths that actually reach row dispatch, including ternary experts expanded into two-bit slots. Compare the emitted text and the same logit sequence before measuring the application. [CMP-KERNEL-IR](../roadmap/compiler.md#cmp-kernel-ir)
- **Driver specialization.** Lower a general composition with `MODELC_BLOCK_PROGRAM=1` and workspace reuse disabled. The same binary accepts `MODEL_BLOCK_PROGRAM=0` for direct calls and `1` for a table of block operations. It keeps outer visits, kernel implementations, buffers and weights fixed. This isolates dispatch within the block. The checkpoint loader, outer schedule and kernels are shared. [MODEL-ABLATION](../roadmap/models.md#model-ablation)

On the standalone NEON dispatch fixture, emitting just the used affine and table widths reduced text from 154,984 to 57,396 bytes. The two paths produced 540,672 identical output bytes. The fixture establishes an instruction-footprint reduction. Real throughput depends on the active formats, instruction cache and time spent waiting for experts. [Width dispatch regression](../../tests/test_neon_dispatch.c)

## Reproducing the evidence

Set `bin` to the retained qualification executable. No model execution is required for these three inspections.

```sh
xcrun llvm-objdump --section-headers "$bin"
nm -n "$bin"
xcrun otool -tvV "$bin" | less
```

The local receipts are `q4.json` (role B at 4 GiB), `memory-6g-8g.json` and `memory-6g-8g-generation.json` under `data/builds/inkling-4g/qualification-runtime/`. The binary SHA-256 begins `7675152e50e6af40`. The common sidecar SHA-256 begins `632a561fce5cf339`. For future measurements, `tools/bench_compare.py ablate` accepts `--memory 6G --candidate-memory 8G` with a single executable. It checks each process's reported cap and output parity before computing the ABBA summary. Use the same input IDs and explicit controls for each run. [Comparison harness](../../tools/bench_ablation.py)
