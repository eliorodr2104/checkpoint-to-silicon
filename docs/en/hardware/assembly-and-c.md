# Assembly and C

**English** · [Italiano](../../it/hardware/assembly-and-c.md) · [Español VE](../../es-VE/hardware/assembly-and-c.md)

The lowering emits C tables and a forward driver. The tables identify weight offsets, shapes, and formats. The linker embeds the weights as read-only operands. The driver and shared kernels supply the machine instructions. Changing a width changes the data layout and the selected kernel. [Generated driver](../../../src/lower/lower.c), [general lowering](../../../src/lower/general.c), [linker](../../../src/emit/link.c)

## Where instructions matter

- **NEON intrinsics handle the inner loop.** `quant_tile` uses the `USDOT` instruction through `vusdotq_laneq_s32` for unsigned packed codes and signed activation bytes. The table format uses `TBL` to look up signed levels, then `SDOT`. The surrounding C handles scales, offsets, and output accumulation. This exposes the instructions while letting the compiler allocate registers and manage function calls. [Compact products](../../../runtime/native.c#L1084), [table products](../../../runtime/tech/table.c)
- **SME uses Arm intrinsics and streaming annotations.** The fused kernels feed int8 or int16 `SMOPA` operations. On the eligible 4-bit table path `LUTI4` expands the codes inside the loop. The C policy selects panel or fused work according to the shape, settings, and memory. [Fused SME kernels](../../../runtime/tech/sme_fused.c), [prefill dispatch](../../../runtime/native.c)
- **Inline assembly is reserved for targeted operations.** `prfm` hints at the next weight stream, and `yield` is used in short waits. The optional `MODEL_POOL_WFET=1` experiment uses a bounded wait. C atomics publish jobs and their completion. [Worker pool](../../../runtime/native.c), [low-level measurements](../../measurements/evidence.md)

The BF16 paths illustrate why the instruction alone is a poor criterion. With weight 1 and FP32 input `1 + 2^-8`, rounding the activation to BF16 produces 1 at the tie. The widened-weight FP32 product retains the original input. The exact kernel keeps the FP32 activation and uses FP32 FMA or outer products. Instruction throughput from `bench/smebench.c` measures a kernel ceiling. The full model also pays packing, synchronization, attention, and data movement. [BF16 kernels](../../../runtime/tech/bf16.c), [SME benchmark](../../../bench/smebench.c)

## What the C functions coordinate

- `quant_prepare` prepares an activation block before packed projections. `quant_multiply_many` can then share the rotated int8 activations and their per-group scales across projections with the same input. A common preparation routine keeps the rounding and correction metadata consistent. [Preparation](../../../runtime/native.c#L1046), [projection group](../../../runtime/native.c#L2150)
- `run_pool` dispatches a compute phase. It assigns ranges to the main thread and workers, publishes the job with C atomics and waits for completion. In suitable matrix phases it adjusts future shares using completed work, so the same pool can serve cores with different throughput. [Phase dispatch](../../../runtime/native.c#L1611)
- The generated MoE driver calls `moe_block` to route tokens, group them by expert, and issue reads under the slot budget. Grouping lets a batch reuse the expert weights across its tokens. The C code also waits for pending reads and flushes grouped work before a new batch can reuse the slots. [Generated call](../../../src/lower/general.c#L547), [MoE phase](../../../runtime/tech/moe.c#L308)
