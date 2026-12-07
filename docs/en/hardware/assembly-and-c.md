# Assembly and C

**English** · [Italiano](../../it/hardware/assembly-and-c.md) · [Español VE](../../es-VE/hardware/assembly-and-c.md)

The [compiler pipeline](../compiler/pipeline.md) follows Qwen2.5-0.5B's first query matrix into `weights.bin` and its byte offset into `schedule.h`. The generated C tells the program when to take that matrix and which other matrices share its input. The **shared kernel** controls how to unpack the data and which Arm instruction consumes each vector. The emitted driver and the kernel compile together, with shapes and layout information available to Clang.

## From packed bytes to four results on NEON

Take four rows of that query matrix and 64 input columns. In the compact format, the four rows share one tile. It starts with four FP16 row units. Each 64-column group has four scale bytes, four offset bytes and interleaved weight codes.

A 16-byte vector after unpacking spans four adjacent columns in all four rows. In a 4-bit example, the stored codes are unsigned nibbles. The scale and offset distinguish a stored code from the numerical weight it represents. [Tile layout](../../../src/quant/quant.h) · [Unpacking and dot product](../../../runtime/native.c#L1084)

`attention_layer` passes Q, K, and V to `quant_multiply_many` with the same normalized input. On the NEON path, `quant_prepare` applies the matching Hadamard rotation and prepares signed int8 activation bytes and per-group scales once for those projections. `quant_tile` uses `vusdotq_laneq_s32`, the Arm I8MM `USDOT` intrinsic. Each lane accumulates four unsigned weight codes times signed activation bytes into one int32 row sum. The C epilogue applies the group scales, offset and correction terms and accumulates the projection in FP32. That is why the payload uses interleaved rows. A vector load supplies operands for four outputs without a horizontal reduction over them. [Q/K/V call](../../../runtime/tech/attention.c#L681) · [Activation preparation](../../../runtime/native.c#L1046) · [Shared projection entry](../../../runtime/native.c#L2150)

Table-format matrices store one shared signed level table and one scale per row. Compact matrices have separate headers for each row and group. The NEON table kernel expands codes with `TBL`, then uses signed `SDOT`. `MODELC_TABLE=1` offers eligible dense matrices this format during allocation. The format is meaningful only when the allocated plan actually selects it. [Table packing](../../../src/quant/quant.h) · [Table kernels](../../../runtime/tech/table.c)

## What SME changes on Apple M4

With compatible shapes and enough tokens, `quant_multiply_many` can select an SME prefill path. Its panel operands are signed int8 or int16. `SMOPA` builds int32 sums in the ZA matrix accumulator while a 32-row weight panel is reused across a tile of prompt positions. Conversion and scaling still matter.

The fused path prepares a span of a panel, multiplies it, and accumulates the scaled sums in temporary storage owned by the worker. Use `MODEL_SME_FUSED=0` to choose the separate panel path on a compatible build. [SME dispatch](../../../runtime/native.c#L2062) · [Fused SME kernels](../../../runtime/tech/sme_fused.c)

On the fused, narrow 4-bit table path, `LUTI4` can expand the packed codes directly using the matrix's shared levels in ZT0. A normal compact tile has row- and group-specific headers, so one such lookup table cannot reproduce its operand conversion directly. With `MODEL_SME_LUTI=0`, the table path uses its ordinary expansion instead.

For small inputs or unsupported matrix shapes the common projection entry can take the NEON path. Copies of the compact coefficients remain the same on disk when a runtime flag changes the route. [LUTI4 implementation](../../../runtime/tech/sme_fused.c) · [Shape checks](../../../runtime/native.c#L2150)

The BF16 products used by Inkling provide a separate example. The exact path widens BF16 weights and keeps FP32 activations, using NEON FP32 FMA or SME FP32 outer products. With weight 1 and activation `1 + 2^-8`, rounding the activation to BF16 would turn it into 1. The FP32 product retains the input.

This is a concrete reason to keep the arithmetic even if a lower-precision instruction is available. The readout is another practical boundary. The packed SME entry excludes `INPUT_READOUT`. [BF16 kernels](../../../runtime/tech/bf16.c) · [Readout restriction](../../../runtime/native.c#L2150)

## Where C and inline assembly fit

- `quant_multiply_many` selects a kernel route and forms work units over output rows. Short one-token phases may run on the main thread. The regular pool path amortizes dispatch across larger phases. [Projection dispatch](../../../runtime/native.c#L2150)
- `run_pool` assigns ranges and uses C atomics to publish work and observe completion. Idle workers use the generated `model_plan` to look ahead to some known matrices. Inline `prfm` makes the prefetch request and `yield` is used during short waits. `MODEL_POOL_WFET=1` opts into a bounded wait experiment on hardware with WFxT. [Pool and prefetch](../../../runtime/native.c#L1611) · [Wait setup](../../../runtime/native.c)
- `moe_block` cannot know its operand addresses from the prefetch plan alone. It routes the current tokens, groups them by selected expert, issues the reads and waits before touching a pending slot. It flushes grouped work before a new batch can reuse those slots. [Expert scheduling](../../../runtime/tech/moe.c#L308) · [Expert reads](../../../runtime/native.c#L2676)

The current native runtime checks for Arm I8MM at startup. The compatible M2 and M3 targets lack the M4's SME2 path and can still use NEON. An eligible dense schedule can use full or split Metal prefill. A layer table-format matrix or Q/K normalization can exclude that Metal driver. On a supported Inkling schedule, `MODELC_METAL_HYBRID=1` at link and `MODEL_PREFILL=hybrid` with a nonzero `MODEL_HYBRID_OPS` at execution enable selected operations while the CPU manages state.

`info` reports the emitted capabilities. Kernel-only throughput is evidence about the instruction and layout; model speed still includes attention, transfers and synchronization. [CPU and Metal rules](../../../src/lower/lower.c#L248) · [Execution units](execution-units.md) · [Kernel benchmark](../../../bench/smebench.c)

---

[Handbook](../README.md) · [Previous · Execution units](execution-units.md) · [Next · Memory and energy](memory-and-energy.md)
