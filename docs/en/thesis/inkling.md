# Follow Inkling layer 8 from checkpoint to token

**English** · [Italiano](../../it/thesis/inkling.md) · [Español VE](../../es-VE/thesis/inkling.md) · [Thesis](README.md)

The published model has 128 experts in layer 8. Suppose the compiler gives expert 3 three numerical levels and removes expert 31. What bytes does the Mac read to generate the next word? The tables emitted for the real 10.91 GB build, before final tuning, give a concrete answer. Layer and expert indices start at zero.

## The checkpoint already describes a program

`model_open` reads the checkpoint. Its recipe binds tensors to the operations that consume them. Inkling stores 24 layers and applies the middle 12 three times, for `6 + 3 × 12 + 6 = 48` visits per token. The compiler’s reference executes this composition with the published weights. For experts the reader decodes NVFP4 or MXFP8 and separates the interleaved gate and up rows. The comparison therefore starts from a checkpoint with its own existing quantization. [Opening the model](../../../src/frontend/model.c#L250) · [Composition](../../../src/frontend/compose.c) · [Source weight decoder](../../../src/frontend/nvfp4.c)

Inside `compile_model`, the quality reference is established before changing the weights. For this MoE the compiler uses measured or cached sensitivity, allocates widths and passes the selection to `quantize_model`. The 12,800 calibration tokens expose the inputs of the projections. The 90 search-panel rows evaluate the assembled candidate. Scoring the same text used for fitting would answer a different question. [Order of calls](../../../src/compile.c#L632) · [Calibration across visits](../../../src/quant/calibrate.c)

## Five entries from a single row

`write_experts` emits `model_experts[layer][id]` in `schedule.h`. Each pair gives a byte offset into the expert file and a format identifier. These five entries come from the same generated row.

| ID in layer 8 | File offset, bytes | Format | Meaning for the next request |
|---:|---:|---|---|
| 0 | 7,531,134,976 | 4-bit | The extent supplies the three projections of this expert. |
| 2 | 4,648,402,944 | 3-bit | The same operations have a different code width per coefficient. |
| 3 | 7,678,214,144 | T1 | Five ternary coefficients fit in a byte, with scales stored separately. |
| 26 | 9,896,607,744 | 2-bit | The kernel consumes the affine 2-bit representation. |
| 31 | 0 | P0 | Format zero excludes the expert. It occupies no weight extent. |

Use the **format field** to detect pruning. A live expert can begin at the very first byte of the file. Offsets depend on this build’s placement order. The router still identifies an expert by its ID if the block moves. [Expert file and table writer](../../../src/lower/lower.c#L108) · [Whole-build width distribution](../../measurements/evidence.md#expert-widths-in-the-linked-inkling-build)

## What is actually in the generated C?

`lower_general` walks operations and their weight bindings. In this build’s `forward.h`, `model_run` contains 48 entries. Three visits name layer 8, with local-attention state indices **7, 17 and 27**. They refer to the same learned coefficients. Keys, values and convolution history belong to the visit. Combining those states would change predictions even if every matrix stayed identical. [Block generator](../../../src/lower/general.c#L261) · [How reuse works](../compiler/weights/matrix-reuse.md)

The generated driver calls functions such as `attention_block` and `moe_block` with the current layer and state references. `runtime_link` compiles the runtime with these headers and embeds the core payload in the read-only Mach-O section `__MODEL,__weights`. Expert weights ship in the adjacent `.experts` file. The program that sequences and executes operations becomes machine instructions. The learned number inside a projection remains a numerical operand, possibly recoded. [Linker and size check](../../../src/emit/link.c#L93) · [Instructions and operands](../hardware/assembly-and-c.md)

One generated call from a later visit to layer 8 makes the boundary visible.

```c
moe_block(&sliding_looped_o13, &w->o13_mlp, r->next, r->next_layer,
          r->layer, b[2], T, b[3], moe_hidden, moe_up, r->plan + 3);
```

Here `r->layer` selects the stored layer, `T` carries the actual number of input rows, and `w->o13_mlp` describes its MoE operands. The arguments carry references and dimensions. The referenced data supplies the learned coefficients. [Generator for forward.h](../../../src/lower/general.c#L453)

## Suppose the router selects expert 3

1. **Selection.** `moe_select` computes sigmoid scores and uses the bias to choose eight IDs. It masks expert 31 before selection. To combine outputs, it normalizes the winners’ sigmoid scores and applies the routing scale. The actual winners depend on the token activation. [Router implementation](../../../runtime/tech/moe.c#L21)
2. **Read.** If expert 3 wins and its data is absent from the slots, `read_slot` reads the extent at the offset above. `t1_unpack` expands gate, up and down in that slot into the layout consumed by the 2-bit kernels. The expansion belongs to the working copy. The file retains its trits. [Read and expansion](../../../runtime/native.c#L2526)
3. **Compute.** `moe_block` coordinates gate and up projections, activation, down projection and weighted accumulation. A ternary projection still performs a product with the current activation. Expert 31 has no gate/up/down extent and never enters the sum. Its router row, bias and metadata still exist. The next visit makes a fresh routing decision. [Expert execution](../../../runtime/tech/moe.c#L308)

## What does this observation establish?

The schedule shows that this compilation **actually emitted** ternary experts and removed others. The initial distribution contained a 955,933,600-byte executable and a 9,951,903,744-byte expert file. The effect on generation requires separate evidence. The C candidate’s code panel reached **+5.531%** perplexity against a +5% limit. This score combines changes throughout the model. Isolating the ternary contribution would require a controlled comparison with the same data and budget. [Panel scores](../../measurements/evidence.md#compilation-with-constrained-memory) · [From candidate to native gate](../measurements/protocol.md)

With an output retained using `--keep-build DIR`, inspect `DIR/schedule.h` for the offsets and formats and `DIR/forward.h` for the visits. To follow the choice of a single coefficient, continue with [calibrating a matrix](../compiler/weights/mixed-precision.md).

---

[Handbook](../README.md) · [Previous · The thesis](README.md) · [Next · Compiler pipeline](../compiler/pipeline.md)
