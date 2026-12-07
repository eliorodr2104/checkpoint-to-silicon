# What happens to a weight?

**English** · [Italiano](../../../it/compiler/weights/mixed-precision.md) · [Español VE](../../../es-VE/compiler/weights/mixed-precision.md)

Follow one output row of a projection. The compiler has to decide how many bits the row can afford, how to encode it, and how the runtime can recover its contribution to a token. Those are three separate decisions.

## What does the compiler choose?

The recipe identifies matrices, small learned parameters and shared weights in the checkpoint. Automatic dense allocation offers compact 3-, 4-, 5- and 6-bit matrices. The MoE allocator normally offers 2, 3 or 4 bits for all three projections of a routed expert together. A 4-bit weight is a coefficient code. Scales, offsets, row headers, expert alignment, other parameters and the executable contribute to the total size. [Recipes](../../../../src/frontend/recipes.c) · [Packed formats](../../../../src/quant/quant.h) · [Expert widths](experts.md)

Dense sensitivity measures how replacing a matrix changes held-out predictions. A 4-bit anchor and weighted output errors can estimate other widths. The allocator compares estimated quality cost plus a price per byte, raises the price until the plan fits, then uses spare bytes for the upgrades that buy the largest estimated gain per byte. [Sensitivity and anchors](../../../../src/analysis/sensitivity.c#L307) · [Allocation](../../../../src/quant/quant.c#L1438)

`--bits` supplies the widths explicitly. The compact packer supports 2, 3, 4, 5, 6 and 8 bits on eligible shapes. `MODELC_TABLE=1` also offers 3- and 4-bit tables to dense automatic allocation. Their codes index one learned level table per matrix, multiplied by an FP16 row unit. [Report and CLI](../../../../src/compile.c)

## How is one projection fitted?

1. **Collect its inputs.** `second_moment` measures the average outer product `H = mean(x xᵀ)`. A row error `e` is judged by `e H eᵀ`, the mean squared output error for those inputs. In sequential calibration, later operations see the outputs of the weights already quantized. The readout uses final hidden states from the reference. A separate input embedding uses an identity moment because its source inputs are one-hot. A tied embedding and readout share one packed matrix. [Second moment](../../../../src/quant/quant.c#L1101) · [Sequential calibration and head](../../../../src/quant/calibrate.c) · [Shared readout storage](matrix-reuse.md)
2. **Change basis.** `rotation_make` creates a signed, normalized block Hadamard transform. The quantizer rotates the weight rows and the input moment. The runtime applies the matching transform to projection inputs. In exact arithmetic, rotating both sides preserves the product. Rounding the rotated weights gives a different approximation and spreads large coefficients over a block. [Rotation and preparation](../../../../src/quant/quant.c#L21) · [Runtime projection](../../../../runtime/native.c)
3. **Choose codes, then repair their grids.** `gptq` uses the damped input moment to feed the error from each rounded column into columns yet to be processed. `repair` fits slopes and offsets with those integer codes fixed and keeps a result only when its error improves after rounding the headers. The quantized C reference decodes and reverses the weight rotation, then rounds the values to FP16. Native products consume the packed codes. [GPTQ and repair](../../../../src/quant/quant.c#L429) · [Reference decode](../../../../src/quant/quant.c#L738)

## How do the bytes represent a number?

Compact groups cover 64 columns, with four rows stored together. Each row has an FP16 unit. Each row within a group has an unsigned scale byte and a signed zero byte. `pack_matrix` stores the headers and coefficient codes.

The mathematical value in the rotated basis is `(code − 0.5 × zero_byte) × (fp16_row_unit × scale_byte)`. If the row unit is `1/64`, the scale byte is `8`, the zero byte is `3` and the code is `5`, the value is `(5 − 1.5) / 8 = 0.4375`. [Unpacking](../../../../src/quant/quant.c#L1215)

In a 4-bit tile, a group of four rows contains 128 code bytes plus 8 group header bytes. The four FP16 row units add 8 bytes once per tile for all its column groups. [Packing](../../../../src/quant/quant.c#L1141)

## Which choices belong to scheduling and quality checks?

Width allocation chooses storage. GPTQ fits that storage from the inputs. Lowering records offsets and formats and generates the forward driver. Runtime selection can then choose compatible NEON, SME or Metal paths and different input precisions. The packed coefficients stay in the weight payload. KV formats and activation or accumulation types are independent of the stored coefficient width. [Lowering](../../../../src/lower/general.c) · [Pipeline](../pipeline.md) · [Execution paths](../../runtime/decode-and-prefill.md)

For eligible dense layers, sensitivity can select folding RMSNorm gains into the following projections. Inkling keeps BF16 router and controller products and float norms, router bias and convolution taps. Trained loops share their stored layer operands. Cross-layer substitution and factorization remain probes, with their own measurements. The C search tests the resulting candidate.

Native acceptance tests the linked binary on the served panels, with prefill and decode coverage reported separately. [Norm-fold choice](../../../../src/compile.c#L222) · [Inkling parameter storage](../../../../src/lower/general.c#L40) · [Reuse and experiments](matrix-reuse.md) · [Measurement protocol](../../measurements/protocol.md) · [Engineering notes](../../../design/weight-transforms.md)

---

[Handbook](../../README.md) · [Previous · Compiler pipeline](../pipeline.md) · [Next · Expert allocation](experts.md)
