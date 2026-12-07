# What happens to a weight

**English** · [Italiano](../../../it/compiler/weights/mixed-precision.md) · [Español VE](../../../es-VE/compiler/weights/mixed-precision.md)

A checkpoint contains matrices, small learned parameters and configuration. The recipe identifies their roles. For a dense model, the automatic allocator can choose 3, 4, 5 or 6 bits per matrix. For a routed expert it normally chooses 2, 3 or 4 bits for the expert together. The word “4-bit” describes the stored coefficients. Scales, offsets, padding, other parameters and the executable itself also occupy space.

## Follow one projection

1. A calibration pass measures the inputs to the projection. Errors along directions that strongly influence its output can matter more than numerically similar errors elsewhere.
2. On eligible matrices, a signed block Hadamard transform rotates the weight rows. The inference kernel applies the corresponding transform to its input. The change of basis helps distribute large coefficients before rounding.
3. GPTQ chooses small integer codes and propagates the effect of rounding into columns still to be fitted. The compiler repairs group scales and offsets with the codes fixed. In the compact layout, groups span 64 columns and four rows share a tile. Scales and offsets let the runtime reconstruct values locally during a product.
4. Lowering records where to find that block and which kernel can consume it. A tied embedding and head share a packed matrix. A separate embedding uses lookup-specific calibration. Eligible dense matrices can also use learned tables of levels, opt-in through `MODELC_TABLE=1`.

## Where the transformation stops

Norm folding can absorb a measured dense RMSNorm gain into the next projection. On Inkling, learned routing, convolution and residual-controller parameters have their own BF16 or float representations. Its trained repeated layers use one stored copy. Cross-layer substitution and low-rank residual coding have been evaluated as sensitivity probes. General merging of trained experts remains a research proposal. The emitted schedule and driver become instructions. The packed coefficients stay in the weight payload.

[Quantizer and layout](../../../../src/quant/quant.c) · [Calibration](../../../../src/quant/calibrate.c) · [Sensitivity probes](../../../../src/analysis/sensitivity.c) · [Engineering notes](../../../design/weight-transforms.md)
