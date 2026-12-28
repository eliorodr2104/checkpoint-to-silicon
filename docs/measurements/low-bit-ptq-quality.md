# Low-bit post-training quantization: what buys quality per bit

28 December 2026, M4 with 16 GiB. Everything here is post-training: no gradient, no retraining. Real weights only:
Qwen2.5-0.5B-Instruct complete, the experts of Qwen4-35B-A3B (layers 4 and 12) and of NemoChonk-Nano-95B-A7B (layer 6).
[Recorded runs, experts and formats](low-bit-ptq-quality.json) (some exploratory runs noted in the text, such as English/Italian-only compensation, prior 1,024, and kernel micro-timings, are summarized directly here; the 0.60 vs 0.72 ratio applies to Qwen4 only, while Nano reads 0.28–0.39 with the flag vs 0.50–0.60 without).

KL is nats per token against the FP32 model on 9,198 held-out tokens per domain. It is the figure to read: perplexity
moves with luck at these sizes. Repeating a run with 1% more or less damping moves the five-domain KL by up to 3.4% and
English and Italian by up to 5.3%, so smaller differences are noise.

## Outcome

Two opt-in compiler flags, off by default. Neither changes the codes' layout, the file size or the runtime.

- `MODELC_COMPENSATE=1` moves each matrix, before quantizing it, to the closed-form least-squares answer that undoes the
  error of what was quantized before it. An expert's `down` is fitted on that expert's own hidden units.
- `MODELC_JOINT_REFINE=K` alternates codes and headers after GPTQ. It now covers ternary as well as 2 to 4 bits.

The first is worth about 0.4 bit per weight on the 0.5B over five domains, 0.1 to 0.2 on English and Italian, and up to 0.4
on the Nano's experts. Four-bit quality at 2 to 3 bits per weight is still out of reach.

### Before and after on the 0.5B

Before: the compiler's defaults. After: `MODELC_COMPENSATE=1`. Effective bits count codes, scales, offsets and row units.

| Format | Effective bits per weight | KL, mean of five domains | KL, English and Italian | CPU s |
|---|---:|---:|---:|---:|
| 1 bit ¹ | 1.96 (1.08 in the layers) | 4.372 → **2.157** (×0.49) | 4.322 → 1.910 (×0.44) | 496 → 628 |
| Ternary ² | 2.82 (2.46 packed five to a byte) | 2.227 → **1.021** (×0.46) | 1.575 → 0.942 (×0.60) | 533 → 1,774 |
| 2 bits | 2.27 | 1.227 → **0.650** (×0.53) | 0.950 → 0.645 (×0.68) | 403 → 1,414 |
| t3, 8-level table | 3.02 | 0.321 → **0.183** (×0.57) | 0.210 → 0.166 (×0.79) | 1,315 → 2,142 |
| 3 bits | 3.27 | 0.260 → **0.160** (×0.61) | 0.167 → 0.137 (×0.82) | 406 → 1,147 |
| 4 bits | 4.27 | 0.0755 → **0.0418** (×0.55) | 0.0373 → 0.0325 (×0.87) | 466 → 1,315 |

¹ Laboratory format, one scale byte per 128 weights: the runtime has no 1-bit kernel. Both sides use 8 calibration rows per
domain. ² 1-bit and ternary keep the tied embedding and head, 28% of the weights, at 4 bits.

| Format | Perplexity change, English / Italian / code / mathematics / reasoning, before | After |
|---|---|---|
| 1 bit | +10,931 / +24,723 / +28,700 / +4,368 / +4,065% | +656 / +872 / +1,555 / +795 / +395% |
| Ternary | +305 / +797 / +4,073 / +770 / +551% | +148 / +216 / +267 / +164 / +68% |
| 2 bits | +139 / +251 / +801 / +125 / +108% | +74 / +127 / +116 / +60 / +32% |
| t3 | +17.0 / +32.0 / +58.6 / +13.0 / +15.9% | +12.3 / +22.4 / +19.3 / +16.2 / +5.3% |
| 3 bits | +14.6 / +26.2 / +44.7 / +2.1 / +15.0% | +11.8 / +18.2 / +16.3 / +15.0 / +3.9% |
| 4 bits | +4.3 / +5.0 / +9.0 / −0.5 / +1.9% | +2.5 / +4.6 / +3.9 / +2.9 / +0.9% |

Mathematics loses perplexity at 3 and 4 bits while its KL falls by a third to a half: the default's small perplexity change
there is a cancellation, not a closer model.

Part of the gain is the calibration set. With the flag a dense model is fitted on the five-domain rows of the MoE path (32
rows of 512 tokens per domain) instead of 76 English and Italian rows of 256. At 3 bits the rows alone give 0.196 and the
correction takes it to 0.160 (×0.81). At 2 bits, on equal rows, the correction is worth ×0.74. On English and Italian
rows only it made the other domains worse, which is why the flag changes both. The CPU time grows mostly with the rows:
the correction itself adds 15%.

### Experts with their real weights

Squared output error on held-out tokens over the output's power, geometric mean over the experts, against the same width
with both flags off. `MODELC_MOE_PRIOR=2048` with the flags, the default 4096 without.

| Experts | Flags | 4 bits | 3 bits | 2 bits | Ternary |
|---|---|---:|---:|---:|---:|
| Qwen4 layer 4, 8 experts | `COMPENSATE=1` | ×0.90 | ×0.88 | ×0.87 | ×0.86 |
| | and `JOINT_REFINE=1` | ×0.86 | ×0.84 | ×0.81 | ×0.79 |
| Qwen4 layer 12, 8 experts | `COMPENSATE=1` | ×0.95 | ×0.95 | ×0.93 | ×0.93 |
| | and `JOINT_REFINE=1` | ×0.92 | ×0.91 | ×0.89 | ×0.88 |
| Nano layer 6, 16 experts | `COMPENSATE=1` | ×0.75 | ×0.69 | ×0.59 | ×0.57 |
| | and `JOINT_REFINE=1` | ×0.73 | ×0.65 | ×0.56 | ×0.54 |
| Nano, an eighth of the tokens | both | ×0.59 | ×0.62 | ×0.71 | ×0.75 |

The whole of Nano's layer 6 with the production code: all 512 experts, error of the layer's output on 15,360 held-out tokens
over its power.

| Flags | 4 bits | 3 bits | 2 bits |
|---|---:|---:|---:|
| Both off | 0.00055 | 0.00184 | 0.00933 |
| `COMPENSATE=1` | | 0.00136 (×0.74) | 0.00531 (×0.57) |
| and `JOINT_REFINE=1` | 0.00045 (×0.82) | 0.00131 (×0.71) | 0.00509 (×0.55) |

Quantizing an expert takes 1.6 to 2.0 times the CPU with the first flag and 2.6 to 2.8 times with both.

Qwen4's originals are not on this disk: its four-bit experts, every code dithered inside its cell, stand in for them. They
were fitted on 80 of the build's 160 calibration rows, and at 3 and 4 bits the gain shrinks with more tokens.

## How the correction works

The original model runs beside the quantized one on the calibration rows. With `x` an input of the original, `x̂` the
quantized model's, `H = E[x̂x̂ᵀ]` and `r = 0.3 (1 + inputs / samples) mean diag H`:

- `q`, `k`, `v`, gate and up should answer on `x̂` as they did on `x`: `W* = W + W E[(x − x̂)x̂ᵀ] (H + r)⁻¹`.
- `o` and `down` write to the residual stream, so they take out everything it has accumulated: with `e` the original
  stream after the write less the quantized one, `W* = W + E[e x̂ᵀ] (H + r)⁻¹`.
- A routed expert corrects its own `down` on its own tokens and needs no second model.

GPTQ then quantizes `W*` against `H`. [GPTAQ](https://arxiv.org/abs/2504.02692) and
[QEP](https://arxiv.org/abs/2504.09629) publish the first formula with each operation's own output as the target. I found
no paper that aims the writes at the whole stream.

An expert's `down` used to be quantized against its input moment shrunk toward the pool of all experts' down inputs. Unit
`i` of one expert has nothing to do with unit `i` of another, so that pool is an arbitrary covariance. The covariances now
shrink to zero and the powers to their mean. This alone, at a prior of 1,024, gives ×0.82, ×0.80 and ×0.83
at 4, 3 and 2 bits on the Nano and ×0.90 to ×0.95 on Qwen4.

The bound decoder (Qwen4, Nano) gets only the part inside each expert. Its attention, shared expert and router are not
corrected. Holding the target inside the layer, with no second stream, keeps 93% of the gain on five domains and 75% on
English and Italian on the 0.5B at 2 bits (KL 0.757 without the flag, 0.572 inside the layer, 0.557 complete). An extension
of the bound path can therefore run the original layer on the quantized state and needs no new input to the staged build.

The looped hybrid (Inkling) is not corrected: the flag gives the same bytes there. `--reconstruct on` is refused with the
flag, because it pulls each block back to its own output (KL ×1.11 at 2 bits).

[Dense pass](../../src/quant/calibrate.c#L1496) · [Expert pass](../../src/quant/experts.c#L411) ·
[Solve](../../src/quant/quant.c#L1331) · [Refinement](../../src/quant/quant.c#L972) ·
[Regression](../../tests/test_compensate.c)

## Formats

Held-out amplitude error over layers 3, 12 and 21 of the 0.5B. "Saved" is the bits per weight today's format needs for the
same error, less the bits this one takes. A gain in this column is in the weights' error; the full-model check is below.

| Format | Bits per weight | Error | Saved | NEON, weights/ns ³ |
|---|---:|---:|---:|---:|
| Today: ternary, 2, 3, 4 bits | 2.27, 2.27, 3.27, 4.27 | 0.2075, 0.1574, 0.0787, 0.0390 | −0.40, 0, 0, 0 | 82.8, 82.8, 45.7, 81.8 |
| 1 bit, scale per 128, symmetric | 1.08 | 0.3172 | +0.18 | |
| 1 bit, `{α, β}`, per 64 | 1.27 | 0.3166 | −0.01 | |
| Ternary, five to a byte, scale per 128 | 1.67 | 0.2124 | +0.17 | |
| 4 Lloyd-Max levels, scale per 64 | 2.14 | 0.1571 | +0.13 | 65.7 |
| 8 Lloyd-Max levels, scale per 64; row unit only (t3) | 3.14; 3.02 | 0.0776; 0.0859 | +0.15; +0.12 | 39.0 |
| 9 and 11 levels, Lloyd-Max | 3.34, 3.64 | 0.0689, 0.0559 | +0.12, +0.11 | |
| 16 Lloyd-Max levels, scale per 64; row unit only (t4) | 4.14; 4.02 | 0.0379; 0.0446 | +0.17; +0.06 | 74.1 |
| **Pairs, 16 entries, row unit only** | **2.02** | **0.1590** | **+0.24** | **88.0** |
| Pairs, 8, 32, 64 entries, row unit only | 1.52, 2.52, 3.02 | 0.2282, 0.1127, 0.0814 | +0.21, +0.23, +0.20 | 41.6 at 64 |
| Four weights in 256 entries, scale per 128 | 2.08 | 0.1431 | +0.33 | **22.2** |
| Four weights, two tables of 16 added | 2.08 | 0.1506 | +0.25 | 75.2 |
| D4 lattice, 256 points | 2.08 | 0.1502 | +0.26 | as 256 entries |
| E8 lattice, 65,536 points ⁴ | 2.08 | 0.1719 against 0.1942 | +0.37 | 645 s per matrix to search |

³ One performance core, weights in cache, other work on the machine. The tables were timed with a scale byte per 64
columns, so with the row unit only they are no slower. A quieter repeat gave 3 to 12% more to all, and pairs and today's 2
bits tied at 92. ⁴ 32 rows of three matrices, with its own baseline.

With the correction on, 8 rows per domain and the word at 4 bits:

| Format | Bits in the layers | KL, five domains | KL, English and Italian | Bits saved ⁵ |
|---|---:|---:|---:|---:|
| 2 bits, no flag | 2.27 | 0.757 | 0.950 | |
| 2 bits | 2.27 | 0.557 | 0.608 | 0 |
| 2 bits and `JOINT_REFINE=1` | 2.27 | 0.547 | 0.590 | +0.01 |
| 4 Lloyd-Max levels, scale per 64 | 2.14 | 0.565 | 0.631 | +0.11 |
| Pairs, 16 entries, one codebook for all, scale per 64 | 2.14 | 0.517 | 0.565 | +0.19 |
| **Pairs, 16 entries, own codebook, row unit only** | **2.02** | 0.593 | 0.654 | **+0.20** |
| Pairs, 32 entries, one codebook for all, scale per 64 | 2.64 | 0.264 | 0.267 | +0.23 |
| Pairs, 32 entries, own codebook, row unit only | 2.52 | 0.315 | 0.323 | +0.21 |
| 3 bits | 3.27 | 0.162 | 0.151 | 0 |
| 3 bits and `JOINT_REFINE=1` | 3.27 | 0.159 | 0.150 | +0.02 |
| 8 Lloyd-Max levels, scale per 64 | 3.14 | 0.156 | 0.143 | +0.16 |
| Pairs, 64 entries, one codebook for all, scale per 64 | 3.14 | 0.141 | 0.127 | +0.24 |
| Pairs, 64 entries, own codebook, row unit only | 3.02 | 0.179 | 0.169 | +0.17 |

⁵ Against the line through today's 2 and 3 bits with the correction on, in log KL. One bit divides KL by 3.4 and the noise
is about 0.03 bit. So on a dense model the joint refinement is within noise, and pairs keep in KL most of what they save in
the weights.

Eight entries, at 1.52 bits, give a KL of 1.429 (1.393 on English and Italian) against 0.999 (1.099) for ternary, which takes
2.27 bits in today's layout. By the same line extended below 2 bits they save nothing on five domains and 0.16 bit on
English and Italian.

## Verdicts

| Direction | Verdict | Measured |
|---|---|---|
| 1. Layer mean or centroids of the experts | **No** | Qwen4, layers 0, 5, 12, 20, 30, 39: the mean explains 0.39% of up and down and at most 0.75% of gate, and independent matrices give 0.39%. With 4 to 64 centroids or directions the gain stays at the independence floor, under 0.003 bit per weight. The most similar pair of experts has cosine 0.004 to 0.027 |
| 2. Lloyd-Max levels | **Small**, no new kernel at 3 and 4 bits | 0.5B with the correction: +0.11 bit with 4 levels, +0.16 with 8. The tables t3 and t4 already are this format with the row unit only |
| 3. Lattices and vector codebooks | D4, E8 and 256 entries **no**; **pairs yes** | The 256-entry table saves 0.33 bit and decodes at a quarter of the speed. Pairs decode as fast as 2 bits today |
| 4. Asymmetric 1 bit, protected channels, radix packing | **No**; ternary packing small | `{α, β}` returns −0.01 bit. Protecting 0.5, 1, 2 and 4% of the channels at 8 bits is worth 0.024, 0.051, 0.101 and 0.189 bit and costs 0.040, 0.080, 0.160 and 0.320. Five trits to a byte with one scale save 0.14 to 0.17 bit |
| 5. Everything stacked | Closes half of the gap to 4 bits | 0.5B, five-domain KL: 3 bits close 54% of the distance to today's 4 bits, 2 bits 50%, ternary 56% |

Also measured and dropped, held-out amplitude unless noted:

| Idea | Result |
|---|---|
| Signs before the Hadamard (`DH`) instead of after | ×1.000, 0.998, 1.000, 1.001 at ternary, 2, 3, 4 bits on the 0.5B; ×1.05, 1.02, 0.96, 0.97 in squared error on the Nano. The gain on synthetic correlated weights does not appear in real ones. Full model at 2 bits: KL ×1.02, English and Italian ×1.05 |
| All columns mixed, instead of blocks of 128 ([Bonsai 2](https://github.com/PrismML-Eng/Bonsai-demo/blob/main/bonsai-2-27b-whitepaper.pdf) rotates blocks of 512 to 4,096) | KL ×1.03, 1.00 and 1.01 at ternary, 2 and 3 bits, English and Italian ×0.97, 0.98 and 0.96: noise. With no rotation ×1.50 at 2 bits and ×1.30 at 3 |
| Whitening rotation | Attention ×0.54 to ×0.75, but the transform is as large as the matrices; gate and up ×0.93 to ×0.97 |
| Scales on the output columns (D2Quant, RoleQ) | `o` ×0.96 to ×0.99, `down` ×0.98 to ×1.00; Qwen4 experts under 0.04 bit |
| Header search, wider clips, iterated grid | ×0.99 to ×1.00 |
| Act-order by whole groups of 64 | ×0.99 on the 0.5B, ×0.99 to ×1.01 on Qwen4 experts |
| Error metric of the next operation | promised 0.1 to 0.4 bit, the model's KL moved ×1.009 |
| Sample-aware damping (Ledoit–Wolf) on dense matrices | ×0.998 to ×1.001 |
| Refit of headers and norm gains after quantization (`--reconstruct on`) | At 2 bits the blocks' held-out error falls ×0.86 and the model's KL rises ×1.08 (English and Italian ×0.98). On five-domain rows ×1.04. After the flag ×1.11; aimed at the original's stream ×2.5, or ×1.5 with each token weighed by its stream norm |
| Each token weighed by its stream norm in the correction | KL ×1.00, although the first token of a row holds 82 to 99% of `down`'s input power in layers 2, 3 and 21 |

## Qwen4 projection

Estimates. The sensitivity table that produced the shipped plan, with the measured expert ratios (mean of layers 4 and 12),
allocated again to the plan's own predicted KL of 0.097. The same script prices the shipped plan at its real 14.78 GB.

| Experts | At the same predicted KL | At 12 GB | At 10 GB |
|---|---:|---:|---:|
| Today | 14.76 GB, 3.67 bits | 0.137 | 0.258 |
| `COMPENSATE=1` | 13.69 GB, 3.40 | 0.126 | 0.235 |
| and `JOINT_REFINE=1` | **13.31 GB, 3.31** | 0.120 | 0.222 |
| and pair codebooks, with a new kernel | 12.96 GB, 3.22 | 0.111 | 0.181 |

So 1.5 GB of the 14.8 can go at today's quality, 1.8 GB with the pair kernel. At 2.6 bits per weight (10.5 GB) the predicted
KL nearly doubles. Experts at 2.6 to 3.1 bits with four-bit quality need another source of gain than the ones tried here.

The Nano has no sensitivity table on this disk. By the whole-layer errors above the two flags are worth 0.17 bit at 4 bits,
0.2 to 0.3 at 3 and 0.37 at 2, and one bit of all its experts is 11.3 GB: an estimate of 2 to 4 GB of a 48 GB build at equal
error.

The sensitivity table prices errors on the calibration tokens. With the flags those run at 0.60 of the held-out error, against
0.72 without, so predictions from two tables made with different flags do not compare. Only the gate does.

## Pair codebooks: the format worth a kernel

Two weights share a 4-bit code into 16 pairs of int8. The codebook is fitted per matrix by weighted k-means, GPTQ runs over
pairs, and only the FP16 row unit remains. On the 0.5B it takes 11% fewer bytes than 2 bits for a KL of 0.593 against 0.557,
which is 0.20 bit saved at equal KL.

- **Quantizer, as measured.** Rotate as today, then two passes of three steps, with `u` GPTQ's factor. Codebook: 12 rounds of
  k-means on up to 2^18 of the matrix's pairs, each over its row's scale (the root mean square in the first pass, the fitted
  scale in the second) and weighted by `(scale / u_ii)²`. Codes: GPTQ two columns at a time, the row's scale at its root mean
  square weighted by `1 / u_ii²`; with `B` the 2 × 2 diagonal block of `u` and `v` the pair's value now, the entry `c` is the
  one with the least `‖(v − scale c) B⁻¹‖`, and that vector times the two rows of `u` leaves the columns that follow. Scale:
  its least-squares fit under `H` with the codes fixed. The entries stayed FP32: as int8 they should add about 0.03% to the
  squared error (estimate). One codebook of the unit Gaussian for every matrix costs 0.02 bit more in the weights' error and
  would drop the prefix.
- **Layout.** Tag `WEIGHT_TABLE | 2`. Prefix 32 bytes, 16 pairs. Panels of 32 rows: 64 bytes of units, then 32 bytes for each
  4 columns, two nibbles per row, nibble `i` for columns `4q + 2i` and `4q + 2i + 1`. 2 + 16 / columns bits per weight.
- **SME.** Load the 16 pairs in ZT0, one per 32-bit entry. One 64-byte load covers eight columns of a panel, and `svluti4_lane_zt_u16(0, c, 0..3)`
  gives the four SMOPA operands: as many table reads per operand as t4 (`fused_span_luti4`,
  [sme_fused.c](../../runtime/tech/sme_fused.c#L204)). Row middle 0.
- **NEON.** Split the activations once into even and odd columns. Then each 16 bytes, 64 weights, take two TBL on the first
  elements, two on the second and four SDOT. With a zero-mean codebook there is no centered correction.
- **Code.** `quant_row_bytes` and `matrix_bytes` ([native.c](../../runtime/native.c#L1085)), `table_block`, `table_rows`,
  `table_lookup` and `table_span` ([table.c](../../runtime/tech/table.c#L38)), one case in `fused_unit`
  ([sme_fused.c](../../runtime/tech/sme_fused.c#L296)). An expert descriptor keeps `down` in three bits
  ([expert_format.h](../../runtime/expert_format.h#L8)): mixed widths need a new projection version.
- **Not measured.** The SME kernel, the panel layout on NEON and Metal.

On Qwen4's experts with the correction on, 16 pairs at 2.01 bits match today's 2-bit format at 2.26 (×0.88 and ×0.93 of
today's error against ×0.87 and ×0.93), and 8 pairs at 1.51 bits match today's ternary (×1.00 and ×1.06), which on the 0.5B
they do not. Because four-bit experts dominate the current plan, the file shrinks by only 0.35 GB. The format pays in plans
under 3 bits.

## Checks

With both flags off the 11 lowered fixtures (dense, MoE at each mixed width, looped, tables) are byte-identical to `5ce8996`.
Each setting has its own name in `quant_factor_variant`, which enters every calibration, sensitivity and receipt key. A
staged build refuses to continue a stage made with other flags: 16 of 16 combinations. With the flags on, staged and ordinary
builds of the tiny Qwen4 fixture give the same bytes.

To repeat the 3-bit rows, with `BITS.json` setting every matrix to 3 (note: default commands evaluate English and Italian only; the five-domain columns use `--languages en,it,code,math,reasoning`, which also prunes the vocabulary):

```sh
build/c2si quantize data/models/qwen2.5-0.5b-instruct BITS.json --corpora data/corpora
MODELC_COMPENSATE=1 build/c2si quantize data/models/qwen2.5-0.5b-instruct BITS.json --corpora data/corpora
```
