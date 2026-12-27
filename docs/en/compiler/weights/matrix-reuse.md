# When can C2Si reuse a matrix?

**English** · [Italiano](../../../it/compiler/weights/matrix-reuse.md) · [Español VE](../../../es-VE/compiler/weights/matrix-reuse.md)

One saved matrix can have several consumers. A second, much stronger intervention is to replace two separately learned matrices with a common approximation. To see the difference, start with the references the checkpoint already shares and then follow what the structural probes actually measure.

## Which shared weights reach the executable today?

For tied embeddings, the recipe binds the input embedding and output readout to one learned tensor. Lowering gives those consumers one packed operand. The embedding selects one row and the readout projects a hidden state against all active rows. If `--languages en,it` reduces a separate output head, lowering can omit its unwanted rows. With tied weights, rows outside the reduced readout remain available for embedding.

The tokenizer-only Inkling test retained 122,224 of 200,058 active IDs, including all 60 special IDs. Whole-model savings and quality need a matching build. [Recipe binding](../../../../src/frontend/compose.c) · [Shared operand and row order](../../../../src/lower/general.c#L70) · [Readout lowering](../../../../src/lower/lower.c#L553) · [Tokenizer evidence](../../../measurements/evidence.md#small-fixtures-and-targeted-comparisons)

Inkling already shares weights across visits. Its checkpoint stores 24 layers and visits layers 6–17 three times, for 48 applications per token. The driver references each stored layer's operands on every visit. The visit still executes at its own position in the schedule and has its own state where needed.

`--loop-passes` changes the candidate schedule on supported learned loops. The teacher used for quality and width selection keeps the original pass count. [Application schedule](../../../../src/frontend/compose.c#L393) · [Candidate setup](../../../../src/compile.c#L534) · [Measured checkpoint](../../../measurements/evidence.md#routed-weights-and-trained-loops)

Scheduling can also reuse an input or its transformed copy across projections. Grouped attention projections still have separate learned operands. Finishing an unchanged calibration segment from `--cache` reuses compiler work and emits the same weights. In both cases independently trained matrices keep their own storage. [Attention projections](../../../../runtime/tech/attention.c) · [Calibration cache](../../../../src/quant/calibrate.c) · [Compiler pipeline](../pipeline.md)

## What is the difference between borrowing a matrix and coding its delta?

`sensitivity_measure` tries alternatives on eligible dense matrices. The plain sharing probe uses the preceding layer's matrix in the same role and measures the weighted output error on the current layer's inputs. The estimated KL cost per byte freed can then be compared with the cost of changing an ordinary width. With `MODELC_SENSITIVITY_REPORT=1` the compiler records that result as `shared_vs_bits`. [Sharing probe](../../../../src/analysis/sensitivity.c#L151) · [Replacement report](../../../../src/compile.c#L367)

The delta probe uses a base and a residual. In `delta_ratio` the base `B` is the previous same-role matrix already decoded from its quantized 4-bit anchor. For each row, choose a scalar `a` by weighted least squares and round it to FP16. Quantize the remaining matrix `W − aB` at the anchor width, then measure the reconstruction `aB + Q₄(W − aB)`. [Delta reconstruction](../../../../src/analysis/sensitivity.c#L190)

The probe compares errors at equal coefficient width and leaves out the extra two bytes for each row scale. If `a` is near zero, the residual is essentially `W` and the probe can tie independent quantization without useful sharing. [Delta probe](../../../../src/analysis/sensitivity.c#L185)

## What does the low-rank probe estimate?

`low_rank_ratio` starts from the actual lower-width quantization, 3 bits at the 4-bit anchor, and examines its error `W − Q₃(W)`. It estimates how much an ideal low-rank correction could remove in the input-moment metric, using the tail energy of a weighted SVD. Its rank is capped by the bytes saved moving from 4 to 3 bits, counting two FP16 factors at 2 bytes per element. A dense `1024 × 1024` example frees 131,072 coefficient bytes, enough for rank 32 at that price. This probe reports the estimate. The emitted graph keeps independently quantized operands. [Low-rank estimator](../../../../src/analysis/sensitivity.c#L232) · [Sensitivity result fields](../../../../src/analysis/sensitivity.h)

For one earlier dense 0.5B study, the best recorded low-rank ratio was **2.75×** the error of ordinary bits. On value projections the delta ratios ranged from **0.998× to 1.00×**, with near-zero base coefficients. These are local output-error ratios, with lower values better.

They are separate from the C search and native quality gate. The source also measures removing a whole layer and pruning some FFN neurons, but the lowering uses the original graph for these probes. [Structural probes](../../../../src/analysis/sensitivity.c#L384) · [Reporting and lowering policy](../../../../src/compile.c#L337)

## Has C2Si learned new sharing or merged experts?

An earlier experiment paired the 24 layers of a dense model into 12 shared blocks, kept per-depth state and rank-32 corrections, and trained the result with local reconstruction followed by distillation on teacher predictions. After about 2.05 million training tokens, perplexity was still **+81% in English and +217% in Italian** against the original.

This was an offline training experiment. The C2Si `compile` path uses checkpoint sharing, calibration and repair. Optional dense `--reconstruct on` refits headers and norm gains on a dense block with its codes fixed, without turning it into a shared block. [Dense reconstruction](../../../../src/quant/block.c) · [Compile pipeline](../pipeline.md)

The expert merge experiment compares outputs on sampled tokens, aligns intermediate channels and measures replacing an expert with a candidate partner. It is an analysis in the expert code and test harness. Lowering still writes separate extents for surviving experts. The integrated P0 path instead removes an eligible expert and allows the router to choose a different top-K set. [Expert merge probe](../../../../src/quant/experts.c#L589) · [Probe harness](../../../../tests/test_moe_small.c) · [Expert eligibility and measured counts](experts.md)

## A rewrite that actually moves a coefficient

In an eligible dense layer let `u` be the activation after division by its RMS, and `g` the learned per-channel gain. A following projection computes `y = W (g ⊙ u)`. Multiplying column `j` of `W` by `g[j]` gives a matrix `W′` such that `y = W′u` in exact arithmetic. For a row `[2, −1]`, gains `[3, 0.5]` and normalized input `[1, 2]`, both arrangements give 5. The transformed row is `[6, −0.5]`.

In the source, `scale_columns` does that multiplication, and `fold` sets the gains to one. The division by the RMS of each incoming token still has to run. The new row has a different range, so rounding it to a few bits can give a different error. `fold_norms` considers the consumers together (Q/K/V or gate/up) and accepts the rewrite when the weighted sensitivity estimates predict an improvement.

The ordinary MoE allocation skips it because the router also consumes the normalized input. This moves learned information between numerical operands before packing. [Column rewrite](../../../../src/reference/reference.c#L162) · [Decision and consumers](../../../../src/compile.c#L222)

---

[Handbook](../../README.md) · [Previous · Expert allocation](experts.md) · [Next · Prefill and decode](../../runtime/decode-and-prefill.md)
