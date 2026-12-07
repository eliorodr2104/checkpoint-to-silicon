# Weight transformations

`c2si compile` reads a checkpoint, chooses weight formats, calibrates the selected
matrices, and lowers them into the executable's core payload and, for MoE, an expert
sidecar. This guide follows the weights through that process. The FP reference is the
comparison for quality. For an already quantized checkpoint it uses the decoded source
weights. [Compiler pipeline](compiler-pipeline.md) · [Recipes](../../src/frontend/recipes.c)

## Reading the checkpoint

The recipe determines which tensors are matrices, which are auxiliary parameters, which
weights are tied, and which applications share a layer. Current text recipes cover Llama,
Mistral, Qwen2, Qwen3, Qwen2-MoE, Qwen3-MoE, Mixtral, and Inkling 2 Loop. A recipe still
checks the configuration and tensor shapes of each checkpoint. Inkling's vision prefix
is outside the text recipe. [Recipes](../../src/frontend/recipes.c)

Inkling 2 Mini ships experts in NVFP4 (20 layers) and MXFP8 (4 layers). The frontend
widens NVFP4 E2M1 nibbles with an E4M3 scale per 16 values and the expert's outer scale.
MXFP8 widens E4M3 values with a power-of-two scale per 32 values. It separates the
interleaved gate/up rows and reads the down projection separately. GPTQ starts from
those decoded values. The reference uses float expert activations by default, so its
quality numbers are relative to that reference execution. [Source decoder](../../src/frontend/nvfp4.c) · [Inkling reference notes](../measurements/evidence.md#routed-weights-and-trained-loops)

## Matrix formats and calibration

- **Automatic dense allocation.** Compact 3–6-bit choices compete per matrix under a
  byte or quality target. `MODELC_TABLE=1` also offers table 3-/4-bit on eligible dense
  matrices. Table codes index a learned level table, with a row scale. A `--bits` JSON
  can request compact 2-, 3-, 4-, 5-, 6- or 8-bit or `"t3"`/`"t4"` for supported matrix shapes. Explicit
  MoE expert widths have their own rules. [Width selection](../../src/compile.c) · [Format layout](../../src/quant/quant.h)
- **Automatic MoE allocation.** Gate, up and down of a routed expert use one width,
  normally 2, 3 or 4 bits. The head and a separate embedding can each take 3 or 4 bits.
  Ordinary attention and other non-expert quantized projections take 4 bits. Allocation
  charges expert extents at 16 KiB alignment and includes separately stored parameters
  in the fixed cost. Table formats can be supplied explicitly where supported. The MoE
  sensitivity allocator has no table KL estimates. [MoE allocation](../../src/analysis/moe.c) · [Widths input](../../src/compile.c)
- **Compact matrix encoding.** The compiler rotates weight rows with a signed, normalized
  block Hadamard transform and applies the matching transform to projection inputs.
  GPTQ uses the input second moment and feeds each column's rounding error into the
  remaining columns. With codes fixed, repair fits per-group slopes and offsets and
  evaluates the result at storage precision. For a 64-column group the decoded value is
  `(code - 0.5 * zero_byte) * (fp16_row_unit * scale_byte)`. The slope byte is unsigned
  and the zero byte is signed. Four rows share a storage tile. The unpacked reference
  rounds decoded values to FP16 after reversing the rotation. [GPTQ and repair](../../src/quant/quant.c) · [Decoder](../../src/quant/quant.c#L1215-L1223)
- **Calibration inputs.** Sequential calibration feeds later operations the activations
  produced by the weights already quantized. The readout is fitted against FP reference
  final hidden states. Separate embeddings use an identity moment, since their inputs
  are one-hot. A tied embedding and readout share one packed matrix. [Calibration](../../src/quant/calibrate.c) · [Lowering](../../src/lower/lower.c)

## Experts, routing and optional low widths

Plain streamed MoE fits experts on their routed activations. It weights calibration
by the router contribution (default exponent 1) and blends sparse samples with a pooled
prior (default 4,096 tokens). Its down projection sees its own gated intermediate.
Looped Inkling shares a calibrated input moment for gate/up within each stored layer
across visits and uses an identity moment for down. Sensitivity still estimates errors
per expert and width. A layer coefficient relates those errors to measured held-out
KL. The allocator trades that estimated quality cost against packed bytes. [Expert fitting](../../src/quant/experts.c) · [Applied layers](../../src/quant/calibrate.c) · [Sensitivity](../../src/analysis/moe.c)

Router refit is enabled by default for the plain streamed path and disabled for looped
Inkling. `MODELC_MOE_REFIT=1` can enable the looped fit to reference router logits.
The fit pairs candidate activations with teacher targets for each application and
produces one shared router matrix per stored layer. Inkling rounds the fit to BF16
and retains the checkpoint's selection bias. `MODELC_MOE_ROWS` controls training rows
per panel. `MODELC_MOE_CALIBRATION_BOOST=code:2`, for example, adds code training rows
while preserving the held-out and native panels. `MODELC_MOE_ANCHOR=4` offers an
alternative sensitivity pass that estimates some widths from measured anchors. [Setup](../../src/compile.c) · [Refit](../../src/quant/calibrate.c) · [Anchors](../../src/analysis/moe.c)

`MODELC_MOE_LOW` defaults to `0`. Set it to `1` for P0, `2` for T1, or `3` for both.
An option must still have a finite sensitivity estimate. Ranks are zero-based, from
FP teacher routing counts, with ties ordered by expert ID. [Eligibility](../../src/analysis/moe.c) · [Compile setup](../../src/compile.c)

| Option | Automatic eligibility | Emitted representation and routing |
| --- | --- | --- |
| P0, pruned | Rank at least the layer's top-K. Inkling protects ranks 0–7. | No expert bytes. The router excludes that expert before top-K selection. Inkling normalizes surviving sigmoid scores and applies its routing scale. |
| T1, ternary | Rank at or beyond the estimated resident prefix. The default 3 GiB prefix gives rank 41 on Inkling 2 Mini (`floor(3 GiB / (24 × 3,244,032 B))`). | Five trits per byte, levels −scale, 0, +scale. The read path expands the codes for the 2-bit kernel. |

The prefix is an allocation estimate based on aligned 3-bit extents. Lowering uses
quantized-model route counts to order the actual surviving expert extents, and the
runtime budget controls their residency. `MODEL_SKIP` is a separate opt-in decode
policy for cold experts. An explicit `experts` width table chooses P0/T1 directly,
subject to format and routing checks. The compilation report records `bits`, `experts`
and `expert_width_counts`. The lowered `model_experts` table records emitted offsets
and widths. [Layout](../../src/lower/lower.c) · [Routing](../../runtime/tech/moe.c) · [Expert I/O](../../runtime/native.c) · [Report](../../src/compile.c)

## Other parameters and structural options

- **Attention, position and norms.** Inkling stores the router, sink and relative
  attention projection, dynamic convolution projections, and loop controller matrices
  in BF16. Its norms, residual queries, learned clip scales, relative position table,
  convolution taps and router bias are stored as float values. The schedule preserves
  local/full attention, sinks, relative bias, clipping and convolution. Inkling's
  position terms are relative attention. Dense and plain MoE recipes use RoPE where
  configured and their native path uses FP16 for small learned scales and biases.
  [General lowering](../../src/lower/general.c) · [Dense lowering](../../src/lower/lower.c) · [Recipes](../../src/frontend/recipes.c)
- **Vocabulary.** Inkling has 201,024 physical vocabulary rows and 200,058 active
  readout IDs. Optional `--languages en,it` can further shrink the readout, preserving
  corpus, special and stop IDs and their original token numbers. It retains embedding
  access for dropped readout IDs. A separate head can omit their stored rows, while a
  tied matrix retains the rows for embedding. Scoring counts dropped targets at uniform
  `log(V)` loss. The real tokenizer-only EN/IT check retained 122,224 IDs, including
  all 60 special IDs. [Mask](../../src/frontend/corpus.c) · [Lowering](../../src/lower/lower.c) · [Scoring](../../src/reference/reference.c) · [Tokenizer evidence](../measurements/evidence.md#small-fixtures-and-targeted-comparisons)
- **Weight sharing and experimental rewrites.** Inkling reuses layers 6–17 in three
  passes, producing 48 applications of 24 stored layers. `--loop-passes` can change
  candidate visits while the teacher keeps the checkpoint schedule. Dense budget
  search can fold RMSNorm gains into following projections when sensitivity predicts
  an improvement. `--reconstruct on` is a separate opt-in dense refit of quantized
  headers and norm gains. Dense sensitivity probes estimate the cost of layer deletion
  and narrower FFNs. Other probes try using the previous layer's matrix in the same
  role, a low-rank factorization with a coded residual, and previous-layer delta
  coding. These graph changes remain sensitivity experiments.
  [Composition](../../src/ir/composition.h) · [Sensitivity probes](../../src/analysis/sensitivity.c) · [Folding and reporting](../../src/compile.c) · [CLI](../../src/main.c)

KV cache formats and projection input precision belong to runtime tuning. The packed
matrix width is independent of the activation or accumulation type. [Runtime](runtime.md)

## Evidence from the Inkling 4 GiB run

The run sets `--memory 4` for host compilation and `--budget 10.9e9` for the packed
core and expert weights. It reuses the saved sensitivity, uses 12,800 calibration
tokens (five 512-token rows across each of five panels), gate-weight exponent 1 and
prior 4,096, and logs router refit off. It offers P0 and T1 with `MODELC_MOE_LOW=3`,
keeps the checkpoint loop and full active readout, and uses the automatic widths.
[Run record](../measurements/evidence.md#compilation-with-constrained-memory)

With all 24 layers recovered from cache, the candidate C execution scored 90 search rows.
The relative perplexity increases were +2.605% for EN, +4.023% for IT, +5.531% for code and
+1.442% for math. Reasoning improved by 0.304%. The initial executable and expert sidecar
totalled 10,907,837,344 bytes. The [native quality record](../roadmap/inkling.md#ink-gate)
tracks the coverage of the final binary.

The retained `model_experts` table resolves the difference between enabling a format and selecting it: 237 entries were pruned, 267 ternary, 233 affine 2-bit, 952 affine 3-bit, and 1,383 affine 4-bit. The [width count](../measurements/evidence.md#expert-widths-in-the-linked-inkling-build) records how it was obtained. The [layer trace](../en/thesis/inkling.md) follows specific entries into selection and execution.

Earlier Inkling layer-8 sensitivity probes measured held-out KL of 0.0038 for P0,
0.0028 for T1 and 0.0027 for 2-bit on the coldest quarter of experts. Tiny tests
exercise P0 emission, ternary expansion and native expert streaming. An earlier
10.908 GB real build kept a 4-bit head and embedding and reported a +5.53% C-model
code perplexity increase against a 5% threshold. Full native quality evidence for that build
remains open. [Earlier real measurements](../measurements/evidence.md#routed-weights-and-trained-loops) · [Packing test](../../tests/test_moe_small.c) · [Native test](../../tests/test_moe_native.c)
