# Moving the Megatron hybrid text model onto the shared pipeline

Status: stage 0 (gap analysis) only, written 2026-12-19 from the working tree. No code was changed. Every entry
cites the code that was read. **Unverified** marks a statement the code does not settle.

The checkpoint `data/models/NemoChonk-Nano-95B-A7B-Preview` compiles through a separate route today. The shared
pipeline (`model_open` → composition → MoE allocation, calibration, search, gate with `GATE_RETRIES` → `lower` →
`runtime/native.c`) never sees it. The compiler should select technologies by shape. It should not have a second
pipeline for one checkpoint.

## The separate route today

| Piece | Where | What it bypasses |
| --- | --- | --- |
| Frontend and schedule | [hybrid.c](../../src/frontend/hybrid.c) (743 lines, untracked) reads `params.json` and writes C structs with shard offsets | `model_open` only reads `config.json` ([model.c:285](../../src/frontend/model.c)). There is no composition or recipe. |
| Dispatch | [compile.c:1050-1058](../../src/compile.c) calls `hybrid_package` when `params.json` exists without `config.json`, before `model_open` | `compile_options_check`, `moe_setup_*`, `allocate_widths`, router refit, `--domain-alloc` and the `GATE_RETRIES` loop |
| Search | `hybrid_allocate`, `fit_inputs`, `hybrid_search` ([compile.c:804-1024](../../src/compile.c)) use a separate bisection bounded by `QUALITY_ATTEMPTS` | `widths_for_kl` and the gate-retry offsets |
| Scoring | `mapped_search`, `mapped_scores`, `mapped_gate_panels`, `mapped_gate` ([eval.c:1208-1450](../../src/eval/eval.c)), CLI `gate-mapped` ([main.c:910](../../src/main.c)) | `native_quality`, `gate_native` |
| Link | `mapped` branch ([link.c:286](../../src/emit/link.c), [link.c:316](../../src/emit/link.c)) compiles `runtime/mapped.c`, not `native.c`. It refuses a Metal object and PLE sidecars. | Metal, the generated `forward.h` and all `native.c` technologies |
| Runtime | [mapped.c](../../runtime/mapped.c) (909 lines) and [mapped_matrix.h](../../runtime/tech/mapped_matrix.h) | See the second table |
| Tests and docs | `tests/check_mapped_text.py` (`make test-mapped`), `tools/measurement/mapped_compare.py`, [mapped-text.md](../measurements/mapped-text.md), [spec.md:28-32](../spec.md) | — |

The decoder already shares `kv_spill.h`, `serve_common.h`, `deltanet.c` (`step_head`), `draft_rank.h`, the
group32 kernels, `sweep.h` and `score.h` with the shared runtime or the compiler.

## What the architecture needs and what the shared pipeline has

The facts about the checkpoint come from `params.json`, the shard headers and the equations in `mapped.c`. They
were read on 2026-12-19. Generic support means the composition IR, the FP32 reference (`src/reference`), the
general driver ([general.c](../../src/lower/general.c)) and `native.c`. All four are needed before `compile` can run.

| Capability | This checkpoint | Shared pipeline today | Gap |
| --- | --- | --- | --- |
| Config and naming | `params.json` (Mistral native), Megatron `layers.N.*`. The 72-character pattern `M-M-M*EMEM…` has 32 `M`, 8 `*`, 4 `-` and 28 `E`. An `E` stores its tensors under the preceding mixer's index, so 44 of 72 indices exist. | Recipes read `config.json` keys ([recipes.h](../../src/frontend/recipes.h)). Layer kinds are limited to two (`kind_key`/`ids_key`/`period`, `block_of[2][2]`), and `RECIPE_BLOCKS` is 4. | A `params.json` root, pattern-character kinds and four blocks: `M`, `-`, `M+E`, `*+E`. Grouping by tensor index makes each `E` part of its mixer's block. |
| Tokenizer | `tekken.json` | Supported ([tokenizer.c:550](../../src/frontend/tokenizer.c)). The side path already tokenizes panels with it. | None. Chat template: **unverified**; the directory has no `chat_template.jinja`. |
| Wide residual | 3 streams. The embedding is copied to every stream. A read is RMSNorm(Σ σ(r_j) s_j). A write is s_j ← (1 − f·σ(−ρ_j)) s_j + 2σ(w_j) y. All logits are static per layer ([mapped.c:81-98](../../runtime/mapped.c)). The final read uses `wide_residual_readout`. | `RESIDUAL_HYPER` ([hyper.c](../../runtime/tech/hyper.c), [tech_hyper.c](../../src/reference/tech_hyper.c)) normalizes each stream, mixes with input-dependent low-rank gates and writes with injection weights, without retention. | A new residual technology, *static multi-stream residual with retention*, needed in reference, lower and runtime. It reuses the hyper carry layout (`streams × width`). |
| Multi-update delta rule | 24 heads, dk 128, dv 64, **3 Householder updates per token**, decay applied once per token. Separate `wq`/`wk`/`wv`, separate q/k/v depthwise convs with SiLU, `w_beta` (72 rows), `w_decay` (24 rows). The output gate is `wo_gate` with gate-then-norm (Mamba2) ([mapped.c:117-138](../../runtime/mapped.c)). | `TECH_DELTANET` has one update per token, a packed QKV projection and conv, and one beta per head ([deltanet.c:54-74](../../runtime/tech/deltanet.c)). The norm comes before the gate ([deltanet.c:450-460](../../runtime/tech/deltanet.c)). `delta_p` has no update count ([composition.h](../../src/ir/composition.h)). `step_head` already applies one update with any decay. | Add `updates` to `delta_p`, separate or concatenated q/k/v bindings, and a gate order flag. The chunked prefill (`deltanet_chunk*`) assumes one update per token. Expanding each token into `updates` steps, with decay only on the first and output only on the last, is **unverified** against the chunk kernel. |
| Sparse indexed MQA | 16 query heads × 256, one KV head, NoPE, scale 1/√256. Indexer: `wq_b` on LayerNorm(x) with weight and **bias**, `wk` with LayerNorm and bias, `weights_proj` gives 4 per-token head weights, score Σ_h w_h·relu(q_h·k), top 2048 per token, all keys below 2048 ([mapped.c:181-234](../../runtime/mapped.c)). | QSA ([qsa.h:42-90](../../runtime/tech/qsa.h)) scores Σ_h relu(q_h·k)/√d over **pooled groups**. Compose requires `ROPE_PLAIN` and a packed `index_qk` projection ([compose.c:203-212](../../src/frontend/compose.c)). The general driver accepts `ROPE_NONE` with no q/k norms. | Generalize QSA: group 1, optional per-token head weights, LayerNorm-with-bias on index query input and key, separate q/k index projections, NoPE. This stays one technology (*sparse indexed attention*). |
| `dsa.sharing` | `full` at exactly the 8 attention positions, `off` elsewhere | Not read by either path | **Resolved** (see "Settled questions"): `full` means the layer runs its own indexer and writes the top-k; every attention layer here is `full`, so nothing is shared. |
| FP8 KV and indexer | `fp8_kv_cache`, `fp8_indexer` true | The side path stores FP32 K, V and index keys. The shared runtime has FP16, e4m3 and KV5 formats ([kv_head_formats.h](../../runtime/tech/kv_head_formats.h)). Width 256 is a power of two, so all six formats qualify. | Selected by the existing KV planner once the attention runs in `native.c`. |
| Latent MoE | Router input and routed-expert input are a **separate shortcut read** taken before the preceding mixer runs. The shortcut uses its own read logits and `shortcut_moe_pre_norm`. The shared expert reads the normal post-mixer read. Routed: `reduce` 3072→768, experts on 768, Σ w_k e_k, RMSNorm, `expand` 768→3072 ([mapped.c:344-388](../../runtime/mapped.c), [mapped.c:453-489](../../runtime/mapped.c)). | `TECH_MOE` uses one input and no latent projections. | MoE with a second input (router and routed path) and optional latent reduce, latent norm and expand. Each must be bound in compose, priced in allocation and calibrated (experts calibrate on latent inputs). |
| Expert and FFN activation | Squared ReLU with tanh clamp, (c·tanh(relu(h)/c))² with c = 16. Up and down only, no gate. Same for the shared expert and the dense `-` layers ([mapped.c:248-259](../../runtime/mapped.c)). | Runtime experts use SwiGLU or softcapped SwiGLU only ([moe.c:145-160](../../runtime/tech/moe.c)). The reference's sigmoid path *requires* softcaps ([tech_moe.c:304](../../src/reference/tech_moe.c)). | An activation field shared by FFN and MoE, with two-matrix experts. |
| Router | Sigmoid, top 10 of score + bias (`router_biases`, F32, score space), renormalized, × 3.16 | Matches the runtime ([moe.c:21-46](../../runtime/tech/moe.c)) and the reference `moe_route_sigmoid` | None for routing. Coupling elsewhere: see shared expert. |
| Shared expert with sigmoid router | One ungated squared-ReLU shared expert | Allowed only with softmax routing ([general.c:416-418](../../src/lower/general.c), [tech_moe.c:291-301](../../src/reference/tech_moe.c)) | Lift the softmax-only restriction. |
| Dense FFN layers | 4 `-` layers, squared ReLU, hidden 12288 | The general driver refuses `TECH_FFN` and requires a MoE op ([general.c:409-412](../../src/lower/general.c), [general.c:822](../../src/lower/general.c)) | `TECH_FFN` in the general driver. Qwen-dense uses the simpler driver. |
| Routed expert storage | 59,392 U8 tensors: MXFP4 (E2M1 pairs plus one E8M0 byte per 32) | Compose tags every U8 binding as `SRC_NVFP4` ([compose.c:448](../../src/frontend/compose.c)). That is wrong for MXFP4. `native.c` has no E2M1 or MX4 kernel; only `mapped_matrix.h` does. | Add `SRC_MXFP4` widening in the reference, and decide on a runtime format. Choices: keep the original MX4 bytes as a selectable expert format, which means moving the MX4 kernel into the shared runtime, or requantize all experts. |
| "FP8" dense matrices | **Not FP8 dtype.** BF16 values with F32 `qscale_weight` per 1×32 block. The vendor rounds to E4M3 under that scale ([hybrid.c:375-387](../../src/frontend/hybrid.c)). | `put` accepts only plain BF16 products or quantized ones ([general.c:119-122](../../src/lower/general.c)). The reference has no scaled-E4M3 source. | A source kind *BF16 with E4M3 block rounding*, applied when widening. Group32 codecs in `minifloat.h` and `draft_pack.c` already do it in the side path. |
| Larger-than-RAM weights | 4 shards, about 59 GB, on 16 GB | Mapped reference widened one layer at a time (`open_reference(..., false)`), expert sidecar streaming, `MODEL_MEMORY` planner. The staged per-layer commands (`quantize-layer`, `lower-stages`, `link-staged`) built the 35B Qwen4. | None in principle. The core payload (embedding and head 1.6 GB each in BF16, plus mixers) goes into `__MODEL`. Its size after quantization is **unverified**. |
| Head and embedding | BF16 262144 × 3072, untied, FP32 logits | The general driver requires both quantized ([general.c:941](../../src/lower/general.c)) | None beyond allocation. |
| Draft (MTP) | `mtp_linear` [3072, 6144] with F32 scales, `mtp_norm_e`, `mtp_norm_h`, `mtp_norm`, one `mtp_layers.0` of kind `*E` without stream connections, depth 3 | `composition.draft` binds separate `fc_embedding`/`fc_hidden` and a hyper merge (Qwen4) | Bind column halves of one matrix and a plain final norm. The column order (embedding first) and how depth 3 is applied are **unverified**. |
| Vision | Present | Recipes have `ignored` prefixes | Ignore `vision_encoder.`, `patch_merger.`, `pre_mm_projector_norm`. |

## What the native runtime would give once the composition reaches it

| Technology | Applies after porting? | Reason |
| --- | --- | --- |
| KV formats, KV5 store, spill and memory planner | Yes | Positional CPU attention with a power-of-two head. The DSA index keys need their own pages, as QSA keys already have. |
| SME and NEON quantized products, pool, fused gate/up | Yes, except the fused gate/up | All projections become compact matrices. The experts have no gate, so the gate/up fusion does not apply. |
| Expert sidecar, residency, speculation, adaptive prefetch | Yes | The shortcut routing yields the exact route one mixer early. This would be exact prefetch, a new opportunity beyond the current predictive one. On Qwen4, adaptive prefetch measured slower than prefetch off ([models.md](../roadmap/models.md#model-qwen4-mixed)). |
| Compact greedy head | Yes | It requires a full-tile Q4 readout ([native.c:5553](../../runtime/native.c)). |
| Host tuning (`tune.c`) | Yes | It runs on any linked host binary. |
| MTP or DFlash | After the draft binding above | The tensors exist. The binding and the depth semantics are open. |
| Metal | Partial at best | `metal_ops.metal`, `prefill.metal` and `metal_experts.metal` have no DeltaNet kernel. The sparse index runs on the CPU for Qwen4 too ([lower.c:544](../../src/lower/lower.c)). Full Metal prefill requires an eligible dense stack. |
| Hyper connections, PLE n-grams | No | The checkpoint has neither. The wide residual is a different technology. |
| Chat template | **Unverified** | No template file. Tekken control tokens alone are not a template. |

## Work order

Each step must keep `make test` and the Qwen4 and Inkling fixtures green. Each new technology gets a tiny fixture
with an independent NumPy forward, following `tests/check_mapped_text.py`. Names refer to the technology, not the
checkpoint.

1. **Source formats.** Add `SRC_MXFP4` and BF16 with E4M3 block rounding to `enum source`, compose tagging and
   reference widening. Fixture: widen known blocks. This also fixes the U8 → NVFP4 mistagging.
2. **Activation and gate-free experts.** Squared ReLU with clamp for `ffn_p` and `moe_p`, two-matrix experts. Lift
   the softmax-only shared expert restriction. Add `TECH_FFN` to the general driver. Touches `tech_ffn.c`,
   `tech_moe.c`, `quant/experts.c`, `analysis/moe.c`, `general.c`, `runtime/tech/ffn.c` and `moe.c`.
3. **Latent MoE with a second input.** Reduce, norm and expand bindings, and a router or routed input on `in[1]`.
   Allocation prices the latent projections as dense matrices.
4. **Static multi-stream residual.** New residual kind with read and write ops and a final read. It reuses the
   hyper carry and driver checks.
5. **Multi-update delta rule.** `updates`, separate projections and convs, gate order. Token step first, then
   the chunked prefill, with a parity fixture.
6. **Sparse indexed attention generalization.** Group 1, head weights, LayerNorm with bias, NoPE. Settle
   `dsa.sharing` first.
7. **Frontend.** `params.json` root, pattern kinds, four blocks and the layer-index grouping. Then delete the
   `hybrid_source` dispatch so `compile` takes `compile_model`.
8. **MX4 expert format in the shared runtime** if the original representation stays a selectable width (decision
   below). Move the kernel from `mapped_matrix.h` into a `runtime/tech` header used by `moe.c`.
9. **Retire the side path** (stage 2). Remove `hybrid.c/.h`, `mapped.c`, `mapped_matrix.h`, the `mapped` link
   branch, the `mapped_*` evaluation entry points, `gate-mapped`, `--weights source|q8|q4|mixed`, `--expert-rms`,
   `test-mapped` and `mapped_compare.py`. Rewrite `mapped-text.md`, `spec.md` and the en, it and es-VE pages
   that mention them. Folding is needed only for the 8-row scoring window (`sweep.h` is already shared) and the
   per-expert merge of repeated routes. FP32 spill is already in `kv_spill.h`.
10. **Wiring check** (stage 3). `OUTPUT info` and `inspect`'s `composition_features` list the selected
    technologies.

## Decisions for the owner (answered in "Settled questions")

- **Expert representation.** Keep MXFP4 as a selectable original width, which requires moving the MX4 kernel into
  the shared runtime (step 8). The alternative is GPTQ requantization of all 59,392 projections. The side path
  offered both.
- **Order against the running work.** Steps 1–7 touch `tech_moe.c`, `general.c`, `moe.c` and `compose.c`. Those
  files have uncommitted Qwen4 changes in this tree. Commit them first so each step can be reviewed on its own
  diff.
- **Precision of the reference.** The side path uses FP32 recurrent state, keys and index keys. The vendor uses
  FP8 KV and index keys. Choose which one the gate teacher follows.

## Settled questions (2026-12-19, owner answers and evidence)

- **Expert representation.** Keep MXFP4 as a selectable original width. The MX4 kernel moves into the shared runtime
  and the allocator offers it beside ternary, Q3, Q4 and Q8 per projection; the gate bounds quality.
- **`dsa.sharing`.** The vendor code (Mistral5-NemoChonk-Preview at 16916ca, `vllm/models/mistral/common/layer_pattern.py`,
  `get_ml5_layer_specs`) reads the per-layer index mode as `is_sparse = mode in ("full", "shared")` and
  `has_indexer = mode == "full"`. A `full` layer runs its indexer and overwrites one model-wide top-k buffer
  (`[tokens, topk]`, one selection per query token shared by every head); a `shared` layer would read the buffer the
  last `full` layer left, with its own K/V cache. There is no `off` branch: non-attention layers never take this path.
  The checkpoint agrees: the 8 `full` positions (5, 12, 21, 30, 39, 48, 57, 64) are exactly the `*` layers, and each
  of them stores its own `attention.indexer.*` tensors. So no layer reuses a selection, K or V; the port is one indexer
  per attention layer. A `shared` mode, if a later checkpoint uses it, is a reuse of the previous indexed layer's
  top-k and belongs in the sparse-attention technology as an option, not in a recipe.
- **Indexer details from the same code.** The index score weights are scaled by `head_dim^-1/2 · n_heads^-1/2`, a
  positive constant that does not change the ranking. No rotary on the index (`rope_head_dim` 0, NoPE). The index
  query input is LayerNorm (with bias) of the normed hidden state; keys go through LayerNorm with bias. The vendor
  stores index keys as FP8 with a per-token UE8M0 scale.
- **Precision of the gate teacher, KV and index keys.** The shared reference (`src/reference`) computes everything in
  FP32, so an FP32 teacher costs nothing extra; emulating the vendor's FP8 KV and index keys would add work to every
  reference row. The teacher therefore stays the shared FP32 reference, with no model-specific FP32 path. Runtime
  storage is not fixed by the model: KV goes through the shared KV planner (FP16, E4M3 or KV5 per head, gated), and
  the index keys use the same compact formats the QSA index keys use. The vendor's FP8 choice is the floor the gate
  is expected to accept, not a rule.
- **Delta rule order** (vendor `gdp.py`): projections are head-major (`[heads, updates, dim]`), the kernel runs a
  token's updates as consecutive steps, the decay applies on the first update only, each update has its own k, v and
  beta, and only the last update's read is the output. q and k are L2-normalized.
- **Latent MoE** (vendor `model.py`, `moe.py`): the shortcut read is taken at the block input before its mixer; router
  and `routed_expert_down_proj` both read it; experts, weighted sum, `routed_expert_norm`, `routed_expert_up_proj`.
  The shared expert reads the post-mixer input. Their outputs add into one write.
- **MTP** (vendor `mtp.py`): `mtp_linear` takes `[embedding, hidden]` (embedding columns first). This checkpoint's
  `norm_strategy` is `megatron`, so `mtp_norm_e` and `mtp_norm_h` apply before the linear and `mtp_norm` is the final
  norm. The MTP layer has its own indexer. How depth 3 is driven is not in the vendor repository: **unverified**.

## Plan S: Metal for the streams composition (written during the full compile; nothing built yet)

How the GPU works on the shared path today, and what that means here:

- The compiler selects Metal at lower time and builds it at link time. `emit_metal` ([lower.c](../../src/lower/lower.c))
  writes `MODEL_GPU`, `MODEL_GPU_LACKS` and a per-op mask (`HYBRID_*`, [metal_plan.h](../../runtime/metal_plan.h)) into
  `schedule.h`. `runtime_build` ([link.c](../../src/emit/link.c)) compiles `prefill.metal`, `metal_ops.metal` and
  `metal_experts.metal` with that schedule's `MODEL_*` constants. That specialization is the ahead-of-time microkernel.
  No MSL is generated per model, and none should be: a technology's kernel is written once and specialized by the
  constants.
- **Full driver.** The whole-layer GPU loop exists only for dense stacks of RMS norm, attention and SwiGLU
  (`metal_lacks`).
- **Hybrid stacks (Qwen4, Inkling).** Selected ops get Metal kernels and every op keeps its CPU path. The run selects
  them with `MODEL_PREFILL=hybrid` and `MODEL_HYBRID_OPS`.
- **Measured on this M4,** the hybrid mode is slower than the CPU default:
  - Qwen4 prefill: the best arm ties at 2,000 tokens and loses 2.6% at 4,096
    ([RUN-METAL-BRANCHES](../roadmap/runtime.md#run-metal-branches)).
  - Inkling 1,024-token prefill: 77.6 tok/s with Metal against 89.5 tok/s on CPU with SME
    ([inkling-runtime](../measurements/inkling-runtime.md)).
  - So "like Qwen4" means available per op, selected at link, on by default only after the 3% repeatable rule passes.
- **Decode.** Decode reads the experts from unified memory, and the GPU adds no bandwidth there. Expect any gain in
  prefill, not decode, until measured otherwise.
- **This composition today.** `emit_metal` refuses every op as soon as any binding has `round_input` ("E4M3 block
  inputs use CPU"), so `MODEL_GPU` is 0 and the mask is empty. Runtime rounding is off by default (Phase F), so the
  refusal is stricter than the default runtime.

Steps, in order. Each step adds one capability-selected technology, one mask bit and one tiny parity test against the
CPU path (the `test_metal_ops.m` / `test_metal_groups.c` pattern). Each is also measured on the compiled package
under the 3% rule.

1. **Rounding gate.** Allow the mask when the runtime does not round (the default). Alternatively, give the
   input-staging kernels the E4M3 block rounding: one max per 32 values and the same ties as `e4m3_blocks.h`, checked
   bit for bit against it. Without this step nothing below can run.
2. **Experts (`HYBRID_EXPERT`).**
   - An MX4 variant of `affine_expert_project`: an E2M1 table times the E8M0 scale, the same value order as
     `runtime/tech/mx4.h`.
   - A two-matrix squared-ReLU activation kernel with clamp, beside `shared_activate_f32`.
   - Experts on the latent input width.
   - Latent reduce and expand are ordinary dense products: existing kernels at their widths, plus `rms_norm_f32` for
     the latent norm.
   - Measured go/no-go is required, because experts are where prefill spends its time.
3. **Streams residual (`HYBRID_STREAMS`, new bit).** Stream read is a weighted sum of the streams, sigmoid of
   `r_j`, followed by RMS norm. Stream write applies retention, `1 − max_forget·σ(−ρ_j)`, and adds `2σ(w_j)·y`. The
   kernels follow `hyper_norm_f32` / `hyper_mix_f32`. Benefit: the carry stays on the device between ops.
4. **Dense squared-ReLU FFN.** Existing product kernels plus the activation kernel from step 2.
5. **Indexed attention.** As for Qwen4's QSA, the CPU owns index selection and the KV and index-key cache. Only the
   ordered QK with the selection mask (`attention_qk_ordered`, `HYBRID_ATTENTION` without `_FULL`) may run on the
   GPU.
6. **Multi-update DeltaNet.** No Metal kernel exists for any model; Qwen4's DeltaNet layers run on the CPU too. A
   chunked scan kernel with decay before update 0 and output after the last update is the largest item. Do it last,
   only if steps 2–5 show the GPU winning prefill and the CPU scan is then the bottleneck.

Done means the following.

- **Fixture and inspect.** `check_hybrid_native` runs the hybrid prefill (`MODEL_PREFILL=hybrid`, full mask) against
  the CPU binary on M-*EME within its limits. `inspect` lists each Metal op as applied or refused, with a reason.
- **Measurement on the real package.**
  - The ABBA protocol of `tools/final_test.sh` on the compiled package: prefill at 512, 2,000 and 4,096 tokens, and
    decode.
  - The default changes only on a repeatable 3% win.
  - Results go in `docs/measurements`.

## Plan T: retiring the side route (checklist)

Delete only when the generic route reproduces what `tests/check_mapped_text.py` verifies. Each row maps a side-route
check to its generic equivalent.

| Side-route check | Generic route today | To do |
| --- | --- | --- |
| Logits match the NumPy oracle (`check`) | `check_hybrid_reference`: reference vs NumPy. `check_hybrid_native`: native vs packed reference, MX4 experts | — |
| `score_test`: `score` rows equal the summed `logits` losses at `MODEL_BATCH` 1, 3 and 8; `score-routes` counts routes | `score` exists in `native.c`; `score-routes` does not (`native.c` has no such command) | Assert score/batch equality in `check_hybrid_native`. Route profiles: compare with the shared expert-trace output (`MODEL_EXPERT_TRACE`/`demand_trace.h`), or drop the check if the search no longer needs it |
| `sweep_test`: rows across the KV spill window (`MODEL_KV_SPILL_RAM=6K`), `MODEL_SCORE_TOP`, prefill = decode (`MODEL_SCORE_STEP`), malformed requests refused | `native.c` has `MODEL_SCORE_TOP`, `MODEL_SCORE_STEP`, `MODEL_KV_SPILL_RAM`; `MODELC_WRITE_TOP` is only in `mapped.c` | Add the window, spill, prefill = decode and malformed-input cases to `check_hybrid_native`. Find how the shared gate writes its top file (it replaced `MODELC_WRITE_TOP`) |
| `gate_test`: `gate-mapped` report (passed, rows, `bound_pct`) | The shared `c2si gate` ran on a 6-layer real cut in Phase P (inside the gate, KL 2e-4–3e-4) | Assert the report fields on the fixture with a shifted candidate (pass and fail) |
| `expert_test`: `--expert-rms`, `--weights mixed`, `--standalone`, `expert_projections` counts, estimate bytes, lazy = batch-1 output, `MODEL_VERIFY` full/off | `compile --budget` picks MX4/Q3/ternary through the shared allocator (Phase Q). `MODEL_VERIFY` is in `native.c` | Assert the `info` counts and the verification failures on the generic package. `--expert-rms` and `--weights mixed` are side-route options and go away |
| `automatic_test`: `--weights search` with `--cache`, refusal of invalid options, one routes file and one teacher file in the cache, gate report, reuse message on a rerun | `check_hybrid_native` compiles `--budget` twice: second run reuses table, teacher, panels and calibrated layers with the same payload | Assert refusals and single cache entries on the generic compile |

Fold in before deleting, if not already shared:

- Expert merge batching: the shared reference runs two-matrix experts in parallel (Phase Q).
- The layerwise scoring window.
- The FP32 KV spill: `kv_spill.h` is shared.

Check each in `native.c` and port anything missing as its own technology.

Delete, in one commit after the table is green:

- `src/frontend/hybrid.c` (743 lines) and `runtime/mapped.c` (909).
- `runtime/tech/mapped_matrix.h` (311). Its MX4 part already lives in `runtime/tech/mx4.h`; only `mapped.c` includes it.
- `hybrid_package` and `hybrid_search` in `src/compile.c`, and `mapped_*` in `src/eval/eval.c`.
- The `mapped` branch of `src/emit/link.c` and the `gate-mapped` command.
- `--weights source|q8|q4|mixed|search` and `inspect --metadata-only/--expert-rms` on params directories.
- `make test-mapped`, replaced by the extended `check_hybrid_native`.
- `docs/measurements/mapped-text.md` is kept as a historical record with a note.
- `data/builds/NemoChonk-Nano-95B-A7B-Preview/mapped-text` (2 MB) is the owner's to delete.

Then:

- The wiring check: `inspect` on the compiled package lists every selected technology.
- `docs/spec.md`, roadmap, measurements, and the en / es-VE / it docs.

## Verification state of this note

Read: the files linked above, `params.json`, the shard headers (shapes and dtypes listed in the table) and the
checkpoint index. Not run: any compile on the real checkpoint. `make test` stops before its runtime tests on a
failure that predates this note, in `tests/test_qwen4_tools.py` (the `test-chat` target inside `test-planning`).
The NumPy checks (`test-mapped`, `test-hybrid-reference`) need `PYTHON=build/certify-venv/bin/python`; the system
Python has no NumPy.

Phase R (frontend and shared FP32 reference, steps 1–7 above in the reference only; no lowering or runtime yet):

- `c2si inspect data/models/NemoChonk-Nano-95B-A7B-Preview` (metadata only, 0.1 s, 54 MB RSS) composes the
  checkpoint through the `megatron_hybrid` recipe: 44 stored layers from the 72-character pattern, 12 `recurrent`
  (M), 4 `ffn` (-), 20 `recurrent_moe` (ME) and 8 `attention_moe` (*E); 58,504 tensors bound, 2,357 ignored (vision
  tower, adapter, `mtp_*`). Sources: experts MXFP4, attention, index query, dense FFN and shared experts E4M3 blocks.
  The checkpoint stores each E layer's tensors under its mixer's index (`layers.6.` is empty); the recipe's grouping
  accepts either index.
- `make test-hybrid-reference` (`tests/check_hybrid_reference.py`): pattern `M-*EME` with all four kinds, one MoE
  under its own index and one under its mixer's, 2 query/key heads × 3 updates, E4M3-block, MXFP8 and MXFP4
  sources; `c2si hidden` logits match an independent NumPy forward to 3.2e-6 for 1, 2, 5 and 11 tokens (top-k 2), and
  `dsa.sharing` "shared" is refused.
- Real weights, bounded (`MODELC_LAYERS=7 c2si hidden`, 3 tokens, 3.4 s, 6.1 GB RSS; NumPy forward from the shards,
  8.2 GB RSS): the streams after each of the first 7 stored layers (all four kinds) against a float64 NumPy forward
  of the same weights. With the block-scaled sources' FP8 rounding of product inputs disabled on both sides (a local
  diagnostic, not committed) every layer matches to 1.6e-6 relative. With it on, stored layers 0–4 match to 1.2e-6
  relative in the sequences tried; from the first MoE (stored layer 5) some sequences differ by up to 1% relative at
  stored layer 6: inputs that sit on an E4M3 rounding midpoint round differently from FP32 and float64 upstream values
  (a few such inputs per token were counted). Not compared: logits of the real checkpoint, positions past the index top-k (2048), stored layers 7–43.

Phase N (shared pipeline: dispatch, quantization inputs, lowering, runtime, native test, inspect):

- Dispatch: `c2si compile` of a `params.json` checkpoint takes `compile_model`; the side route's own search stays
  reachable as `--weights search` (`make test-mapped` passes with it).
- Lowered and run natively: the recurrent (M) and dense FFN (-) layers under the streams residual. Technologies added
  for any composition: `runtime/tech/streams.c` (stream read: sigmoid mix and RMSNorm; write with retention; the
  embedding copied to every stream; the final read before the head), the general driver's `TECH_FFN` op
  (`ffn_op` in `runtime/tech/ffn.c`, squared ReLU with clamp or SwiGLU), and the multi-update delta rule with
  separate q/k/v projections and convolutions and gate-then-norm per head (`runtime/tech/deltanet_driver.c`). The
  updates run as consecutive scan rows (token t's update u is row tU + u, decay only before u = 0, the token's
  output after its last update), so one path serves the token step, the direct scan and the chunked prefill; the
  draft journal refuses more than one update. Input widths of quantized matrices other than the width, hidden and
  query get their own rotation tables (`MODEL_ROTATIONS`). Layers without experts take `null` widths rows and no
  expert file is written when no layer has experts.
- `make test-hybrid-native` (`tests/check_hybrid_native.py`, C peer `tests/test_hybrid_native.c`): pattern `M-`,
  32-wide heads, 3 updates, E4M3-block and MXFP8 FFN sources, quantized at uniform 8-bit and at mixed 2–6 bits.
  `c2si lower` and the peer write the same payload; the linked binary's logits against the shared reference on the
  same codes differ by at most 0.0048 (8-bit) and 0.017 (mixed) nats per token (limit 0.025, the search's); the
  FP32 C reference equals NumPy to 3e-5; on the 300-token row the packed codes stay within 0.1 nats per token of
  NumPy and the native top token matches the packed one at 92% (8-bit) and 97% (mixed) of positions or more;
  chunked prefill, token steps and the direct scan agree to 2.9e-6 (8-bit) and 7.7e-5 (mixed) nats per token.
- FP8 activation rounding of block-scaled sources is not emulated by the runtime: quantized codes have no source
  scale, and the packed reference does not round either. Measured on the fixtures: the NumPy forward with against
  without the rounding differs by up to 0.22 in the logits (scale 3.4) for `-` and 0.12 for `M-`, inside the loose
  limit above.
- `c2si inspect` lists the selected technologies; on the real checkpoint: streams residual (3), delta rule with 3
  updates, gate then norm, separate projections, squared-ReLU FFN, sparse index top 2048 of groups of 1 with 4
  heads x 128, and refuses native lowering, expert tiers, KV formats and Metal with the reasons below. `c2si compile`
  and `c2si lower` now run the general driver's checks before quantizing, so the real checkpoint is refused at once
  instead of after its quantization.

Open after phase N (the real checkpoint does not lower yet):

- Latent two-matrix MoE. Calibration and fitting assume SwiGLU gate|up|down over the width with a softmax router:
  `src/quant/experts.c:490` and `:505` (`quantize_bound_experts`), `fit_experts`/`measure_outputs` in the same file;
  the expert file sizes three matrices over the width (`src/lower/lower.c:239`, `:319`); `runtime/tech/moe.c`
  (`router_logits` :109, `group_gate_up` :320, `group_down_task` :341, `shared_compute` :1259) computes SwiGLU on
  `MODEL_WIDTH` inputs; the general driver refuses a shared expert outside softmax routing
  (`src/lower/general.c:479`). Needed: an expert input width (the latent), two-matrix squared-ReLU experts, the
  routed input from the shortcut read and the latent reduce, norm and expand around the routed sum. The shortcut
  read gives a token's exact route one mixer early, which an expert prefetch could use (not implemented).
- Indexed attention under the streams residual: refused at `src/lower/general.c:472` (hyper only); the runtime's QSA
  needs rotary pairs (`runtime/native.c:186`, NoPE refused); the index's LayerNorm with bias, per-token head weights
  and separate index q/k projections are not in `runtime/tech`.
- Block-scaled bindings outside the matrix list (index `wq_b` and some shared experts, E4M3 blocks): planned as BF16
  products widened by `put()` with the packed reference reading them unrounded; not implemented (no lowered layer
  has one yet).
- Prompt reuse and serve rewind: `FORWARD_LOOKUP_AVAILABLE` requires the hyper carry (`runtime/native.c:5506`); not
  available for the streams residual, not tested.
- The original MXFP4 expert format as a selectable width (owner decision: keep it) and automatic allocation, search
  and gate on the shared pipeline: next phase. `src/analysis/moe.c:407`, `src/lower/staged.c:155` and
  `src/reference/layer_source.c:191` still accept only the hyper carry (allocation, staged lowering, per-layer
  quantization).

Phase N2 (every stored-layer kind lowered and run natively; the real checkpoint passes the early checks):

- Latent MoE as a `TECH_MOE` capability: experts on their own input width (`model_expert_width`, the latent) with up
  and down only (`model_expert_matrices` 2, squared ReLU with clamp), the sigmoid router with selection bias on the
  second input (the shortcut read), the latent reduction, RMSNorm and expansion and the shared expert as ordinary
  matrices of the list (`latent_down`, `latent_up`, `shared_up`, `shared_down`). Calibration taps the routed input
  (`TAP_ROUTED`), the latent (`TAP_EXPERT`), the normed routed sum (`TAP_LATENT`) and the shared expert's hidden
  (`TAP_DOWN`). The expert file, the T1 unpacker and every expert kernel in `runtime/tech/moe.c` read the expert width
  and matrix count; `moe_latent` (`runtime/tech/ffn.c`) wraps `moe_experts` with the reduction, norm, expansion and
  the shared `ffn_op`.
- Sparse index without rotation as a QSA variant (`struct qsa_c`, `runtime/tech/qsa_driver.c`): queries a quantized
  projection of the LayerNorm'ed (weight and bias) input, keys a BF16 projection LayerNorm'ed with weight and bias,
  per-token BF16 head weights (`qsa_select_groups` already scored weighted ReLU dots), groups of 1, one KV head, the
  top-k shared by the heads and every key while fewer than top-k exist. The index keys keep their own pages from
  `kv_reserve` as the rotated variant's do; `MODEL_QSA_WEIGHTED` sizes the scratch. Under the streams residual the
  attention itself is NoPE; the rotary requirement (`runtime/native.c`, the `#error`, and `attention.c`'s check) now
  applies to the rotated variant only.
- `wq_b` (index queries, E4M3 blocks with an F32 block scale): in the matrix list (`index_q`, fitted on `TAP_INDEX`,
  the LayerNorm'ed input) rather than a BF16 product. An E4M3 value times an arbitrary F32 scale is not exactly a
  BF16 (8 significant bits), so a BF16 product would be a second, unpriced rounding; in the list the allocator prices
  it like any matrix. `wk` and `weights_proj` are BF16 in the checkpoint and stay exact BF16 products. On the
  fixture the index query is sensitive: at 2 bits its selections leave the source's (0.12 nats per token from NumPy
  on the 300-token row, limit 0.1), at 4 bits the run passes.
- `make test-hybrid-native` now runs `M-` (64 wide) and `M-*EME` (128 wide, latent 64, index top-k 2, so every row
  past its second token selects; `MODEL_QSA=1`). `c2si lower` and the C peer write the same payload. M-*EME, on the
  link that keeps the residual plane of product inputs (`RESIDUAL_INPUTS`): native against the packed reference on
  the same codes 0.00058 (8-bit) and 0.0013 (mixed) nats per token at worst over 6, 13 and 300 tokens (limit 0.025),
  top-1 100% and 99%; prefill against token steps and the direct scan 1e-6 and 4.5e-6. The default link (int8
  activations): 0.03 and 0.047 nats per token on the 300-token row, top-1 85% and 90% (reported, not limited).
  Packed codes against NumPy: 0.52 and 0.57 nats per token at worst (short rows), within 0.1 on the long row.
  Without `MODEL_QSA=1` the same binary attends densely and its logits differ from the packed reference by up to 3.9.
- Expert budget: with `MODEL_BUDGET=16K` (no expert mapped, two 32 KiB slots, every expert read from
  `model.bin.experts`) the scores equal the resident run's exactly (asserted in the test).
- KV formats under the streams residual with the weighted index (fixture, 321 tokens, 8-bit, not in the test):
  `MODEL_KV=0` and `4` score 4.8940 nats per token, `1` 4.8976, `2` 4.8999, `3` 4.8943, `5` 4.8964 (token steps
  4.8964 too).
- Fixed on the way: `write_experts` released matrix `SIZE_MAX` for layers without experts at each round
  (`src/lower/lower.c`), an intermittent "cannot map the codes file again" in lower.
- The FP32 C reference equals NumPy to 3e-5 on M-*EME up to token 142 of the 300-token row; there an attention input
  sits within 8e-7 of an E4M3 rounding midpoint (measured) and later positions differ by up to 2e-3, the effect noted
  in phase R. The strict check stops there.
- `c2si inspect` on the real checkpoint: expert tiers apply (mapped and streamed within `MODEL_BUDGET`), KV formats
  apply, native lowering applies (CPU with sparse indexed attention, `MODEL_QSA=1`), Metal refused. `c2si compile
  --bits` and `c2si lower` pass the general driver's checks and reach the widths file; `c2si compile` without
  `--bits` refuses at once (gate-free and latent experts are not measured).

Open after phase N2:

- Nothing was compiled or run on the real checkpoint's weights in this phase. Whether `compile --bits` completes on
  this machine is not verified: its gate reference and panels run the 59 GB bound text model, and the allocation and
  staged paths still accept only the hyper carry (`src/analysis/moe.c:407`, `src/lower/staged.c:155`,
  `src/reference/layer_source.c:191`).
- Expert measurement and router refit: `src/quant/experts.c:896` refuses measuring gate-free or latent experts and
  `:509` keeps the checkpoint router (no refit); widths come from `--bits`.
- Metal: no expert kernels for gate-free or latent experts (`runtime/tech/moe.c:1150`), and none for the streams
  residual.
- Prompt reuse and serve rewind: `FORWARD_LOOKUP_AVAILABLE` (`runtime/native.c:5532`) still needs the hyper carry.
  Enabling it for the streams residual needs `forward_lookup_growth` (`runtime/tech/forward_lookup.h:105`) to bound
  the streams, latent MoE and weighted index scratch instead of the hyper driver's, and a test; not done.
- The exact route one mixer early (the shortcut read) is not used for expert prefetch; the original MXFP4 expert
  format as a selectable width (owner decision) is not implemented; the index runs in BF16 and quantized codes,
  not the vendor's FP8 (`fp8_indexer`).

Phase Q (MX4 expert width, automatic allocation, bounded runs on the real checkpoint):

- MX4 width (`WIDTH_MX4`, `"mx4"` in a widths file): experts whose source is MXFP4 are kept as stored, with the
  E2M1 pairs first and then the E8M0 scales. The width is refused for other sources. The packed reference unpacks
  it exactly. `runtime/tech/mx4.h` holds the decode and a NEON row kernel on float inputs that are not rotated. The
  SME expert path is not used for it, because SME multiplies int8 panels of rotated inputs against affine codes.
  On M-*EME with MX4 experts, native output is within 0.00067 nats per token of the packed reference, and each
  expert's extent equals its source tensors' bytes.
- Automatic allocation: `measure_routed_experts` measures gate-free and latent experts on their own input width.
  One run of the whole bound layer per row collects the latent and the router input. Routing uses the layer's own
  method (sigmoid with selection bias, or softmax), and the activation is relu2 with its clamp. Layers without
  experts run, price nothing, and are skipped by the anchors and the check layer. For an MXFP4 source the
  allocator offers MX4 at cost 0 and its own bytes, and does not measure 4 bits. The checkpoint router is kept,
  because the refit fits softmax logits. GATE_RETRIES apply only to `--quality`, which `compile` refuses for every
  MoE model (`src/compile.c:1092`, Qwen3-MoE included), so `--budget` makes one attempt and one gate verdict.
  Caches key on `params.json` when there is no `config.json`, and the gate teacher finds
  `consolidated.safetensors.index.json`. In the test, M-*EME compiles with `--budget` twice under
  `MODEL_MEMORY=128M`. The gate passes at `--quality 10`; on this random fixture the 4-bit embedding alone costs
  0.4 nats, and 4 bits is the widest the MoE allocator gives it. MX4 is chosen for the experts. The second run reuses
  the sensitivity table, the gate teacher, the search panels and every calibrated layer, and gives the same payload
  hash.
- Per-expert down moments are no longer kept: pass 2 recomputes each one. Keeping E × F × F floats was 34 GB for
  512 experts of hidden 4096. The two-matrix experts of the reference run several at once within `--memory`, still
  summed in expert order. Payloads (tiny-qwen3moe with five widths files, and the hybrid fixture with mixed expert
  widths) and both `bits` tables are byte-identical to before these changes.
- Found on the real checkpoint and fixed: `params.json` has no `eos_token_id`, so `lower` refused the model; it now
  stops at the tekken control token `</s>`, as the vendor's runner does. The runtime's widest matrix input did not
  count the dense FFN's 12288 hidden, which stopped SME prefill with "invalid SME input".

Measured on the real checkpoint (cut models only; no full compile was run; `--memory 8`):

| Run | Result |
| --- | --- |
| `bits`, first 7 stored layers (2 MoE), `MODELC_MOE_ROWS=2` (5,120 tokens), serial expert reference | 2,445 s in total, max RSS 5.4 GB. Reference pass on 10 held-out rows: 60 s. 5 layers without experts: about 5 s. MoE layers: 725 s and 709 s each, mostly GPTQ of 512 experts at widths 1, 2 and 3. 11 probes: 826 s. |
| `lower`, first 6 stored layers, MX4 experts, 81,920 tokens, serial expert reference | 2,149 s, max RSS 5.9 GB. Head and embedding about 5 min. DeltaNet layers 42 s. Dense FFN layers 155 s. MoE layer 1,383 s. |
| Same, after the parallel expert loop | 1,267 s, max RSS 5.3 GB. MoE layer 551 s (other processes' load reached 13 during part of it). Payload 1.07 GB, expert file 1.71 GB. |
| Cut binary (those 6 layers plus the 4-bit head), `bench 64`, all experts resident, `MODEL_QSA=1` | 64 decode steps in 623 to 686 ms (9.7 to 10.7 ms per token), peak RSS 2.4 GB. This is the speed of the cut model, not of the model. |

Compile-time estimate for the 44 stored layers (12 DeltaNet only, 4 dense FFN, 28 with MoE), one `--budget`
attempt. This is extrapolated from the runs above, not measured:

- Calibration at 81,920 tokens: 12 × 42 s + 4 × 155 s + 28 × about 550 s + 5 min, about 4.7 h, with the experts
  mostly MX4. Each expert fitted at an affine width adds GPTQ (about a third of the measurement's per-layer GPTQ).
- Sensitivity (`bits`): at least 28 × 720 s = 5.6 h for the part that does not grow with the calibration tokens
  (GPTQ at three widths). At the default 32 rows per language the token-proportional part grows 16 times; assumed
  +5 to 10 min per MoE layer, so 8 to 10 h in total.
- Probes, gate teacher and reference panels: the reference costs about 25 s per MoE layer per 5,120 tokens
  (serial). With the parallel experts, assumed 2 to 2.5 times faster, this gives 4 to 6 h for the teacher and
  panels and 1.5 to 2 h for the 15 probes. Native gate and link: about 1 h (assumed).
- Total: about 20 h. That is twice Qwen4's 9 h. The dominant costs are GPTQ of 512 experts at each measured width
  on a 4096-column down projection (`src/quant/experts.c:722`), and the full applications of each MoE layer, row by
  row, that calibration needs (`src/quant/calibrate.c:1807`, `:1812`, and the output pass).

Open after phase Q:

- The staged per-layer flow is not generalized. `src/lower/staged.c:155` and `src/reference/layer_source.c:191`
  are unchanged. `load_layout` reads `config.json`, `model.safetensors.index.json` and the `shards.json` manifest
  made by `tools/stage_qwen4_index.py`, through `mixer_recipe` and the PLE metadata. `src/emit/staged_link.c:278`
  and `:351` are hyper-only. For this composition the bounded path is the plain `compile`: one bound layer is open
  at a time and `--memory` spills. RSS stayed under 6 GB above.
- `src/analysis/moe.c:413` (`bound_projection_source`) still checks the hyper residual. That check does not block
  this composition: per-projection pairs would need stacked BF16 gate/up with softmax scores, plus pair
  measurement at 2, 3 and 4 bits, which MXFP4 sources skip. Relaxing only the residual check would change
  allocation for other bound models.
- `--cache` writes about 3 GB of carry per stored layer (measured), about 130 GB for 44 layers.
- Not measured: the full compile, and whether its candidate payload and expert file fit the free disk. The expert
  file is 48 GB with all experts at MX4.

Phase F (FP8 activation rounding as one technology; compile resource defaults):

- The rounding is a binding property, `round_input` (`src/ir/composition.h`), set by the recipe from the checkpoint's
  `quantization` (`qdynamic_act` with `fp8_e4m3`, `BLOCK`, `block_size_in` 32 and UE8M0 scales; any other declared
  dynamic activation format is refused), only on block-scaled bindings. It no longer follows the source dtype: a
  scaled checkpoint without the declaration is not rounded. One function rounds everywhere in the compiler
  (`e4m3_blocks_round`, `src/common/minifloat.h`): the FP32 reference, the packed reference (which did not round
  before), the gate teacher, calibration and expert fitting. Its block exponent now comes from `ilogbf`; the former
  `floorf(log2f(top))` gave the next exponent for tops within a float rounding below a power of two. The same
  function serves Inkling's vendor MXFP8 path, so such blocks change there.
- Calibration sees rounded inputs: the taps of rounding matrices give moments of rounded inputs, and both moments
  when one input feeds both kinds (attention `wq` with the index's BF16 `wk`, the shared expert with the router and
  the latent reduction). The experts' latent inputs and gate-free down inputs are rounded when fitting and measuring.
  Calibration and sensitivity-table caches key on it.
- Runtime: `runtime/tech/e4m3_blocks.h`, a NEON kernel equal bit for bit to the reference function. `test_expert_widen`
  compares them on 131,072 values: random blocks over 2^-40 to 2^20, E4M3 midpoints and neighbours, tops just below
  powers of two, saturation, tiny values, ±0. On a 6-layer cut of the real checkpoint, 42.7 M rounded inputs of the
  FP32 reference (428 tokens of math text, a temporary check inside `tech_linear`, not committed) gave the same
  bits from both. Lowering writes the flag on flagged weights and a MoE's `round_inputs`, and keeps such
  compositions off the Metal paths. The runtime rounds in `quant_multiply_run` (a phase whose matrices read one input
  both ways runs once per kind), on the latent MoE's expert input and on gate-free experts' down inputs (SME,
  grouped and MX4 paths).
- The runtime rounds only with `MODEL_FP8_INPUTS=1` (off by default). On the cut (first 6 stored layers, 8-bit
  dense, MX4 experts, 4-bit head; five domains × 384 tokens) the native logits against the FP32 reference, which
  rounds: KL 0.0084 nats per token off, 0.0088 on (top-1 84.7% and 84.3%); with 16-bit activations
  (`RESIDUAL_INPUTS 63`) 0.0082 and 0.0087. The rounding turns the activations' small differences into whole E4M3
  steps. In the NumPy oracle a relative perturbation of 1e-5 of every rounded input moves 40 tokens by 0.008 nats
  per token with the rounding and by 4e-6 without. Not measured: `c2si gate` on a cut; `MODELC_LAYERS` does not cut
  the gate's teacher (`src/main.c:481`), so a cut binary was gated against the whole model (KL 11).
- Fixture drift (`check_hybrid_native`, nats per token; "before" is HEAD 806bdd4 with the packed reference not
  rounding, "after" rounds in the packed reference and in the runtime, `MODEL_FP8_INPUTS=1`):

| Case | native–NumPy before → after | native–packed before → after | packed–NumPy before → after | prefill–steps before → after |
| --- | --- | --- | --- | --- |
| M- 8-bit | 0.067 → 0.064 | 0.0048 → 0.014 | 0.068 → 0.078 | 2.9e-6 → 2e-5 |
| M- mixed | 0.17 → 0.16 | 0.017 → 0.026 | 0.15 → 0.15 | 7.7e-5 → 4.5e-4 |
| M-*EME 8-bit | 0.54 → 0.57 | 0.00058 → 0.015 | 0.52 → 0.33 | 1e-6 → 3e-4 |
| M-*EME mixed | 0.53 → 0.12 | 0.0013 → 0.01 | 0.57 → 0.28 | 4.5e-6 → 2.6e-3 |
| M-*EME MX4 experts | 0.61 → 0.64 | 0.00067 → 0.015 | 0.59 → 0.42 | 1.3e-5 → 2.9e-4 |

  Native against NumPy stays dominated by the quantized random weights; it is not closed. With the runtime off and
  the packed reference rounding, the residual-plane link differs from packed by 0.19 (M-*EME 8-bit) and the
  default link's long row by 0.010 (on: 0.021). The check selects the rounding and its limits are 0.04 (native
  against packed) and 4e-3 (modes); the compiler search keeps 0.025.
- Speed with `MODEL_FP8_INPUTS=1` against off, alternating runs, medians: the cut, `bench 64` with 64 decode steps,
  prefill 184.9 against 183.3 ms and decode 11.45 against 11.39 ms per token (+0.5%); 384-token prefill 853 against
  837 ms (+1.9%). The M-*EME fixture (mixed widths, MX4 experts), 256-token prefill +6.7% and decode +3%. The cut's
  `lower` (81,920 tokens, rounded calibration) took 1,298 s with a peak RSS of 6.0 GB (phase Q: 1,267 s).
- Compile resources: without `--memory`, `compile`, `bits`, `quantize`, `lower`, `gate` and `gate-teacher` take
  physical memory less a fifth (`memory_default`, `src/common/util.c`; 12.8 GB here) and every core. An inherited
  `MODEL_MEMORY` keeps them unbudgeted as before, so the tests run as they did; `quantize-layer` keeps its explicit
  flag. Lowered with the default and unbudgeted, tiny-qwen2, tiny-qwen3moe, tiny-inkling2 and the M-*EME fixture give
  identical `weights.bin`, expert files, `schedule.h` and `forward.h`. Qwen4 itself could not be lowered here: only its
  index and configuration are on disk.
- The gate teacher of the whole model (5 domains × 64 rows of 512 tokens, FP8 rounding, 2 h) is cached in
  `build/cache`; its NLL: en 2.129, it 2.459, code 0.855, math 1.158, reasoning 1.624 nats per token.

Open after phase F:

- Whether the whole model's gate prefers the runtime rounding: measured on the cut only.
- The FP32 reference rounds each expert's input again for every expert a token reaches
  (`src/reference/tech_moe.c:297`, through `tech_linear`, `src/reference/interpret.c:21`); the scalar rounding showed
  in samples of the gate teacher next to the widening of MXFP4 experts.

Phase P (compile time of large MoE checkpoints; every change generic; cut runs only, no full compile):

- Changes that only change how (bits checked): GPTQ repair builds its per-row systems 16 rows at a time and factors
  four rows side by side (6b51586); the compiler rounds E4M3 blocks with the runtime's NEON kernel (f6b2ec9); the
  readout scores up to 256 MiB of logits per pass over a tiled head (8bfa6eb); MXFP4 sources widen 32 values at a
  time with NEON (62d7ab3); calibration passes that tap only a two-matrix MoE's expert inputs or its shared expert's
  down input skip the routed experts (15764e2). Payloads of tiny-qwen3moe, tiny-qwen2, tiny-inkling2 and the M-*EME
  fixture (`compile --budget`) are byte-identical to HEAD 014869e's after each of them, and so are the sensitivity
  tables (the hybrid's apart from its key, which carries the reference build). On the 6-layer cut the `bits` table
  at `MODELC_MOE_ROWS=2` equals HEAD's apart from its key, and so does the allocation.
- A change of what is measured (068f6b9): pruned and ternary experts are measured on every layer only when
  `MODELC_MOE_LOW` offers them; the check layer still measures both for its probes. Without the offer the allocator
  never chooses them, so the allocation cannot change; tiny-qwen3moe's and the fixture's payloads are identical, their
  tables hold null for those widths off the check layer. A later `MODELC_MOE_LOW` run measures such a table again.
  `test_moe_small`'s tiny mode, which checks those widths on every layer, now offers them (d6a3702); its KL lines are
  the same as before.
- `MODELC_CACHE_CARRY=last` (calibration `--cache`, streamed stores, which the bound path uses): only the newest
  segment record keeps the carry; writing a record truncates the previous one to its codes. A resume reads every
  record's codes and the newest carry; a miss after a record without carry stops and names the cache (1a7de28). The
  fixture test runs with it (the second run reuses every layer, same payload, one record larger than all the
  others). Off by default: a changed setting at layer k can then only resume from the newest record.
- `MODELC_LAYERS` now also cuts `compile` and `gate` (the gate teacher is keyed on the layer count), so a cut binary
  is gated against the cut model's own teacher (aef0a59).
- Tests after aef0a59: the payloads above (`compile --budget`, `MODELC_MOE_ROWS=2`, `MODEL_MEMORY=2G`) are still
  HEAD 014869e's: tiny-qwen3moe e44d11c25bde110b (experts 7c364270b8d520e4), tiny-qwen2 867d35618cc0debb, tiny-inkling2
  b2b1da02c5f6089e (experts 59411cda9ce6e6e6), M-*EME 8860114871734877 (experts ddefe6b805e8f376). The recipe lines of
  `test-planning` and `test`, one at a time: 87 pass and 3 fail, the three that failed before this phase (`make
  test-chat`, `tests/test_qwen4_tools.py`, and qwen2.5-0.5b-instruct's model, tokenizer and reference tests); the run
  before d6a3702 also failed `test_moe_small` on tiny-qwen3moe. `make test-hybrid-native test-hybrid-reference
  test-mapped PYTHON=build/certify-venv/bin/python` passes.

Measured on the 6-layer cut (`MODELC_LAYERS=6`: 3 DeltaNet, 2 dense FFN, 1 attention+MoE layer; `--memory 8`,
`MODEL_MEMORY=10G`, other processes light):

| Run | HEAD 014869e (phase F) | Phase P |
| --- | --- | --- |
| `bits`, `MODELC_MOE_ROWS=2` | 1,428 s, RSS 6.1 GB; reference 35 s, MoE layer 689 s, 10 probes 581 s | 816 s, RSS 7.1 GB; reference 26 s, MoE layer 316 s, probes 353 s |
| `bits`, default 32 rows (81,920 tokens) | not run | 1,317 s, RSS 6.1 GB; MoE layer 758 s (a test ran beside it for its first 3 minutes), 5 other layers 66 s, probes 344 s |
| `bits`, default rows, first 7 stored layers (2 MoE) | phase Q, 2 rows: 2,445 s | 2,119 s, RSS 6.5 GB; reference 37 s; MoE layer 5 (check layer, ternary, 2 and 3 bits) 755 s, MoE layer 6 (2 and 3 bits) 630 s; 11 probes 506 s. The `.partial` kept 4.1 GB of codes for the probes (check layer and anchors) until the end. |
| `lower`, MX4 experts, 81,920 tokens | 1,298 s, RSS 6.0 GB; layers 42/169/41/163/42/576 s | 927 s, RSS 6.2 GB; layers 41/138/41/135/41/337 s; head and embedding about 190 s |
| `lower`, 3-bit experts | not run | 1,303 s, RSS 7.6 GB; MoE layer 712 s (GPTQ of 512 experts adds about 360 s) |
| `gate-teacher` of the cut (320 rows of 512, FP32 reference) | not run | 850 s |
| `gate` of the cut binary, teacher cached | not run | 1,082 s (prefill 64 and decode 16 rows per language), RSS 3.0 GB; inside the gate, worst bound +2.4% (math, decode), KL 0.0002-0.0003 |
| `link` | | 15 s |

Projection for the 44 stored layers (28 MoE, 12 DeltaNet only, 4 dense FFN), one `--budget` attempt, from the cut's
per-layer times; not measured on the full checkpoint:

| Stage | Estimate | Basis |
| --- | --- | --- |
| Gate teacher | 1.3-2 h, once per reference build | phase F measured 2 h for the whole model; the readout and widening changes took 30% off a 10-row score on the cut. Cached in `build/cache`, keyed on the binary's reference objects: these commits invalidate phase F's teacher. |
| Search reference panels (90 rows) | 0.4-0.6 h, once per reference build | 90/320 of the teacher |
| Sensitivity, 28 MoE layers | 4.9 h | 755 s for the check layer, 630 s for each other MoE layer (measured above); 16 other layers about 4 min |
| Probes (11) | about 1 h | 506 s on 7 layers, scaled by the reference's cost per row (whole model / 7-layer cut, about 7) |
| Calibration, MX4 experts | 3.1 h | 12 × 41 + 4 × 137 + 28 × 337 s + 190 s; each MoE layer whose experts get an affine width adds up to 360 s |
| C search panels (90 packed rows) | 0.5 h | assumed like the reference panels |
| Lower, link | 0.2 h | writing the 48 GB expert file; link is a clone |
| Native gate | 2-3.5 h | the cut took 18 min; the whole model reads most of a MoE layer's experts per prefill row and about 0.9 GB of experts per decode token from the SSD when they are not resident |
| Total | about 13-16 h | was about 20 h |

Disk, without `--cache` (codes, stream and scratch are unlinked files in `MODELC_TMPDIR`): sensitivity about 5 GB
of kept anchor and check-layer codes in the table's `.partial` directory (3-bit codes 1.31 GB per MoE layer, 2-bit
and ternary 0.91 GB; removed when the table is written); calibration grows the codes file to the payload (48 GB of
MX4 experts plus about 3 GB core) beside a 3 GB stream (81,920 tokens × 3072 × 3 streams × 4 bytes) and the
moments park file; lower punches each expert out of the codes file as it writes it to the expert file, so the peak
stays about 55 GB; link clones `weights.bin`. After the run the package holds about 51 GB. `--cache` stores every
layer's codes again in its records, so with all-MX4 experts it needs about 51 GB more (with `MODELC_CACHE_CARRY=last`;
130 GB more without it) and does not fit the 82-88 GB free.

Starting the full compile (not run): with no `MODEL_MEMORY` in the environment and no `--memory`, it takes memory
less a fifth and every core; codes, stream and scratch go to `MODELC_TMPDIR` on the data volume:

```
B=data/builds/NemoChonk-Nano-95B-A7B-P; mkdir -p $B/tmp
MODELC_TMPDIR=$PWD/$B/tmp build/c2si compile data/models/NemoChonk-Nano-95B-A7B-Preview -o $B/model \
  --budget 48000000000 --corpora data/corpora --sensitivity $B/sensitivity.json --report $B/report.json 2> $B/compile.log
```

A restart with the same binary and arguments reuses the finished sensitivity layers (`$B/sensitivity.json.partial`),
then the table, the gate teacher and the search panels (`build/cache`); calibration starts again. A rebuilt binary
changes the reference id and measures the teacher and panels again. 48 GB is about 3 GB below all-MX4 experts (47.9
GB) plus the core (about 3 GB, assumed): about a quarter of the experts at 3 bits (1.31 GB per layer against MX4's
1.71 GB) or narrower dense matrices, as the table prices them. If the gate fails, about 51 GB keeps every expert at
MX4, whose bytes are the checkpoint's own.

Open after phase P:

- The native gate's cost on the whole model is not measured; it is now the second largest stage.
- Calibration's MoE layer is dominated by moments (206 s of 927 s on the cut) and BLAS (163 s); `bound_text_sweep`
  still runs a two-matrix MoE row by row (row batching is off for MoEs with a second input), widening every expert
  once per row.
- Peak RSS of `bits` at 2 rows rose from 6.1 to 7.1 GB with `--memory 8` (the batched repair's buffers, which
  `quantize_prepared_bytes` counts); 3-bit experts in `lower` reached 7.6 GB.
- The FP32 reference still rounds each expert's input once per expert it reaches
  (`src/reference/tech_moe.c:297`), now with the NEON kernel.
- A crash during calibration without `--cache` restarts calibration; the sensitivity table (and its `.partial`
  layers), the gate teacher and the search panels are reused when the binary is the same.
