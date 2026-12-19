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
