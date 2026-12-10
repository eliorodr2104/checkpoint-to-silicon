# Which experts use fewer bits?

**English** · [Italiano](../../../it/compiler/weights/experts.md) · [Español VE](../../../es-VE/compiler/weights/experts.md)

An expert contains a gate, an up projection and a down projection. The router decides when to use that group. Compression has two possible effects: it can change what an expert computes and it can change which experts contribute. Inkling illustrates both.

## Which weights are the reference?

Inkling 2 Mini ships experts in NVFP4 in 20 layers and MXFP8 in four. `nvfp4_widen` multiplies each E2M1 nibble by an E4M3 scale for its group of 16 coefficients and by an expert factor (`amax / denominator`). `mxfp8_widen` multiplies E4M3 values by `2^(scale_byte − 127)` per group of 32. `stacked_expert` separates the interleaved gate/up rows and reads down separately.

Those decoded published coefficients are the starting point. The ordinary C teacher uses float activations, so quality is relative to that execution of the published checkpoint. [Source decoder](../../../../src/frontend/nvfp4.c) · [C reference](../../../../src/reference/inkling.c) · [Mixed precision](mixed-precision.md)

## What do routing and calibration measure?

Inkling selects eight of 128 experts at each MoE application. For ordinary streamed MoE, `weighted_moment` uses the inputs sent to an expert, weighting each by its routing contribution raised to an exponent (default 1). `shrink` mixes in a pooled prior (default 4,096 tokens). Gate and up see the router's input, and down sees the gated intermediate.

Looped Inkling instead pools the gate/up input moment across visits to each stored layer and fits down with an identity moment. These statistics determine how to fit that expert's three matrices at a chosen width. [Streamed expert fitting](../../../../src/quant/experts.c#L69) · [Looped expert fitting](../../../../src/quant/calibrate.c#L1056)

Separately, sensitivity estimates a cost for each expert and width. A per-layer coefficient maps the weighted output error toward held-out KL divergence, a measure of how the token distributions differ. `unit_options` gives the allocator this estimated cost and the expert's bytes rounded to 16 KiB.

For example, an infrequent but sensitive expert can retain a higher width. The head and separate embedding compete at 3 or 4 bits in the automatic MoE plan. Other quantized non-expert projections take 4 bits. [Costs and eligibility](../../../../src/analysis/moe.c#L69) · [Measurement protocol](../../measurements/protocol.md)

## How can the same number of bytes protect a different domain?

With `--domain-alloc on`, a fresh MoE sensitivity pass accumulates each candidate width’s squared output error separately for English, Italian, code, math and reasoning. For a surviving expert, each token contributes in proportion to the square of its routing weight. For pruning, the measurement compares the original mixture with the mixture after the replacement expert enters. Inkling adds the contributions from all visits to the same stored expert. This reuses the outputs already computed for pooled sensitivity.

A domain that routed very few tokens to an expert gives a noisy estimate. The allocator blends its measured error with the pooled estimate, using eight prior assignments. It then tries a width plan for each domain, keeping the core fixed and the expert matrices within the original byte budget. It keeps a change only if the largest predicted domain cost decreases. A historical table without matching domain measurements uses routing frequency as a proxy. The plan reports which widths have measurements. Search and independent native perplexity checks still determine how well a prediction transfers to the whole model. [Allocator](../../../../src/analysis/moe.c) · [Regression at fixed bytes](../../../../tests/test_domain_alloc.c)

## Can an interrupted measurement resume?

With `--sensitivity FILE`, a routed MoE `bits` or `compile` run measures one layer at a time. It prints a line per layer with the layers done, the elapsed time and an estimate of the time left, and a line at the start of the reference pass, the layer sweep and the quality probes. When a layer ends, the compiler writes that layer's expert errors, projection pairs, route counts and domain tables, plus the codes kept for the probes, under `FILE.partial/`. Each file is written to a temporary name and renamed. Each carries a key built from the checkpoint hashes, the table version, the calibration rows, the weighting and prior, and the settings that change the numbers (router refit, low widths, projections, four-bit anchor, domain labels). The teacher's top tokens on the held-out rows are kept the same way.

After a stop, the same command restores every layer whose files check out. It replays the full-precision carry through those layers without measuring them, and measures the rest. A file with another key, a damaged file or a truncated one is ignored and its layer is measured again. A layer's measurement reads only that carry and its own tokens, so no layer depends on how another was quantized, and the table, the sidecar and the plan come out byte for byte as in an uninterrupted run. The directory is deleted once the table is written.

The replay still runs the full-precision experts of the restored layers, and the quality probes after the sweep always run again. Looped compositions (Inkling) measure a stored layer over several visits and keep no partial results. `MODELC_TEST_STOP_AFTER_LAYER=N` ends the process after layer N is saved; it exists for the regression only. [Partial results](../../../../src/analysis/moe.c) · [Resume regression](../../../../tests/check_bits_resume.py)

## When can P0 or T1 be chosen?

`MODELC_MOE_LOW` defaults to `0`. `1` offers P0, `2` offers T1, and `3` offers both. Each option still needs a sensitivity estimate. The eligibility ranks start at zero, using full-reference routing counts within the layer and breaking ties by expert ID. The allocator chooses among the eligible widths under its byte budget. [Compile setup](../../../../src/compile.c#L106) · [Allocation](../../../../src/analysis/moe.c#L80)

| Format | Automatic eligibility and runtime representation |
| --- | --- |
| 2/3/4 bits | The ordinary choices put gate, up and down of one expert at the same width. |
| P0, pruning | Protect ranks `0..K−1` from automatic pruning. The removed expert has no weight extent and its emitted table entry is `{0, 0}`. Routing excludes it before top-K selection. Inkling uses the bias for selection, then normalizes the unbiased sigmoid scores of the chosen experts and applies its route scale. |
| T1, ternary | Offer it beyond the estimated resident prefix. With the default 3 GiB `MODELC_MOE_PREFIX` and 24 Inkling layers at 3,244,032 bytes per aligned 3-bit expert, the first eligible rank is `floor(3 GiB / (24 × 3,244,032 B)) = 41`. The sidecar packs three-valued coefficients and the cold read path expands them to 2-bit codes for computation. |

The prefix above is a planning estimate. `write_experts` lays out surviving extents by the candidate's calibration routing counts, interleaving ranks across layers. The runtime budget determines which extents are resident. `MODEL_SKIP` is a separate approximate policy for selections that would miss in memory. An explicit `experts` width table can choose formats directly. It needs enough surviving experts to serve each layer’s top-K. [Expert file layout](../../../../src/lower/lower.c#L95) · [Native routing](../../../../runtime/tech/moe.c) · [Cold-read implementation](../../../../runtime/native.c#L2526)

## How does one ternary block fit on disk?

A T1 coefficient code `0`, `1` or `2` represents `−s`, `0` or `+s`, where `s` is the row unit times the group scale byte. With `s = 0.125`, the codes `0, 2, 1, 0, 2` mean `−0.125, +0.125, 0, −0.125, +0.125`. Their base-three value is 65. `t1_pack` stores `ceil(256 × 65 / 243) = 69` for those five trits, the representation its vector decoder expects. [Trit byte encoding](../../../../src/quant/quant.c#L1260)

A group of 4 × 64 coefficients uses 52 trit bytes and four scale bytes. Its four FP16 row units add 8 bytes once per tile. The reader restores the fixed zero bytes to `2` and expands the codes into the regular 72-byte 2-bit group layout. [T1 pack and scalar unpacker](../../../../src/quant/quant.c#L1248) · [Native unpacker](../../../../runtime/native.c#L2329) · [Round-trip test](../../../../tests/test_moe_small.c)

## What was selected in the 10.91 GB Inkling build?

The retained schedule for the 4 GiB compilation, before final host tuning, emits **237 P0**, **267 T1**, **233 at 2 bits**, **952 at 3 bits** and **1,383 at 4 bits**. That is 3,072 stored-layer expert positions, of which 2,835 are unpruned. The expert file is 9,951,903,744 bytes. Packed core plus experts total 10,899,679,488 bytes.

The first linked executable plus its expert sidecar total 10,907,837,344 bytes. The run offered both low widths, reused sensitivity and left router refit off. [Build measurements](../../../measurements/evidence.md#compilation-with-constrained-memory) · [Weight transformations](../../../design/weight-transforms.md)

For a build retained with `--keep-build DIR`, count the widths in its `schedule.h`. Each pair is `{offset, bits}` and the width `0` counts one pruned position. A completed compiler report also has `expert_width_counts` and per-layer `experts`. [Schedule writer](../../../../src/lower/lower.c#L162) · [Report writer](../../../../src/compile.c#L434)

```sh
python3 - DIR/schedule.h <<'PY'
from collections import Counter
from pathlib import Path
import re
import sys

text = Path(sys.argv[1]).read_text()
table = text.split('model_experts[MODEL_LAYERS][MODEL_EXPERTS] = {', 1)[1].split('};', 1)[0]
widths = map(int, re.findall(r'\{\s*\d+\s*,\s*(\d+)\s*\}', table))
print(dict(sorted(Counter(widths).items())))
PY
```

On the least-used quarter of experts in an earlier real layer-8 probe, measured KL was about 0.0027 for 2-bit, 0.0028 for T1 and 0.0038 for P0. The emitted width counts above describe a full candidate. Its 90 C search rows recorded code perplexity at +5.531%, above the 5% threshold. Whole-model native prefill and decode quality has a separate gate. [Layer probe and build evidence](../../../measurements/evidence.md) · [Native gate status](../../../roadmap/inkling.md#ink-gate)

## What does router refitting change?

Ordinary streamed MoE enables router refit by default. Inkling can opt in with `MODELC_MOE_REFIT=1`. The looped refit pairs the candidate's quantized activations with teacher router logits and fits one shared router per stored layer by ridge regression. Lowering stores the fitted BF16 router and keeps the separate selection bias. The 4 GiB build above used the checkpoint router. [Fit and targets](../../../../src/quant/calibrate.c) · [Router regression](../../../../src/quant/experts.c) · [Lowering](../../../../src/lower/general.c#L91)

On the 64-wide tiny model, rounding the native embedding lookup to FP16 reproduced every C lookup value across 24,064 elements. On identical inputs the first weighted RMS differed by at most 7.15×10⁻⁷. The first Q projection matched a scalar reconstruction of the native integer dots and residual planes bit for bit. All 111 routing differences across 6,016 assignments reappeared when the C router received the two different upstream inputs. With the same input its choices agreed. The rounding change brought the mean NLL difference closer to zero but worsened the median absolute row difference from 0.003751 to 0.006844 nat/token, above the 0.002 criterion. The default retains the original native lookup. [C lookup](../../../../src/quant/quant.c) · [Native lookup](../../../../runtime/native.c) · [Router replay](../../../../tests/test_inkling_native.c)

## Can one expert use two widths?

A gated expert first projects the same input through gate and up, combines their outputs, then projects the result down. The version-1 expert layout keeps gate and up at one affine width and lets down use another. For example, an entry `{"gate":3,"up":3,"down":4}` spends an extra bit per down weight. The candidate must declare `"expert_projection_version":1`. Uniform experts retain their scalar descriptors. The loader checks the expert tensors in the composition. It accepts both supported stacked gate/up weights and aligned gate, up and down matrices stored separately with a softmax router. For separate matrices the C scorer must locate down after two packed gate-width matrices, then unpack it at its own width. A mixed expert runs on NEON or SME, each matrix at its own width; it does not take the Metal path. Other experts keep their eligible backends. [Format](../../../../runtime/expert_format.h) · [Example candidate](../../../../tests/fixtures/tiny-inkling2-projection.json)

The packed extent includes all three projections and is aligned to 16 KiB. Changing one width can therefore leave the file size unchanged or add a whole alignment unit. `c2si bits --domain-alloc candidates --projection-candidates on`, with an ordinary weight budget and checkpoint, proposes a small set of equal-byte alternatives to the pooled baseline. It uses measured scalar differences within a calibration domain to choose *where to try* a width change. It can trade a down-width increase in one expert against a decrease in a second expert. Actual per-projection quality comes from scoring those candidates. [Candidate generation](../../../../src/analysis/moe.c) · [Domain and alignment tests](../../../../tests/test_domain_alloc.c)

The allocator can also choose these mixed widths itself. On a model that accepts per-projection widths it offers twelve extra options per expert: gate and up at *a* bits and down at *b* bits, with *a* ≠ *b* in 2, 3 and 4, and six with one ternary matrix, either ternary gate and up with down at 2, 3 or 4 bits, or gate and up at 2, 3 or 4 bits with ternary down. `MODELC_MOE_PROJECTION=0` turns them off; they are on by default only for models that accept the version-1 layout. The sensitivity pass quantizes each matrix once per width. It then replays the expert on the routed tokens for every pair from those matrices, with the same squared routing weight and the same split by domain. That adds twelve down products per expert and no new quantization. Each option costs its predicted error and its aligned extent bytes. When domain errors are used, a mixed option is offered for an expert only if every domain that routes to it has a measured pair error, and the usual worst-domain test applies. Pruning stays whole-expert. A ternary pair is offered under the same conditions as whole-expert ternary: `MODELC_MOE_LOW` allows it and the expert is not among those the mapped prefix would keep. The pair costs treat the down moment as that of the full-precision expert, as the scalar widths do. The plan lists each mixed expert under `projection_choices` with the bytes saved against the narrowest scalar width of equal error, the error against the widest scalar width of equal bytes, and its worst domain. The pair table is stored in the sensitivity cache (version 5) and in the domain-error sidecar. Older files are re-measured. [Pair measurement](../../../../src/quant/experts.c) · [Allocation and explanation](../../../../src/analysis/moe.c) · [Regression](../../../../tests/test_domain_alloc.c)

A plan with at least one ternary matrix carries `"expert_projection_version": 2`; plans without one stay at version 1 and are byte for byte unchanged, and a version-1 plan that names a ternary projection is rejected. In the expert file a ternary matrix is stored base 3, five trits per byte, and the other matrices of the same expert keep their ordinary layout; each extent is aligned to 16 KiB as before. The runtime unpacks the ternary matrices into the two-bit compute layout inside the slot, so a slot is sized for the unpacked expert, and an expert with any ternary matrix is never counted in the mapped prefix. Such experts run on NEON or SME, not Metal. [Format](../../../../runtime/expert_format.h) · [Lowering](../../../../src/lower/lower.c) · [Unpacking test](../../../../tests/test_expert_unpack.c)

The native executable checks a 40-byte layout record on the same file that serves expert reads. The record fits into alignment padding when available. Otherwise the file gains a 16 KiB page, which disqualifies an equal-byte alternative if it exceeds the budget. The record identifies the layout. The build report separately fingerprints the complete weights.

In the looped tiny fixture, eight of 64 experts changed and the complete expert sidecar still occupied 1,048,576 bytes. With NEON, resident and streamed weights produced identical scores. Across 376 synthetic next-token positions the NEON score differed from C by −0.018683 nat/token, or −0.003545 with residual planes. CPU+SME with the default precision differed by −0.019888, inside the 0.025 bound; it was −0.026496 while the mixed experts still ran on NEON. With int8 SME operands and residual planes the SME gap moved from −0.008219 to −0.023392, also inside the bound. These checks cover packing, dispatch and arithmetic. Independent five-domain quality against the original checkpoint still determines admission. [Native fixture](../../../../tests/test_table_native.c) · [CMP-DOMAIN-ALLOC](../../../roadmap/compiler.md#cmp-domain-alloc)

On the Qwen3 MoE fixture, all 16 experts used mixed gate/up and down widths. Their aligned sidecar occupied 786,432 bytes. The largest native/C NLL difference across English and Italian was 0.000580 nat/token. Prefill and stepwise decode matched on the same row. The same scores and greedy tokens survived three expert residency settings. [Qwen3 MoE](../../../../tests/test_moe_native.c)

### What happened on the full Inkling model?

C2Si moved bits between the down projections of two experts and recalibrated the downstream weights. Both plans had 10,899,679,488 bytes of packed weights. On the 90 rows used for selection, the new plan reduced code perplexity by 0.453% relative to the scalar control.

On a separate set of 64 code prompts of 512 tokens each, prefill perplexity rose by 4.827% for the scalar control and 5.053% for the new plan relative to the published checkpoint. That exceeded the 5% limit for a single domain. The scalar plan passed all ten domain and execution-mode checks. The code-aware plan was rejected before paired speed testing. [Paired search](../../../measurements/inkling-projection-search.json) · [Independent audit](../../../measurements/inkling-projection-gate.json)

---

[Handbook](../../README.md) · [Previous · Mixed precision](mixed-precision.md) · [Next · Matrix reuse](matrix-reuse.md)
