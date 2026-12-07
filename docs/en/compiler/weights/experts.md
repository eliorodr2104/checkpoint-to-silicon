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

---

[Handbook](../../README.md) · [Previous · Mixed precision](mixed-precision.md) · [Next · Matrix reuse](matrix-reuse.md)
