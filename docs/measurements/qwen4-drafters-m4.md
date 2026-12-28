# Qwen4 on M4: which drafter, and at what depth

28 December 2026, M4 with 16 GiB, `MODEL_MEMORY=9G`. Three DFlash2 checkpoints and the model's own MTP head on Qwen4-35B-A3B
at the mixed 16 GB plan, linked from `d82f4fe` with the `--dflash` compile fix. [Every process, with its load and its token digests](qwen4-drafters-m4.json).

## Outcome

- **Best measured: `incoai/Qwen4-35B-A3B-DFlash2`, depth up to 7, chosen per step by `MODEL_DRAFT_ADAPT=1` and
  `MODEL_DFLASH_CONF=1`.** 29.9 tok/s against 25.1 without drafts on the same NEON path (+19%) over 11 texts.
- The gain is in copying, JSON, code and mathematics. Prose, Italian and one of the two raw continuations are slower than without drafts.
- **Its lead over depth 3 is not established.** The sweep gives 29.9 against 28.4, but one later clean pass of depth 3 reached 30.5.
- Nor is incoai's lead over RadixArk: it accepts slightly more, but at depth 3 with `ADAPT` alone RadixArk had 28.2 against 27.2, one
  clean round each. RadixArk was not run at depth 7 with both controllers.
- A fixed depth of 7 accepts the most drafts and is slower than no drafts (24.0 against 24.9): the controllers make it pay.
- **Not tested:** 8 GiB and `MODEL_DFLASH_TREE=1` with this configuration, and any speed on disk5, which is where the chat runs it.

## Finalists

Eleven texts, 128 tokens each, greedy, two rounds in mirrored order. All 24 processes completed. The Mac was in use, so a
process counts as clean only if no compiler, linker or other decoder overlapped it and other processes took under 130% of a
core. 17 of 24 pass: three overlapped a compiler or linker, four more had too much other load. An asterisk marks the
excluded rounds. Figures use the median per text over clean rounds, then the harmonic mean over texts.

| Arm | Rounds, tok/s | Clean tok/s | Against no drafts | Tokens per step | Step ms | Drafter ms | Expert wait ms | Read MiB per token | Peak RSS GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| no drafts, NEON | 24.1*, 25.1 | 25.1 | +0% | 1.00 | 39.8 | 0.0 | 7.1 | 17.5 | 9.00 |
| no drafts, runtime defaults (SME prefill) | 18.6*, 19.7* | – | – | – | – | – | – | – | 8.99 |
| prompt lookup, depth 1 | 11.2*, 23.8 | 23.8 | -5% | 1.20 | 50.5 | 0.0 | 8.4 | 19.0 | 9.03 |
| prompt lookup, depth 3, adapt | 21.6*, 24.8 | 24.8 | -2% | 1.17 | 47.2 | 0.0 | 7.6 | 19.2 | 9.01 |
| MTP Q4, depth 3 | 27.7, 28.4 | 28.1 | +12% | 2.82 | 100.7 | 17.6 | 15.3 | 24.2 | 9.36 |
| MTP Q4, depth 2, adapt | 26.9, 27.8 | 27.4 | +9% | 1.63 | 59.4 | 4.6 | 10.8 | 22.0 | 9.35 |
| MTP Q4, depth 3, adapt | 27.7, 26.8 | 27.3 | +9% | 1.75 | 64.3 | 5.9 | 11.1 | 22.4 | 9.35 |
| RadixArk, depth 3, adapt | 27.4*, 28.2 | 28.2 | +12% | 1.83 | 65.0 | 5.3 | 10.7 | 21.0 | 9.03 |
| incoai, depth 3, adapt | 26.1*, 27.2 | 27.2 | +8% | 1.76 | 64.5 | 5.3 | 10.8 | 20.6 | 9.00 |
| incoai, depth 7, adapt | 27.6, 28.8 | 28.3 | +13% | 2.06 | 72.9 | 6.1 | 11.1 | 22.8 | 9.00 |
| incoai, depth 3, adapt, confidence | 29.5, 27.2 | 28.4 | +13% | 1.63 | 57.5 | 4.0 | 9.9 | 20.4 | 9.02 |
| **incoai, depth 7, adapt, confidence** | 29.1, 30.6 | 29.9 | +19% | 1.98 | 66.2 | 5.7 | 11.1 | 22.0 | 9.03 |

Four arms and the control rest on one clean round. The runtime's default path has none, so this sweep does not say how much
is gained over it. An earlier 96-token pass of eight texts gave 23.8 for the default path and 25.5 for NEON, one round each.

| Text | No drafts | incoai 3, both controllers | incoai 7, both controllers | MTP 3 | incoai 7 against no drafts |
|---|---:|---:|---:|---:|---:|
| copy | 25.4 | 40.0 | 41.5 | 35.8 | +64% |
| json | 27.9 | 41.7 | 48.4 | 38.7 | +74% |
| prose | 25.7 | 24.6 | 24.3 | 23.7 | -5% |
| italian | 26.2 | 21.9 | 23.1 | 19.0 | -12% |
| code | 24.3 | 29.3 | 31.2 | 31.5 | +28% |
| math | 23.7 | 27.1 | 25.3 | 29.1 | +6% |
| gate0 | 27.0 | 27.1 | 25.5 | 25.2 | -5% |
| gate64 | 25.4 | 23.2 | 26.1 | 22.3 | +3% |
| m0 | 22.6 | 24.0 | 32.3 | 31.5 | +43% |
| m3 | 25.7 | 34.8 | 34.7 | 34.0 | +35% |
| m5 | 23.7 | 32.6 | 33.5 | 31.6 | +41% |

`gate0` and `gate64` continue raw corpus text; `m0`, `m3` and `m5` are GSM8K-style problems with reasoning on.

## Output parity

Every drafted process of the four campaigns emits exactly the tokens of the NEON control: 0 differing texts, clean or not. The default path
differs from NEON on 7 of 11 texts, first at token 7 to 108. That comes from the arithmetic of the SME prefill, not from
drafting. Compare a drafter with a control on the same prefill path.

## Drafters at full depth

Sixteen texts, 128 tokens, one round, all clean. DFlash2 proposes 7 tokens every step, without controllers.

| Drafter | Tokens per step | On 8 GSM8K-style texts | Copy | Prose | Italian | Code | Accepted / proposed | Tok/s | Peak RSS GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| no drafts, NEON | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | – | 24.9 | 8.99 |
| RadixArk | 3.45 | 4.58 | 7.47 | 2.49 | 1.51 | 4.23 | 1453/4027 | 23.9 | 9.03 |
| incoai | 3.53 | 4.62 | 7.47 | 2.70 | 1.51 | 4.54 | 1464/3963 | 24.0 | 9.01 |
| Universal | 3.44 | 4.42 | 7.47 | 2.31 | 1.46 | 4.54 | 1452/4056 | 23.7 | 9.03 |
| MTP Q4, depth 3 | 2.98 | 3.40 | 3.97 | 2.31 | 1.79 | 3.63 | 1363/2029 | 28.9 | 9.34 |
| MTP Q8, depth 3 | 2.98 | 3.39 | 3.97 | 2.27 | 1.76 | 3.63 | 1361/2035 | 28.4 | 9.68 |

The three DFlash2 checkpoints are within 3% of each other. Eight-bit MTP experts accept no more than four-bit ones and cost
384 MiB more.

## Depth policies

Eight texts, 64 tokens, two rounds, on the RadixArk drafter. One process of 32 is excluded.

| Policy | Rounds, tok/s | Clean tok/s | Tokens per step | Step ms |
|---|---|---:|---:|---:|
| no drafts | 22.0, 23.9 | 23.0 | 1.00 | 43.6 |
| prompt lookup, depth 1 | 24.8, 26.2 | 25.5 | 1.16 | 45.6 |
| MTP Q4, depth 2 | 24.1, 26.6 | 25.4 | 2.19 | 86.7 |
| MTP Q4, depth 3, `ADAPT=1` | 25.3, 25.7 | 25.5 | 1.55 | 60.6 |
| depth 2, no `FAST`, `SHARE`, `FIXED`, `KV16` | 25.1, 24.4 | 24.8 | 2.08 | 84.2 |
| depth 3 | 24.9, 24.2 | 24.6 | 2.25 | 91.6 |
| depth 3, `ADAPT=1` | 27.0, 28.5 | 27.8 | 1.61 | 58.1 |
| depth 3, `CONF=1` | 26.7, 26.2 | 26.4 | 1.90 | 72.0 |
| depth 7, `CONF=1` | 24.1, 23.8 | 23.9 | 2.10 | 88.0 |
| depth 3, `AUTO=1` | 25.6, 25.1 | 25.3 | 1.69 | 66.6 |
| depth 3, `AUTO=2` | 25.7, 25.0 | 25.3 | 1.56 | 61.4 |
| depth 3, `AUTO=3` | 24.7, 25.6 | 25.2 | 1.40 | 55.8 |
| depth 3, `TREE=1` | 26.5, 23.7 | 25.1 | 2.21 | 88.3 |
| depth 3, `SUFFIX=1` | 25.5, 24.4 | 25.0 | 2.19 | 87.9 |
| depth 3, `DRAFT_LOOKUP=1` | 21.9*, 24.4 | 24.4 | 2.19 | 89.6 |

`MODEL_DRAFT_ADAPT=1` gave the best result here. The two controllers were combined only in the finalists. `MODEL_DFLASH_TREE=1` was
screened only at a fixed depth of 3, where it gained nothing beyond the spread between rounds.

## The interrupted confirmation

A confirmation of seven arms over two rounds at 9 and then 8 GiB was stopped for a call after 3 of 14 processes at 9 GiB: no drafts 24.0*,
prompt lookup 27.0, incoai depth 3 with both controllers 30.5. **It never reached the chosen configuration. The 8 GiB half, and
`MODEL_DFLASH_TREE=1` with the controllers, were not run.**

## Size and memory

| Item | Bytes |
|---|---:|
| Drafter embedded by `--dflash`, any of the three | 304,829,440 |
| `model` without / with the drafter | 1,804,975,208 / 2,112,248,248 |
| Weights always in RAM without / with it | 1,789,415,680 / 2,094,245,120 |
| MTP sidecar, 4 / 8 bits | 557,137,920 / 959,791,104 |

At 9 GiB the embedded drafter takes 195 of 5,066 expert slots, also with drafts off. The package's `context_limit` stays 2,048.

## Chat defaults

`/draft dflash2` now sets `MODEL_DRAFT=7 MODEL_DRAFT_ADAPT=1 MODEL_DFLASH_CONF=1`, and `MODEL_DELTANET_DIRECT_TOKENS=8` on a binary
without a sparse attention index: the runtime cuts the depth to that value minus one, so the former 3 would have limited it to 2. Since
`a9874d8`, chat enables `dflash2` by default on links reporting `dflash: true` with `disk5` replay (when the context fits any dynamic
YaRN limit); `/draft off` or `MODEL_DRAFT=0` disables it. Shell values win. With `MODEL_DFLASH_AUTO` set the chat keeps depth 2 and adds neither controller,
because the runtime refuses the combination.

`MODEL_VERIFY_FIXED` stays `auto`. Every finalist used 2 and no run compares the two. `auto` can pick the same kernels and
falls back when expert reads dominate: in the 8 GiB check below it did so on 11 of 39 verifications.

The chat also differs from these runs in using disk5, `MODEL_EXPERT_READY=1`, aligned reuse and SME prefill where available. A functional check
of that exact environment at 8 GiB, three prompts of 48 tokens on the incoai package, gave the same tokens as drafts off.
It is not a speed measurement.

## Reproduce

Checkpoints: `incoai/Qwen4-35B-A3B-DFlash2@c57d1bbc`, `RadixArk/Qwen4-35B-A3B-Dflash2@162f0a55`,
`KyokoTanaami/Universal-Qwen4-35B-A3B-DFlash2@1713e236`. Add to the package's `link-staged` command:

```sh
--dflash "9b707b7f542bedc150929ccaa303f1d9a86214d9ea8dabdb24f09189373881a1:$INCOAI/model.safetensors"
```

```sh
# every arm except the runtime defaults
export MODEL_MEMORY=9G MODEL_KV=5 MODEL_REUSE=0 MODEL_PREFILL=neon MODEL_DECODE=cpu MODEL_GENERATED_Q4=0
export MODEL_PLE_PREFETCH=0 MODEL_DELTANET_DIRECT_TOKENS=8 MODEL_DRAFT_REPAIR=1
# the chosen configuration
export MODEL_DFLASH=1 MODEL_DRAFT=7 MODEL_DRAFT_ADAPT=1 MODEL_DFLASH_CONF=1 MODEL_HEAD_GREEDY=1 MODEL_DFLASH_FUSED=1
export MODEL_DFLASH_FAST=1 MODEL_DFLASH_KV16=1 MODEL_VERIFY_SHARE=1 MODEL_VERIFY_FIXED=2
```

The retained December 11 lowering was cloned with one extra line in `forward.h`, a pragma that silences the missing initializers of
fields added since. Weights are unchanged.

One `serve` process per arm and round, with a discarded four-token warm-up. Speed is the tokens after the first over `decode_ms`.
