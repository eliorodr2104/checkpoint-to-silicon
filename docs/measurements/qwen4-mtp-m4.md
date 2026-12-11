# Qwen4-35B-A3B: speculative decoding with the checkpoint's own MTP head

Date: 2026-12-11. Machine: Apple M4, 16 GB. Build: `qwen4-mixed/staged-16p0` (the mixed 16 GB plan), relinked with the new runtime; compiler tree of this branch. Raw numbers: [acceptance](qwen4-mtp-acceptance-m4.json), [decode](qwen4-mtp-speculative-m4.json).

## Result

- **The head predicts well.** On the BF16 checkpoint, the first draft equals the next token at 83.7% of 3,820 positions (en 75.8, it 79.6, reasoning 81.7, code 88.1, math 93.2). The brief's gate was 0.5.
- **The runtime works and is exact.** `MODEL_MTP=1 MODEL_DRAFT=k` emits the same tokens as plain decoding on all 8 prompts × 128 tokens × 2 rounds, for k = 1, 2, 3 at 6, 8 and 10 GiB.
- **The speed gain is not there.** Decode tok/s against `MODEL_DRAFT=0`, same binary, ABBA, two rounds:

| MODEL_MEMORY | plain | k=1 | k=2 | k=3 | tokens/step (k=1,2,3) |
|---|---|---|---|---|---|
| 6G | 11.92 | 11.62 (-2.5%) | 11.01 (-7.6%) | 9.63 (-19.2%) | 1.85, 2.54, 3.02 |
| 8G | 16.23 | 16.84 (+3.8%) | 16.84 (+3.8%) | 15.27 (-5.9%) | 1.85, 2.54, 3.02 |
| 10G | inconclusive: the Mac was under memory pressure, base swung from 16.6 to 12.3 tok/s between the two halves of one ABBA pair; two runs in the JSON | | | | |

So this is a **no-go as a default**; the code stays behind `MODEL_MTP=1`. The offline estimate (+25 to +35%) does not survive the runtime.

## Why

At 8 GiB a plain step takes 61.6 ms. The drafted step takes 109.9, 150.8 and 198.0 ms at k = 1, 2, 3. Of that, the head is 5.2, 9.9 and 14.3 ms, and the rest is the verification block plus the replays: 1.70, 2.29 and 2.98 plain steps. The block does not behave like the offline cost model:

- The offline study counted only layer visits that wait on a cold expert (20.1 → 28.7 → 33.1 per block). That is about 44% of a step. The other 56% (DeltaNet, attention, hyper-connections, the routed experts' arithmetic) grows with the number of rows.
- A rejected block leaves DeltaNet, n-gram and KV state with the rejected rows in it. `forward_lookup_trial` restores the state and replays the committed tokens one at a time. That is 15%, 31% and 49% of the blocks at k = 1, 2, 3.
- The head costs 4.7 to 5.2 ms per draft: the lm_head readout is 3.2 of it (254 MB of 4-bit rows), the head's MoE 1.3, attention 0.9.

Tokens per unit of cost: 1.85 / 1.70 = 1.09 at k=1 before the head, 1.04 after it. If replays and the head were free the same numbers would give about +15%, +32% and +33% (an estimate: it assumes 45 ms per replayed token, which was not measured). What would make it pay is therefore not a better head. It is a verification that keeps a state snapshot per row and never replays, and a cheaper readout.

At 6 GiB the head's 557 MB (charged against the cap) and the extra expert traffic cost more than the accepted drafts return.

## What was built

Compiler (general, data-driven, no model name in the code):

- `src/frontend/compose.c`, `recipes.c`: a recipe may name a draft layer (`draft_prefix`, `draft_kinds_key`, `draft_tensors`). Its tensors bind into an extra row of the layer bindings; `composition.draft` holds the fusion matrices, the norms and the draft mixer. Without the recipe keys nothing changes (the tensors stay in `ignored`).
- `src/reference/bound_mtp.c`, `src/eval/mtp_accept.c`, `tools/mtp_accept.py`: the BF16 reference of the head and the acceptance measurement (`c2si mtp-accept MODEL_DIR VARIANT[,VARIANT] < 'LABEL PROMPT COUNT ID...'`). It reuses the bound-text layer path, so the head's layer is computed by the same code as a main layer.
- `src/emit/draft_pack.c`: `c2si draft-pack MODEL_DIR OUTPUT [4|8]` writes the head as a sidecar `model.draft`: BF16 dense tensors, FP32 norms with the +1 applied, the experts in groups of 32 with FP16 scales (int4 by default). 557 MB at 4 bits.

Runtime:

- `runtime/tech/draft.c`: the head step (fusion, hyper-connection read, attention over a window of 256 positions with its own K/V, MoE with 8 routed int4 experts and the gated shared expert, hyper merge, the main readout). `hyper_write` leaves each pass's final streams in a ring (hook in `runtime/tech/hyper.c`). `run_tokens` takes drafts from the head instead of prompt lookup when `MODEL_MTP` is set and forward lookup is enabled (`MODEL_DRAFT=k`, greedy, bounded memory, `MODEL_KV=0`, `MODEL_PREFILL=neon MODEL_DECODE=cpu MODEL_SKIP=0`).
- The sidecar is `<binary>.draft` or the path in `MODEL_MTP`. The head stays in anonymous memory: as file pages it was evicted between steps by the expert reads (the experts alone took 9 ms per draft instead of 1).

## Limits of the numbers

- The acceptance text is the build's greedy output, which starts with `<think>`: thinking-style prose, not plain chat replies. Code and math are probably flattering.
- 8 prompts × 128 tokens × 2 rounds per arm; the Mac was in use. The 6G and 8G pairs agree between rounds (8G k=1: 17.3 and 16.4 against 16.5 and 15.9 plain), the 10G ones do not.
- The depth was fixed per run. An adaptive depth (draft only when the head is confident) and a first draft from prompt lookup were not tried.
- The head's window is 256 positions, not the whole context; BF16 acceptance used the whole context.

## Reproduce

```bash
build/c2si draft-pack MODEL_DIR build_dir/model.draft 4
python3 tools/mtp_bench.py build_dir/model 8G 128 2 1,2,3 prompt0.ids prompt1.ids ...   # exits non-zero if a drafted arm differs from plain decoding
```
