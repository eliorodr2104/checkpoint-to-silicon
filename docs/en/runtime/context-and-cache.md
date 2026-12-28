# Context and cache

**English** · [Italiano](../../it/runtime/context-and-cache.md) · [Español VE](../../es-VE/runtime/context-and-cache.md)

Each attention application owns the keys and values (KV) needed by later tokens. Positional KV reserves address space and makes pages resident as the sequence grows. Inkling also has bounded FP16 sliding-window rings and separate convolution history. A stored layer can be visited repeatedly with shared weights and independent application state. [KV growth](../../../runtime/native.c#L618), [Inkling driver](../../../src/lower/general.c)

By default Qwen4 keeps positional KV in anonymous memory. The sparse index chooses the past positions that attention consumes. Disk-backed compact KV is available on decoders that advertise the capability.

In Qwen4 the ID of an accepted token and the two preceding IDs determine 16 n-gram table rows. Their addresses are available before layer 0. The default path fetches them at layer 1. In builds with `MODEL_PLE_PREFETCH=1`, single-token decode can start one authenticated row batch while layer 0 runs. The consumer checks the token, position, layer and row IDs and can fall back to an on-demand read. Expert IDs become certain when the router runs, and the historical KV groups become certain when the sparse index evaluates the query. These three signals give different amounts of time to hide a read. [M4 address replay and urgent-read measurements](../../measurements/evidence.md#which-qwen4-reads-can-start-before-demand)

With a 3 GiB budget on Qwen4 35B, the early reader delivered 5.21 tok/s and demand reads delivered 5.43 tok/s. None of the 16 batches was ready at consumption. Demand reads remain the default. [Fixed-weight comparison](../../measurements/evidence.md#fixed-weight-qwen4-35b-comparisons-on-m4)

## Disk-backed context with compact KV

New indexed executables use full causal attention by default and retain the whole KV history. Set `MODEL_QSA=1` to enable sparse selection. In `info`, `qsa_available` reports package support, `qsa` reports the active mode, and `qsa_default` gives the default. Older indexed binaries need a relink to gain the switch. Their indexed mode stays active until then. On indexed DeltaNet packages, both settings keep the direct FP32 DeltaNet scan by default.

Compilation-time verification follows the compiler's reference mode. A build requested with `--qsa-context` checks the native scorer with QSA enabled and records that choice as `native_qsa_scored`.

When a decoder supports compact disk spill (`kv_spill_available` with format 5 and `kv5` among its formats), `c2si chat` starts with `disk5` if the decoder resumes a chat only from a disk checkpoint (`disk5_turn_reuse`), or if KV5 for the whole context does not fit in `MODEL_MEMORY`. Otherwise it keeps KV5 in RAM. To keep it in RAM in every case, launch with `--no-kv-spill` or choose another format under KV cache in `/experiments`, or set `MODEL_KV` in the shell. Draft depth and external weight paths leave the cache selection unchanged. The runtime opens the temporary file lazily and unlinks it at once, so no spill file remains after exit. To select it explicitly, open `/experiments` and choose `disk5` under KV cache, or launch `c2si chat --kv-spill`. To place the temporary file on a specific volume, pass an existing directory to `--kv-spill`. The native setting `MODEL_KV_SPILL=/path/to/cache` selects compact KV5. The compiler identifies positional KV states from the attention operations in the model. Each visit that owns a history has its own records, including visits to shared weights. On Inkling only the growing global histories page to disk. The bounded local FP16 rings stay resident and count against the hot-cache budget. A model with only bounded rings or recurrent state has no positional history to page. Check `kv_spill_available` in the executable’s `info` to see which installed versions support disk storage.

The recent **keys** occupy a two-group FP16 ring. At 128 positions the existing compact kernel quantizes the group's keys to INT8 with a scale per channel. **Values** use INT8 from insertion, with one scale per row and KV head. For a state and group, the runtime pages the complete encoded record, including both sets of scales. Eviction therefore adds no quantization pass. The sparse mask determines which groups attention actually reads.

By default, the ring and hot records can grow to **1 GiB** within the process budget set by `/ram`. `MODEL_KV_SPILL_RAM` sets another limit, and `c2si chat` does so when the KV of the whole context can pass 1 GiB or the budget. Short requests allocate only the working pages plus bookkeeping. A dirty victim is written to a private per-session file on first eviction. With full attention, the store reads the next state's cold records while the layers in between compute, and evicts first the records just used, which the cycle over the states needs last. Sparse QSA masks read cold records on demand, and a record in active use stays pinned. Resetting the session discards the file. The QSA index, staging buffers, experts and other model state also count towards total memory. Native `METRICS.kv_spill` reports hot bytes, transfers and the time full-attention scans blocked waiting for read-ahead (`wait_ms`, excluding synchronous on-demand reads; [measurements](../../measurements/qwen4-disk5-scan-m4.md)). `/context` sets the conversation's token limit separately.

For the Qwen4 35B decoder, one group in one of the ten attention states takes 134,144 bytes (135,168 with the padding to whole disk pages), and the shared hot budget includes 2.5 MiB for their FP16 rings. With 1 GiB, 792 complete groups across all states fit, covering 101,376 positions. This is KV capacity calculated from the compiled dimensions. Achievable context and decode latency also depend on the index, experts and the host memory budget. [Runtime implementation and qualification](../../roadmap/models.md#ctx-spill)

For the three-pass Inkling package the eight global histories and forty local FP16 rings need about 697 MiB of KV5 data at 32,768 positions. A 1 GiB hot budget can therefore keep the entire history resident at the compiled context limit. Zero disk reads in that case are expected. The native tiny regression uses a smaller hot quota to force eviction.

## KV formats

| `MODEL_KV` | Positional keys and values |
| --- | --- |
| `0` | FP16 keys and values |
| `1` / `2` | Int8 rows or E4M3 rows, respectively |
| `3` | Int8 keys with FP16 values |
| `4` | KIVI keeps FP16 and adds grouped int8 keys for eligible reads from `MODEL_KIVI_FROM` |
| `5` | Compact uses grouped key codes and int8 values, with FP16 working storage for recent keys |

The binary advertises its supported formats in `info` as the `kv_formats` bitmask. For example, bit 5 represents format 5. Format selection affects the positional cache. Inkling's local attention rings keep FP16 storage. Completing or reopening a quantization group changes the available restart positions. [Format selection and rewind](../../../runtime/native.c), [attention storage](../../../runtime/tech/attention.c)

## Reuse and expert residency

`serve` can reuse a common token prefix while the state needed to restart it is retained. It accounts for ring overwrite limits and KV group boundaries. Eligible identical greedy requests can replay the committed prompt boundary. `MODEL_REUSE=0` gives a fresh-prompt comparison. [Prefix reuse](../../../runtime/native.c), [KV rewind](../../../runtime/native.c#L606)

On new binaries advertising `disk5_aligned_replay`, chat with disk5 and drafts off uses `MODEL_REUSE=aligned`. It keeps one private checkpoint on disk. It can resume at a complete prefill block or replay an identical prompt of at most one block. A change before the checkpoint triggers a full prefill. Experimental `MODEL_REUSE=turn` also resumes at partial boundaries, where different token grouping can change the output. Older binaries retain their original settings.

With `MODEL_REUSE=aligned`, set `MODEL_ALIGNED_PREFIX=N` to save a second FP32 checkpoint after N IDs. The second checkpoint is optional in the native runtime. Chat selects `auto` even with drafts off when the binary advertises `disk5_auto_prefix`. It requires disk5, a single-block prompt, NEON CPU prefill and a direct DeltaNet scan. On a CPU with SME the chat prefills with SME, so this checkpoint is used only if you start it with `MODEL_PREFILL=neon` and, on a build without QSA, where the direct scan is off by default, `MODEL_DELTANET_DIRECT_TOKENS` set to the block size, 1024 on a MoE model and 256 on others. That pays off only when each turn adds a few dozen IDs. Both parts need at least two IDs. The prefix must contain all key groups that a full prefill treats as quantized from the outset. A change to this cutoff or any prefix ID invalidates the previous copy. The first prefill can take longer. With `MODEL_DUMP_LOGITS` enabled, even a repeated input recomputes the tail.

Chat offers `/draft dflash2` for embedded DFlash binaries advertising `disk5_dflash_replay`. This experimental option requires disk5. Chat uses `MODEL_REUSE=aligned MODEL_ALIGNED_PREFIX=auto` unless explicitly overridden. The runtime selects the last complete KV group that leaves at least two tokens to process. It keeps an existing compatible split. Set a token count to override the split or `MODEL_ALIGNED_PREFIX=0` to disable the second checkpoint. `MODEL_REUSE=0` disables all reuse.

With disk5 on compatible routed models, chat computes ready experts while other reads finish (`MODEL_EXPERT_READY=1`). Selecting DFlash also enables the fast path, 16-bit draft KV, accepted-prefix repair and shared verification. Routed models use automatic verification kernel selection. On binaries with `compact_greedy_q4`, greedy chat reduces the Q4 head directly. DFlash can shortlist 16,384 rows on links advertising `draft_shortlist`. The target still verifies the full vocabulary. Explicit settings take precedence.

The target restores recurrent state from the checkpoint. The drafter reuses confirmed projections and pending features in memory without a second disk copy. Each model retains its own KV cache. `dflash_reused_kv` counts already projected draft positions and can be smaller than `reused_tokens`. After a ring wrap both models prefill from scratch. Partial replay with `MODEL_REUSE=turn` remains disabled with DFlash.

With `MODEL_REUSE=turn`, `MODEL_TURN_PREFIX=N` saves an additional checkpoint after the first N tokens of a longer prompt. When the request changes after the shared prefix, the runtime checks token IDs and restores the latest matching checkpoint. A prompt ending exactly at N must be recomputed if only the prefix checkpoint matches, since it has no final logits. The two checkpoints share the same disk5 KV records. `MODEL_TURN_FP16=1` halves the DeltaNet portion of each checkpoint. Both options default to off and may change generated IDs. Splitting prefill and saving the extra checkpoint can slow the first request.

MoE has another cache for expert weights. Its sidecar is ordered by calibrated use. A budget below the file size goes to reusable slots, which start with the most used experts up to a quarter of it; a budget that covers the file maps it whole. `MODEL_MEMORY` budgets core, workspace, KV, and expert residency within the process. `MODEL_BUDGET` limits the expert tier subject to the minimum slots needed for a token. `METRICS` exposes reuse, resident and compressed memory, and expert hits and read bytes. [Expert tiers](../../../runtime/native.c#L2419), [resident state and metrics](../../../runtime/native.c)

A slot count tuned at compile time for the matching budget takes precedence, and an explicit `MODEL_SLOTS=N` keeps manual control: what the slots leave of the budget is then a fixed mapped prefix ([measurements](../../measurements/qwen4-expert-residency-m4.md)). `serve` locks the slots in memory. When the system refuses part of the lock, near 9.8 GiB on a 16 GB Mac, it says so and drops the slots it could not lock. For a frequency-ordered package, `link-staged --expert-order SHA256:/absolute/path` applies a profile generated by `tools/draft_routes.py --expert-order FILE` to the working copy. The runtime can combine adjacent reads with `MODEL_EXPERT_PAIR=1`.

This example sends two identical greedy requests to a loaded binary using FP16 KV. The `reused_tokens` field shows what was retained on the second request.

```sh
printf 'generate 2 4 11 12 13 14\ngenerate 2 4 11 12 13 14\n' |
  MODEL_KV=0 MODEL_PREFILL=neon MODEL_DRAFT=0 "$BIN" serve
```

## Trace two chat turns through `run_tokens`

On the first turn the process receives token IDs. If it has no reusable history, `run_tokens` sends the entire prompt to `prefill`. KV holds the projected keys and values for a position and an application. The projection weights remain part of the model and can serve other prompts.

On the next turn the client renders the complete conversation again. The runtime compares the IDs with its retained history. The first changed ID gives only an **upper bound** on how much can be reused. A restart needs the surviving window rows, convolution state and a boundary compatible with the KV format.

`restart_position` finds a valid position and `kv_rewind` updates cache state. The runtime then calls `prefill(model, ids + reused, prompt - reused, reused)` on just the required suffix. Exact prompt replay has additional eligibility checks. [ID comparison and prefill call](../../../runtime/native.c#L4030) · [KV management](../../../runtime/native.c#L606)

If turn two is much faster, check `reused_tokens` before attributing the improvement to SME or weight precision. To measure a new prompt, count the tokens actually processed and match expert residency. The KV cache can be empty while expert weights are still in memory. [Requests from the chat client](../interfaces/cli-and-chat.md) · [Measurement protocol](../measurements/protocol.md)

---

[Handbook](../README.md) · [Previous · Prefill and decode](decode-and-prefill.md) · [Next · Execution units](../hardware/execution-units.md)
