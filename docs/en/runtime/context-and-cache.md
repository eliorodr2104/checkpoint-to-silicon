# Context and cache

**English** · [Italiano](../../it/runtime/context-and-cache.md) · [Español VE](../../es-VE/runtime/context-and-cache.md)

Each attention application owns the keys and values (KV) needed by later tokens. Positional KV reserves address space and makes pages resident as the sequence grows. Inkling also has bounded FP16 sliding-window rings and separate convolution history. A stored layer can be visited repeatedly with shared weights and independent application state. [KV growth](../../../runtime/native.c#L618), [Inkling driver](../../../src/lower/general.c)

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

MoE has another cache for expert weights. Its sidecar puts frequently used experts in a mapped prefix and stages other experts into reusable slots. `MODEL_MEMORY` budgets core, workspace, KV, and expert residency within the process. `MODEL_BUDGET` limits the expert tier subject to the minimum slots needed for a token. `METRICS` exposes reuse, resident and compressed memory, and expert hits and read bytes. [Expert tiers](../../../runtime/native.c#L2419), [resident state and metrics](../../../runtime/native.c)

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
