# Prefill and decode

**English** · [Italiano](../../it/runtime/decode-and-prefill.md) · [Español VE](../../es-VE/runtime/decode-and-prefill.md)

**Prefill** reads prompt tokens in blocks, builds the attention and convolution state, and computes the logits for the first new token. **Decode** uses that state and appends the generated tokens in order. A `bench` request uses supplied continuation tokens, so two backends can process the same sequence even if their scores differ. `serve` keeps weights and session state open between requests. [Native runtime](../../../runtime/native.c), [runtime map](../../design/runtime.md)

## Why the work changes

- **Prefill.** Many tokens use each matrix. That amortizes weight reads and gives SME matrix tiles or eligible Metal kernels enough work to use their lanes. Attention, packed operand conversion, expert routing, and the final readout still contribute to latency. [SME dispatch](../../../runtime/native.c), [attention](../../../runtime/tech/attention.c), [Metal shaders](../../../runtime/prefill.metal)
- **Decode.** A one-token step usually uses NEON matrix kernels and the shared worker pool. Weights, the growing attention context, and any expert misses must be served again. Pool dispatch, short projections, and synchronization show up more clearly at this shape. [Pool and timing](../../../runtime/native.c), [expert routing](../../../runtime/tech/moe.c)
- **Speculative verification.** The target can check several proposed tokens in one pass. Prompt lookup proposes sequences already seen in the context. Eligible Inkling builds can use a separate DSpark drafter with `MODEL_MTP_DIR=DIR` and `MODEL_KV=0`. The target verifies proposals before accepting them. `MODEL_DRAFT=0` gives a one-token decode comparison. [Generation and verification](../../../runtime/native.c), [DSpark state](../../../runtime/tech/mtp.c)

## Read a benchmark

Set `BIN` to an existing compiled binary. This input has four prompt tokens and two forced decode tokens.

```sh
"$BIN" info
printf '6 11 12 13 14 15 16\n' | MODEL_PREFILL=neon MODEL_DRAFT=0 "$BIN" bench 4
```

Read `prefill_ms`, `decode_ms`, `decode_steps`, and `reused_tokens` in `METRICS`. The short request checks the protocol. For a comparison, hold the binary, token IDs, cache format, thread count, and memory budget fixed. Measure a fresh prompt and a reused prompt as separate cases. `MODEL_PROFILE=detail` adds decode phase measurements on stderr. [Protocol and profiler](../../../runtime/native.c), [benchmark driver](../../../src/eval/bench.c)

The recorded 68.7 ms per token for Inkling was a historical M4 decode run after a 26-token prompt, with 127 generated tokens and `MODEL_DRAFT=0 MODEL_MEMORY=8`. About 49.3 ms was in pool phases and 19.4 ms between them. The 2.56 GB of weights read per token and the serial time describe that run. The same profile is still needed on the current real build. [Inkling measurements](../../measurements/evidence.md)
