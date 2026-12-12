# Prefill and decode

**English** · [Italiano](../../it/runtime/decode-and-prefill.md) · [Español VE](../../es-VE/runtime/decode-and-prefill.md)

A generated binary accepts token IDs. In `run_tokens`, a generation request first processes the prompt, which gives it the logits used to choose the **first** new token. The decode loop then feeds the chosen token back in and obtains the logits used to choose the next.

The generated CPU driver `block_step` works in both cases. Its arguments include token count `T`, the starting position, and whether logits are needed for every input or just the final one. [Request loop](../../../runtime/native.c#L4003) · [How the driver is generated](../compiler/pipeline.md)

## Prefill builds the state

`prefill` can send an eligible request to the dense Metal driver or split it across CPU and GPU. On the CPU it breaks the input into blocks of at most `BLOCK` tokens. Qwen's generated driver embeds the IDs and visits the layers in order for each such block. In `attention_layer`, the shared projection entry computes Q/K/V from the same input, `kv_store` saves K and V, and causality bounds which positions each query may attend to. Generation requests logits only after the final prompt token. With Inkling, the generated application list also updates local attention rings and convolution history. [Prefill](../../../runtime/native.c#L3450) · [Qwen attention](../../../runtime/tech/attention.c#L681) · [State and layouts](context-and-cache.md)

With many tokens, each pass can use a packed weight panel for several positions. Eligible matrix products can use SME, while the actual tile, alignment, and precision determine dispatch. Attention still reads prior context, and routing determines how many tokens each expert receives. A large prompt does not imply a large matrix product for every expert. [Kernel paths](../hardware/assembly-and-c.md) · [Expert block](../../../runtime/tech/moe.c#L308)

A gated DeltaNet layer carries a recurrent matrix from one token to the next. Set `MODEL_DELTANET_DIRECT_TOKENS=N` to apply the single-token update in order to each token in prefill blocks of up to N tokens. Larger blocks use the chunked scan. Both compute the same recurrence, but group floating-point operations differently. The default is 1. Measure the crossover for the deployed head width and block length. [Scan comparison](../../measurements/qwen4-tiny-compile.json)

## Prefill switches, off by default

Each switch is measured against the default by `tools/final_test.sh`; the ones that sum in another order can change the last bits of the activations, and rarely a token near a tie, the others change only the timing: `--steps link,check` compares the first tokens after a 512-token prompt, `--steps link,kernels` runs the profile and the prefill arm in ABBA order, and `--steps link,numerics` compares the logits at the last prompt position (`MODEL_DUMP_LOGITS=FILE` appends them after each prefill: a debugging switch, off by default) of ten prompts of 512 and 2,000 tokens from the quality gate's five test corpora between the default, NEON prefill and each switch: largest absolute difference, KL divergence, top-1 agreement and rank. NEON is the scale of how far two numerically equivalent paths lie from each other, and the report says whether a switch is closer to the default than NEON is, as close, or farther.

- `MODEL_SME_HYPER=1`: the three BF16 products of each hyper-connection read (down and inject on one input, then up) run as FP32 outer products on SME for passes of `SME_TOKENS` tokens or more, with the weights widened exactly, instead of NEON dot products. The matrices tile well: down is 256 rows by 8,192 columns (eight 32-row panels), up is 8,192 rows by 256 columns. Decode is untouched. [Driver](../../../runtime/tech/hyper_driver.c) · [SME BF16 product](../../../runtime/tech/bf16.c)
- `MODEL_SME_SHARED=1`: the shared expert's four BF16 products (gate, up, the mixing gate and down; 1.0 s of a 2,000-token prefill on NEON) run as FP32 outer products on SME for passes of `SME_TOKENS` tokens or more, with the weights widened exactly, instead of NEON dot products. PLE's key and value products are not included: `ple_inject` issues them in chunks of 16 tokens, below `SME_TOKENS` (32) and below the 32 tokens an SME tile holds. Decode is untouched. [MoE](../../../runtime/tech/moe.c) · [SME BF16 product](../../../runtime/tech/bf16.c)
- `MODEL_ELEMENTWISE=0` (the only switch here that is on by default): turns off the pool for prefill's elementwise passes, so the hyper-connection carry (expand, norm, mid, read, write), DeltaNet's convolution, gates and gated norm, and the gather and accumulation of each SME expert's token rows, run on the main thread alone, and the DeltaNet scan has one unit per thread instead of one per value head. Each of those passes works on independent tokens (the convolution on independent channels), so the default gives the same bits as this switch; it exists to measure `linear_prep`, `hyper_mix` and `linear_core` before and after (`--steps link,kernels`, arm `e`) and to rule the pool out if a result looks wrong. Passes under 16 tokens, and decode, always run on main. [Pool](../../../runtime/native.c) · [Hyper](../../../runtime/tech/hyper_driver.c) · [DeltaNet](../../../runtime/tech/deltanet_driver.c) · [Test](../../../tests/test_hyper_native.c)
- `MODEL_DELTANET_HEAD_UNITS=0` (on by default): the direct DeltaNet scan (`MODEL_DELTANET_DIRECT_TOKENS`, which defaults to the block size on QSA builds, so it is the scan of the measured prefill) goes back to one unit per thread, a head short for 32 value heads over 10 threads. By default it has one unit per value head, as the chunked scan has, so threads that finish early take more heads. Each head's tokens still run in order inside its unit and heads share nothing, so the bytes are the same; the switch is there to measure `linear_core` (arm `d`) and to rule the change out. Only prefill blocks of 16 tokens or more, with `MODEL_ELEMENTWISE` on. [DeltaNet](../../../runtime/tech/deltanet_driver.c) · [Test](../../../tests/test_deltanet_native.c)
- `MODEL_SHARED_OVERLAP=0` (on by default): the shared expert's BF16 products (decode and prefill) run again after the routed experts, instead of in the pool while a routed expert's read from the SSD is still in flight. By default the shared branch, which depends only on the layer's input, is computed just before the first blocking wait for a read (after the resident experts of a decode step or a block, or before the wait of an SME expert); its scratch is reserved before the layer's experts are issued, so growing it cannot shrink the expert tier under a slot being filled, and its contribution is still added after every routed expert, so the sums and the bytes are the same. It exists to measure `shared_gate_up`, `shared_down` and `ssd_wait` before and after (arm `o`). With `MODEL_SME_SHARED=1` the shared products stay after the routed experts (SME panels grow while they run). [MoE](../../../runtime/tech/moe.c) · [Test](../../../tests/test_expert_io.c)
- `MODEL_ROUTE_LISTS=0` (on by default): in prefill, goes back to selecting each token's experts from a BF16 router's logits on the main thread, and to scanning every route of the block once per expert to find its tokens. By default the selection runs over token ranges in the pool (each token reads and writes only its own logits row and route, with the same tie-breaking: the lower id), and one pass over the routes builds a stable list per expert, token order then rank, from the histogram's prefix sums, which the SME, NEON and GPU expert paths read. The pairs and their order are the scan's, so the bytes are the same; the switch is there to measure the serial `router` and `serial` time (arm `r`). Blocks under 16 tokens and decode select on main. [MoE](../../../runtime/tech/moe.c) · [Test](../../../tests/test_expert_io.c)\n

## Decode advances the same program a token at a time

With drafting disabled, the CPU generation loop usually invokes the same forward with `T=1`. Its positions grow and the existing KV and convolution state retrieve what earlier tokens contributed. Dense projections read packed weights again. Short projections and some attention work stay on the main thread to avoid a worker round, while larger phases use the pool.

CPU decode mainly uses NEON matrix products. Supported int8-key attention can still use an SME scoring kernel, and eligible dense builds can explicitly select Metal decode. These are separate decisions from which engine handles multi-token prefill. [Projection dispatch](../../../runtime/native.c#L2150) · [SME key scoring](../../../runtime/tech/sme_attention.c) · [Execution units](../hardware/execution-units.md)

## Inkling example from router to expert output

1. The general driver calls `moe_block` at each MoE application. For one token, `route_token` obtains the router logits and `moe_select` selects the top experts. Inkling ranks 128 sigmoid scores plus a learned selection bias, then uses **the unbiased selected scores** for the normalized and scaled contributions of its eight experts. Ordinary Qwen MoE uses the recipe's softmax rule. [Generated call](../../../src/lower/general.c#L547) · [Selection](../../../runtime/tech/moe.c#L21)
2. The runtime counts and groups tokens by expert. Expert data ordered toward the hot end of the sidecar may already be in the mapped prefix. If it is outside the prefix, `issue_experts` checks reusable slots and starts reads for the misses. The kernels wait for the slots they need. The next application's router can predict what to read ahead during single-token decode. A prediction affects residency. The actual next route still comes from its own activations. [Expert reads](../../../runtime/native.c#L2676) · [Prefetch](../../../runtime/tech/moe.c)
3. Each selected expert runs gate and up, combines them, and projects the result with down. The ordinary activation is `SiLU(gate) × up`. Inkling also applies the configured softcaps to gate and up. The runtime adds each down result times its routing weight, in expert-ID order. In prefill, a common expert can serve many positions in a batch and reach the SME threshold for that expert. In decode, the select, wait and compute work repeats at every application. Inkling 2 Mini has 24 stored layers and 48 applications per token. Keeping one stored copy of an expert saves file bytes; visiting it again still costs compute and can require a read. [MoE arithmetic and scheduling](../../../runtime/tech/moe.c#L308) · [Measured Inkling workload](../../measurements/evidence.md)

With all selected experts enabled, streaming changes where the operands come from. `MODEL_SKIP` is an explicit approximate decode option. It can drop a cold low-weight expert and reweight the others. Pruning and ternary are separate, build-time choices. [Expert allocation](../compiler/weights/experts.md) · [Runtime expert budget](context-and-cache.md)

## Which expert is worth reading now?

The compiler knows when the execution schedule returns to a stored layer. In Inkling the middle twelve layers appear three times per token. Returning to a layer gives its resident experts another chance to be used. The activation at that visit still determines which experts the router selects.

With `MODEL_EXPERT_SCHEDULER=1`, the runtime estimates how long a speculative read would take and how much of that time can overlap computation before the next use. If a read would take 3 ms and the runtime expects a 1 ms head start, at most 1 ms of wait can be hidden even with a perfect prediction. The policy also accounts for the cost of evicting an expert that may be needed soon. Demand reads have priority. A storage read already in progress can still compete for bandwidth.

The table in a newly lowered binary maps each routing operation to its stored expert group and the next visit to that group, including wrap to the next token. `"$BIN" info` exposes `expert_schedule_available`. During decode the runtime times successive visits and learns how often each rank of a router or history forecast appears in the actual next top-k. That gives candidates with different ranks different confidence even when they occupy the same number of bytes. [Emitter](../../../src/lower/expert_schedule.c) · [Decision and feedback](../../../runtime/tech/moe.c)

One scored read competes with the current cache occupant. The scheduler discounts the overlap by its estimate that the router will use the expert, charges for an unused transfer and for the part of the transfer that extends past the predicted time of use, then subtracts the estimated cost of reloading the victim. A positive estimate makes a read eligible. An urgent I/O request can still veto it. The next visit to a shared layer is known at compile time. Its timing and the experts it selects are estimates.

Compare the two policies on one freshly lowered executable. `IDS` is one native token row containing the prompt and a fixed continuation. Set `PROMPT` to its prompt length. Each ABBA block reports the difference in exposed expert wait in milliseconds per decode step. Read it alongside total decode time, bytes read and the logit checksum. [ABBA](../../../tools/bench_ablation.py) · [RUN-EXPERT-SCHEDULER](../../roadmap/runtime.md#run-expert-scheduler)

```sh
python3 tools/bench_compare.py ablate --baseline "$BIN" --experts "$BIN.experts" \
  --mode teacher-forced --input "$IDS" --prompt "$PROMPT" --threads 2 --memory 4G \
  --control MODEL_EXPERT_SCHEDULER=0 --change MODEL_EXPERT_SCHEDULER=1
```

The experimental path applies to exact, single-token decode with a compatible visit table and spare streaming slots. It can start one speculative read at a time. `expert_scheduler.considered` counts cold candidates evaluated, `read_bytes` counts speculative transfer bytes and `cancelled_for_demand` counts queued reads withdrawn when demand arrives. `decode_experts.wait_ms` measures main-thread waiting on **all** expert reads. Use a continuation long enough to visit cold experts repeatedly. If the enabled scheduler never makes a scheduling decision, the comparison reports insufficient evidence.

## Requests, speculation, and measurement

`serve` keeps a process open and can reuse a retained prefix for eligible requests. Generated token IDs are determined by greedy choice or sampling. Speculation proposes more tokens using prompt lookup, or DSpark on an eligible Inkling build with `MODEL_MTP_DIR=DIR` and FP16 KV (`MODEL_KV=0`). The target verifies proposals together in one pass. Proposal cost, expert reads and how many tokens the target accepts determine the speed benefit. `MODEL_DRAFT=0` gives a one-token generation baseline. [Verification loop](../../../runtime/native.c#L4003) · [DSpark state](../../../runtime/tech/mtp.c)

With `BIN` set to a compiled executable, this short benchmark processes four prompt tokens and feeds two supplied continuation tokens through decode. It keeps backend and input fixed, which is useful when comparing numeric or performance changes.

**How to read the input.** The leading `6` counts the six IDs that follow.

```sh
"$BIN" info
printf '6 11 12 13 14 15 16\n' |
  MODEL_KV=0 MODEL_PREFILL=neon MODEL_DECODE=cpu "$BIN" bench 4
```

Read `prefill_ms`, `decode_ms`, `decode_steps` and `reused_tokens` in `METRICS`. Ordinary `bench` uses the supplied continuation and a fresh prompt. Use `serve` generation for reuse or draft acceptance, and keep it separate from teacher-forced scores. `MODEL_PROFILE=detail` adds CPU decode phase measurements on stderr.

In the recorded real Inkling profile, 68.7 ms per token split into 49.3 ms of worker phases and 19.4 ms between them, with about 2.56 GB of weight traffic attributed to the operations per token by the profiler. That run used greedy decode, drafts off, and `MODEL_MEMORY=8` after a 26-token prompt. Both serial time and the volume of weights consumed matter, even on a machine with a fast matrix unit. [Measurement protocol](../measurements/protocol.md) · [Inkling measurements](../../measurements/evidence.md)

---

[Handbook](../README.md) · [Previous · Matrix reuse](../compiler/weights/matrix-reuse.md) · [Next · Context and cache](context-and-cache.md)
