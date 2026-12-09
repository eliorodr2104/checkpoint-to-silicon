# Support matrix

**English** · [Italiano](../../it/support/matrix.md) · [Español VE](../../es-VE/support/matrix.md)

The recipe identifies checkpoint tensors and constructs the operations. The C reference executes them for calibration and evaluation. Lowering emits the native schedule, forward driver and packed operands. A named recipe, an isolated kernel check and a full model result establish different things. Start with `build/c2si inspect MODEL_DIR`. For an executable, use `"$BIN" info` to see its actual capabilities. [Recipe table](../../../src/frontend/recipes.c) · [Lowering](../../../src/lower/lower.c) · [Native capabilities](../../../runtime/native.c)

| Model or technology | Recipe and C reference | Lowering and native evidence |
| --- | --- | --- |
| Qwen2 / Qwen2.5 dense | Qwen2 recipe and dense reference. | Tiny Qwen2 link and Metal checks. Historical end-to-end compiles and native gates for Qwen2.5-0.5B-Instruct and 1.5B-Instruct. |
| Qwen3 dense | Qwen3 recipe with Q/K normalization when present. | Tiny Qwen3 feature checks. The dense Metal driver rejects Q/K norms. |
| Qwen3 MoE | Qwen3 MoE recipe and routed reference. | Tiny quality and runtime checks. Full Qwen3-30B-A3B ran with streamed experts. All five decode panels passed on the recorded build. Code prefill exceeded the gate. |
| Inkling 2 Mini | Looped recipe with block residuals, global and local attention, convolution and sigmoid expert routing. The reference reads the checkpoint's NVFP4 and MXFP8 expert operands. | General CPU driver with packed expert sidecar. Tiny native fidelity, context and conditional Metal checks. The uniform build has a short native/C check. The original 10.91 GB mixed executable passed the full held-out gate in both modes across five domains. The fixed-weight relink has separate parity checks. [Gate evidence](../../measurements/evidence.md#full-held-out-inkling-gate) |
| Llama, Mistral, Qwen2 MoE, Mixtral | Config and tensor recipes and shared reference operations for the supported shapes. | Shared lowering is available for eligible compositions. The measurements page supplies full-checkpoint evidence for the specific runs it lists. |
| Qwen4 text decoder | The C reference composes DeltaNet, gated attention, hyper-connections, routed and shared experts, and hashed PLE rows. | On the four-layer synthetic checkpoint, 8 × 320 prefill logits differed from the vendor reference by at most 1.04 × 10⁻⁷. The same fixture also runs as a native executable with mixed-bit weights. The linked 35B text executable returned one verified TUI reply. The independent gate is pending. |

The production Qwen4-35B-A3B executable and its expert and INT4 PLE sidecars totaled 30.13 GB. One greedy TUI turn returned `102` with a sampled process-group peak RSS of 3.83 GB. A separate run measured 64- and 256-token prompts and absolute next-token scores on 320 held-out targets. The independent gate against the BF16 teacher is pending. [35B functional check](../../measurements/qwen4-standalone.json) · [Native measurements and sample scores](../../measurements/qwen4-native-3g.json)

Compile the text path with `--qsa-context N` to enable Qwen Sparse Attention. With the official decoder, each indexed layer pools four consecutive keys and ranks complete groups. Each query attends to up to 512 complete groups and the unfinished group. Their selection can change at the next query, so earlier keys and values remain available. The compiler preserves the BF16 projection and the learned query and key normalization scales. The context setting in chat can then use the maximum in that executable. Actual KV residency grows with the positions used. At one million positions, the FP16 positional KV alone would require about 20 GiB for this decoder.

On a 99-token fixture with a 64-token attention budget, all 31,680 C logits matched the vendor’s stable top-k variant within 1.64 × 10⁻⁷. The default PyTorch top-k selected different groups at 14 exact cutoff ties. C2Si selects the earlier group at a tie. The indexed CPU path uses a direct DeltaNet scan by default. [QSA](../../measurements/qwen4-tiny-indexer.json)

The fixture stores BF16 weights in two shards. PyTorch 2.15.0 and Transformers 5.26.0 read those numerical values in FP32 on the CPU. The independent program records prefill logits, cached single-token logits and the carry after each layer. C2Si recomputes each causal prefix with its C reference. The largest discrepancy against the vendor’s cached result was 1.79 × 10⁻⁷. [PyTorch](../../../tools/make_tiny_qwen4.py) · [C2Si](../../../tests/check_bound_text_reference.py)

The native executable ran prefill and incremental decode after lowering and linking the core, experts and PLE table. On the eight-token sequence, it selected the same top token as the packed-weight C reference at all eight positions and agreed with the BF16 vendor reference at six. The increase in NLL against the vendor was 0.00698 nat per predicted token over seven predictions. Restarting a request with a changed suffix gave the same greedy tokens as a fresh process. [Native fixture results](../../measurements/qwen4-tiny-native.json)

A separate fixture with a 512-position limit completed the normal compile search. Native and packed C scored 90 synthetic rows across five domains. The default chunked DeltaNet prefill fell outside the fixture’s tolerance against tokenwise scoring. The opt-in direct scan matched the tokenwise scores exactly. [Compile comparison](../../measurements/qwen4-tiny-compile.json)

On the 512-position tiny fixture, staged lowering matched ordinary lowering byte for byte, including the driver, schedule, core, experts and PLE. Packed C replay matched the ordinary packed C result on 27,594 predictions from synthetic search rows independent of calibration. A separate gate set covered code, math and reasoning. After moving the linked package away from the build and removing the fixture checkpoint, the detached gate returned the same verdict and metrics as the ordinary gate. The gate counted 122,640 targets across prefill and decode. The complete 35B checkpoint still requires qualification. [Staged replay test](../../../tests/check_layer_quant.py) · [Relocation and gate test](../../../tests/check_link_staged.py) · [Trial receipt](../../measurements/qwen4-tiny-staged.json)

### Choosing a source checkpoint

Use the official BF16 safetensors for the first 35B qualification. The current text path reads their stacked experts and BF16 PLE rows. Calibration starts from the released weights, and the teacher uses those same original values as the quality baseline. This avoids applying C2Si quantization to weights that were already compressed. The separate official FP8 release uses 60.17 GB of safetensors. It stores routed experts as separate matrices with FP32 block scales and PLE as FP8 rows with a BF16 scale. [Official BF16](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/e45bb9529f2e6c3f4c2c91984926a3e1619f296d) · [Qwen FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/96ea0a8503cae69ab63ba4710bce595e50d2998e)

The baseline storage estimate is 60.57 GB, including 41.04 GB for the BF16 n-gram table. With the same core and Q4 experts, writing the table at 8, 6 or 4 bits gives estimated totals of 40.38, 35.26 or 30.12 GB before final link overhead. All three native readers passed the four-layer fixture. On three complete 35B experts, removing 64 of 512 intermediate channels together across gate, up and down changed the output vector by 25–30% relative L2 on held-out synthetic activations. [Paired fixture, BF16 samples and storage accounting](../../measurements/qwen4-compression-screen.json)

In the first 35B layer, 81,920 calibration tokens exercised all 256 experts, from two to 15,617 selections each. With a 4-bit embedding and first layer, the outgoing state differs from BF16 by 3.13–4.41% relative L2 across domains. On 90 separate sequences, turning the eight lowest-contribution experts ternary changed the layer output by 0.067–0.121% relative L2 against the Q4 control. Removing them and rerouting tokens changed it by 0.721–1.248%. [35B](../../measurements/qwen4-compression-screen.json)

The community 9B preview is a 3.27 GB GGUF with 48 routed experts per layer and a reduced n-gram table. The full-size Bartowski IQ2_XS is 23.59 GB and includes MTP. Both use a different input format from this compiler. The C2Si text profile with the BF16 table is estimated at 60.57 GB before the final link. Even reducing every expert would leave the 41.04 GB BF16 table. Compare complete distributions and held-out quality when testing a compact table. [9B preview](https://huggingface.co/AGofficial/Qwen4-9b-Preview) · [IQ2_XS](https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF)

The released checkpoint needs 113.68 GB to stage. Its text decoder at uniform four-bit precision would use about 2.25 GB for the core, 17.28 GB for routed experts and 41.04 GB for the BF16 PLE table and its index. During lowering the packed codes and output coexist. On one APFS volume the estimated peak for staging and building is 208.65 GB, including 15 GB left free for the host. These estimates come from the 33 file headers. [Storage calculation](../../measurements/qwen4-storage-plan.json)

The staged compiler can read each of the 33 BF16 weight shards once. For the four-bit decoder profile with a BF16 table, its dependency inventory projects 102.78 GB of free disk at startup and 113.65 GB of transfers. With 98.29 GB free, the two-visit route downloads the text shards a second time and transfers 188.89 GB. Both estimates include 15 GB for the host and 2 GB for workspace overhead. The actual peak depends on filesystem allocation and retries. [Staged build forecast](../../measurements/qwen4-storage-plan.json)

[Feature checks](../../../tests/features.sh) · [Tiny MoE](../../../tests/test_moe_native.c) · [Tiny Inkling](../../../tests/test_inkling_native.c) · [Technology checks](../../../tests/test_tech.c) · [Measured checkpoints](../measurements/results.md) · [Qwen4 roadmap](../../roadmap/models.md#model-qwen4)

## What a linked binary can do

| Capability | Conditions |
| --- | --- |
| Generation and inspection | `generate` supports greedy and sampled decoding. `serve` is a long-lived greedy or benchmark process. `score` and `logits` accept token IDs for evaluation. |
| Context and reuse | `info` advertises the positional KV formats. Looped Inkling also maintains per-application FP16 local rings and convolution state. Prompt reuse depends on retained state, restart position and backend. |
| Drafting | CPU prompt lookup works without a draft checkpoint. DSpark needs an eligible Inkling binary, the original BF16 readout and sidecar, and FP16 KV. Tiny tests cover verification and fallback. On two held-out prompts the BF16 depth-three drafter preserved greedy output and reduced decode from 9.40 to 0.92 tok/s at 6 GiB and from 14.21 to 1.03 at 8 GiB. [Inkling pilot](../../measurements/inkling-runtime.md#held-out-fixed-weight-runtime-qualification) |
| Backends | CPU/NEON is the common path. SME requires compatible hardware and shapes. Full or split Metal prefill is restricted to eligible dense schedules. Opt-in hybrid Metal runs selected operations in eligible schedules with CPU-owned state. ANE probes are standalone. |
| Agent integration | A local caller can launch the CLI or exchange requests and responses with `serve` over standard streams. The Python client supplies tokenization and chat templates. HTTP, MCP and tool execution are outside this interface. |

[Runtime protocol](../interfaces/cli-and-chat.md) · [Context and cache](../runtime/context-and-cache.md) · [Execution units](../hardware/execution-units.md) · [DSpark evidence](../../../tests/test_inkling_native.c)

## Which boundaries must a new composition cross?

`model_open` opens metadata and tensors. In `compose`, `recipe_of` looks up the declared type, `make_op` builds parameterized operations, and bindings associate tensor names with operand roles. `check_op` checks shapes and constraints. A recognized type is only the first step: incompatible tensor dimensions can still rule out that composition. [Checkpoint reader](../../../src/frontend/model.c#L250) · [Composition and checks](../../../src/frontend/compose.c#L244)

The reference must be able to execute the operations, and lowering must translate them to a driver. `lower_general_kind` distinguishes compositions with loops or particular residuals from the regular path. `emit_gpu_rule` separately checks eligibility for a Metal path. A checkpoint can therefore produce a working CPU executable with different GPU coverage. A support claim should say which boundary the test reached and on which checkpoint. [Lowering selection](../../../src/lower/lower.c#L589) · [GPU rule](../../../src/lower/lower.c#L287) · [Inkling example](../thesis/inkling.md)

---

[Handbook](../README.md) · [Previous · Research questions](../research/README.md) · [Next · CLI and chat](../interfaces/cli-and-chat.md)
