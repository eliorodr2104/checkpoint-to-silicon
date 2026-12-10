# From checkpoint to executable

**English** · [Italiano](../../it/compiler/pipeline.md) · [Español VE](../../es-VE/compiler/pipeline.md)

C2Si specializes both the **representation of a checkpoint** and the **program that runs it**. Weight fitting decides which coefficients to store and how. Lowering turns the model's operation sequence, dimensions, and operand locations into C. The system toolchain then compiles that C with the runtime kernels. The example below follows one attention matrix from Qwen2.5-0.5B-Instruct through all three stages.

## 1. Bind the checkpoint to operations

This checkpoint declares `model_type=qwen2`, 24 stored layers, width 896, and 14 query heads with two KV heads of width 64. The stored query matrix `model.layers.0.self_attn.q_proj.weight` has 896 rows and 896 columns. The key and value matrices have 128 rows apiece. The embedding and readout share weights. You can inspect this structure before fitting anything. The distinctive dimensions, BF16 checkpoint format, and tied readout are exercised by the model test. [Checkpoint test](../../../tests/test_model.c) · [Recipes](../../../src/frontend/recipes.c)

`main` calls `compile_model`, which calls `model_open`. The loader maps the safetensors data read-only, then `compose` matches the `qwen2` recipe. Its tensor-name pattern binds the query matrix to `SLOT_Q` of the `attn` operation. The resulting composition contains typed operations and an ordered list of layer applications. A plain Qwen block runs the sequence norm, attention, residual write, norm, feed-forward, residual write. In Inkling, the list can visit a stored layer again with the same weights and different attention or convolution state. [CLI](../../../src/main.c) · [Compiler](../../../src/compile.c#L592) · [Loader](../../../src/frontend/model.c#L250) · [Composition](../../../src/frontend/compose.c#L318)

The importer resolves the checkpoint recipe before opening the tensors. The configuration object is parsed once and reused to bind the graph. The recipe declares the expected storage layout and the rule for normalizing top-k expert weights. Both the reference and the emitted operations inherit that rule. A new checkpoint family still needs an explicit recipe for semantics that its tensor shapes cannot identify.

### Replaying one reference layer from shards

A checkpoint can split one layer across several files. For the bound-text decoder with one application per stored layer, `c2si apply-layer --deps` reads the pinned configuration, index and shard headers to list the tensors the operation graph needs. `c2si extract-shard` copies the selected tensor bytes from each verified source file and records both the source and fragment digests. The element type and shape are preserved at this stage.

The input to `apply-layer` includes the token IDs and the incoming FP32 residual state. This matters for a layer with per-layer embeddings (PLE), which looks up additional rows using the IDs. The output is the state that the next layer consumes. On the tiny fixture, the second stored layer used tensors from two shards. With the originals removed from the replay directory, all 16,384 output bytes for eight tokens matched the full-checkpoint reference.

For teacher scoring, the embedding stage forwards the first seven IDs of an eight-ID row and keeps the eighth as the last prediction target. Changing only that target changes the recorded row identity while preserving the incoming state. The first layer produced the same 14,336 bytes as the full-checkpoint reference for these seven positions. The same IDs and targets follow the residual state through each remaining layer. [File formats and CLI](../../spec.md) · [Executable comparison](../../../tests/check_layer_source.py)

A subsequent test followed the same seven positions from the embedding through all four tiny layers. Each stage checked the receipt from its predecessor with `--after`. All four states matched the complete checkpoint byte for byte. The check also caught a change to the final target, even though changing that ID produced the same embedding values.

The final `readout` combines the residual streams and applies the output projection to score the next token. It uses the weights named by the graph and evaluates all rows with the same scoring code as `c2si score`. On three tiny rows, all 21 predictions gave the same row losses and top-1 hit counts. A separate comparison verified the top token IDs and their log probabilities bit for bit. [Readout test](../../../tests/test_bound_carry.c)

A PLE layer can read its BF16 rows from the same table file used by the native executable. The reference checks the table index against a receipt tied to the source checkpoint. It then verifies each block before widening its values to FP32. In a two-layer fixture, each layer read 98,304 bytes from its 148,480-byte table for 37 tokens. The full 75,776-byte output state matched the reference in both layers. These are logical bytes requested. When successive token groups reuse the same block, the count includes every read. [Replay and corruption tests](../../../tests/check_layer_ple.py)

The compiler can produce this file one source shard at a time with `c2si export-ple`. It copies the original BF16 bytes into their final positions before releasing the shard. In a final read it checks every copied range against the source, then seals the block index. Feeding the tiny fixture’s shards in reverse order produced exactly the same file as exporting from the fully open checkpoint.

By default `lower-stages` clones the BF16 table. `--ple-bits 4|6|8` rewrites every row at one width. `--ple-bits mixed:BITS[:GROUP_ROWS[:MINWIDTH]]` chooses a width for each group of GROUP_ROWS consecutive rows (4,096 by default). MINWIDTH is the lowest width on offer: `4` by default, or `3` or `ternary`. Every width above it up to INT8 is offered too, in the order ternary, INT3, INT4, INT6, INT8. An INT3 row stores an FP16 scale and signed 3-bit samples, rounded to nearest with ties to even. A ternary row stores an FP16 scale and, for each sample, one of three values (minus the scale, zero or the scale), five samples to a byte, about 1.6 bits per value. The compiler picks the scale of a ternary row with four rounds of averaging the magnitudes above half the scale. BITS is the mean number of stored bits per table value that the finished file may use, counting scales, group padding and the width map but not the block index. For every row the compiler measures the reconstruction error at each offered width from the original BF16 values. It weighs the row by the number of times the calibration rows touch it through the hash, plus one, so an untouched row still counts. `--ple-ids SHA256:/IDS` supplies those rows. Without it every row weighs the same. All groups start at the lowest offered width. The compiler orders the possible upgrades by weighted error removed per byte, ties by layer and group, and applies them until the next one would exceed the budget. Equal inputs give the same plan and bytes, a larger budget never gives a larger weighted error, and a budget below the all-lowest size fails with a message that states that size. BITS can be below 4 only when INT3 or ternary is offered. A layer starts with a width map and stores each group in whole blocks at its width, so the native reader still reads one authenticated block per row. Tables written at one width, and mixed tables that use only INT4, INT6 and INT8, are unchanged. `apply-layer --ple-preview-mixed BITS[:GROUP_ROWS[:MINWIDTH]]` replays the packed search with the rows that the same planner would write when every row weighs the same. No real checkpoint has produced a mixed table, and no quality measurement of INT3 or ternary rows exists on real data, so their size and effect on predictions are not measured. [Mixed table test](../../../tests/test_ple_mixed.c)

### Which activations does the next stage receive?

Teacher scoring and weight calibration pass different tensors across the same layer boundary. When scoring eight IDs, the teacher forwards seven positions and uses the eighth ID as a prediction target. When fitting a layer, `quantize-layer` forwards all eight positions. It fits the current projections with the ordinary calibrator, packs their codes and computes the next residual state with those packed operands. Replacing that state with one produced by the checkpoint changes what the next layer learns to approximate.

On the vendor tiny checkpoint, three rows of eight IDs went through the embedding and four layers. The staged run reproduced the ordinary calibrator’s packed bytes for each matrix, its FP32 residual state at every boundary and its expert assignment counts. The test includes different widths in the recurrent projections and across experts. The largest stage wrote 163,840 bytes of codes. The ordinary calibrator allocated 688,128 bytes for its code file. These figures describe the fixture’s code files. Production disk use also includes fragments, activations and working space.

To resume, pass the preceding receipt with its SHA-256. It binds the checkpoint fragments, width plan, ordered input IDs, fitting policy, reference settings and incoming residual state. The compiler publishes the codes, new state and receipt together after checking their identities. The final vocabulary projection uses a different input. The ordinary fitter measures its second moment on the original checkpoint activations across every calibration position. To reproduce it, `apply-layer --calibrate` passes full rows through the original weights and `quantize-layer head` consumes the authenticated final state. In the three-row test its 49,152-byte input produced exactly the ordinary head codes in a 32,768-byte aligned file. The receipt records the exact byte range for later native placement. [Staged calibration](../../../src/quant/layer_stage.c) · [Byte-for-byte regression](../../../tests/check_layer_quant.py)

### Change the precision of a staged model

Compare two pinned bit plans before fetching weight fragments or running a fit.

```sh
c2si lower-stages "$layout" "$manifest_sha" --plan-reuse "$old_sha:$old_plan" "$new_sha:$new_plan"
```

`reuse_decoder_prefix_layers` counts complete decoder layers starting at zero. If an expert in layer 12 changes width, the first 12 layers can be reused. Fit layer 12 with `quantize-layer`, passing the saved layer 11 receipt. Continue from each new receipt to the end of the decoder. Earlier quantization affects the residuals and can change which experts later layers select. If only the readout width changes, reuse the entire decoder and refit the head from its BF16 calibration state.

Pass the ordered mixture of saved and new receipts to `lower-stages --bits`. A saved `apply-layer --packed` search carry can resume at the same boundary for the same search rows, mask and PLE settings. Score the changed suffix and readout again. The plan reports width compatibility. Actual reuse also requires matching source, producer, fitting settings, calibration rows and checked artifacts. Older receipts without a prefix digest require the same whole-plan hash.

## 2. Fit the data before generating code

The compiler tokenizes local corpora and measures the original checkpoint on held-out gate rows. Separate search rows guide candidate selection, and calibration rows expose the activations at each projection. For dense Qwen, the sensitivity measurement estimates the effect of 3–6-bit choices. `allocate_widths` uses that estimate under a storage budget.

`--bits FILE` can supply the widths directly. The default dense quality search can try more than one plan. MoE requires a size target or a width plan and can assign widths per expert. [Compiler decisions](../../../src/compile.c) · [Evaluation](../../../src/eval/eval.c) · [Mixed precision](weights/mixed-precision.md) · [Experts](weights/experts.md)

`quantize_model` collects input second moments and feeds the effect of earlier quantization into later calibration. For the query matrix, the compact path rotates the weight rows, selects integer codes with GPTQ, and fits the scales and offsets. The runtime later applies the corresponding rotation to each new activation. Fitting the matrix, measuring sensitivity and choosing the width belong to the build because the checkpoint and calibration inputs are already available. `quality_score` then runs the quantized C candidate on the search panels. [Calibration](../../../src/quant/calibrate.c#L1486) · [GPTQ and repair](../../../src/quant/quant.c) · [Scoring](../../../src/eval/eval.c#L158)

## 3. Write the driver and lay out its operands

`lower` appends the packed query matrix to `weights.bin` and places its byte offset and width in a generated layer table. `schedule.h` contains constants such as `MODEL_WIDTH`, `MODEL_HEAD_WIDTH` and `OPERAND_BYTES`, along with operand tables, rotation data, the prefetch plan and capability flags. `write_forward` writes C to `forward.h` using the composition's operation sequence. It emits a loop for the repeated dense block and calls shared functions such as `norm_tokens`, `attention_layer`, and `ffn_layer`. A residual write can be applied by the following normalization pass. The outline below leaves out the generated arguments. [Dense lowering](../../../src/lower/lower.c#L591) · [Forward writer](../../../src/lower/lower.c#L405)

```text
block_step
  per_token(step_embed)
  for each layer
    norm_tokens
    attention_layer -> quant_multiply_many(Q, K, V)
    norm_tokens
    ffn_layer
  norm_tokens
  readout_rows, when logits were requested
```

The forward writer resolves the operation order at build time. The shared kernels still receive operands and dimensions from the generated program. They use the actual token count, position and weight layout to choose work at runtime.

Inkling's `lower_general` emits calls by block kind and a `model_run` table with a weight row and state index for each application. Its expert payload goes in `weights.bin.experts`, with aligned extents ordered for runtime residency. [General lowering](../../../src/lower/general.c#L261) · [Expert writer](../../../src/lower/lower.c#L108) · [C and assembly](../hardware/assembly-and-c.md)

### How a matrix becomes an operand and its shape becomes code

Consider an affine Q4 projection with 2,304 columns. The four-bit codes, fitted scales and offsets stay in the payload. With `MODELC_EMIT_Q4=1` the generated C fixes the group width, the tile stride and the relative addresses of the loads. Clang translates intrinsics into instructions such as `USDOT`. At decode time the CPU loads the coefficients and multiplies them by the current activation. Multiple matrices of the same format and width can call that body with different offsets. Ternary weights or inputs with a residual plane follow their own paths. [Q4 emission](../../../src/lower/quant_emit.h) · [Real-model comparison](../../measurements/evidence.md#retained-inkling-runtime-comparisons)

The graph pass runs before buffer assignment. Three controllers with independent inputs can become one call. If the second reads the first controller's output, it must wait for that value. With `MODELC_MEMORY_PLAN=1` the compiler determines the last reader of each temporary row and can give its storage to a later operation. KV and loop state live longer. On tiny Inkling the temporary pool shrank from 16 buffers to 13 with identical prompt logits and identical greedy tokens after a context rewind. [Block transformations](../../../src/lower/block_plan.c) · [Buffer lifetimes](../../roadmap/compiler.md#cmp-memory-plan)

## 4. Link, tune, and verify what will ship

`runtime_link` makes the generated headers available to Apple Clang as it compiles `runtime/native.c` for macOS arm64. The core payload becomes read-only Mach-O data in `__MODEL,__weights`. An eligible Metal build also embeds the shader library in `__TEXT,__metallib`. After a first link on `--target host`, `tune` measures eligible choices such as thread count and backend crossover. The compiler appends the resulting defaults to the schedule and links again. Named targets use profile defaults. Native validation still runs locally and needs compatible hardware. The real request can still select a backend, cache format, or decode policy within the executable's capabilities. [Linker](../../../src/emit/link.c#L93) · [Tuner](../../../src/lower/tune.c#L1424) · [Runtime phases](../runtime/decode-and-prefill.md)

Set `MODELC_TMPDIR` to an existing directory for C2Si's temporary files while Apple tools keep the inherited `TMPDIR`. If `xcrun --find metal` returns a stub, set `MODELC_METAL` to the absolute path of a verified installed Metal compiler. The offline archive uses companion tools from the same toolchain. The tuning cache checks the contents of the library passed to the linker. The same bytes can be reused with a different temporary directory or compiler path. [Linker](../../../src/emit/link.c) · [Tuning cache](../../../src/lower/tune.c)

The final native search score checks agreement with the fitted C model. Then the native gate compares prompt processing and token-by-token decode with the original checkpoint. Read the exit status and JSON report. A quality failure can leave a binary on disk when it agrees with the C model. A disagreement outside the fidelity bound causes the compiler to remove it. The recorded dense runs used separate held-out panels. [Compiler checks](../../../src/compile.c#L869) · [Measurement protocol](../measurements/protocol.md) · [Measured results](../measurements/results.md)

## Inspect the artifacts

Run the example from the repository root with the compiler, checkpoint and corpora already present. `build/qwen-lowered` must be a new directory.

```sh
MODEL_DIR=data/models/qwen2.5-0.5b-instruct
build/c2si inspect "$MODEL_DIR"
build/c2si compile "$MODEL_DIR" -o build/qwen --target host --reduction 70 \
  --corpora data/corpora --keep-build build/qwen-lowered
build/qwen info
```

| Artifact | What it contains |
|---|---|
| `schedule.h` and `forward.h` | Model and target constants, offsets, layouts, and the generated calls. Available under `--keep-build`. |
| `weights.bin` | Packed matrices and auxiliary operands such as biases and norms. The compiler's floating-point work buffers and the original safetensors container are absent from this payload. |
| `build/qwen` | Native instructions and the mapped core payload. A MoE export also needs `OUTPUT.experts`. The standalone token-ID commands load the compiled model without the original core checkpoint. |
| `build/qwen.json` and tokenizer copies | Width and quality results, hashes, tuning and available measurements. Available tokenizer and template files are copied alongside an agreeing binary. Text chat still needs matching tokenizer and checkpoint metadata. |

`build/c2si link build/qwen-lowered/schedule.h build/qwen-lowered/weights.bin build/qwen-relinked` reuses the fitted operands for a runtime-only change. A different checkpoint or quantization choice needs new compiler work. The native process still allocates or grows request-dependent state, including KV and expert slots. [CLI and chat](../interfaces/cli-and-chat.md) · [Context and cache](../runtime/context-and-cache.md) · [Build options](../../spec.md)

---

[Handbook](../README.md) · [Previous · Inkling layer 8](../thesis/inkling.md) · [Next · Mixed precision](weights/mixed-precision.md)

## What does a cache-only lowering reproduce?

On M4, C2Si read a retained Inkling width plan and complete calibration cache, rebuilt the headers and linked a new executable. The new core and expert sidecar matched the original 10.91 GB build by SHA-256. The 48 model visits remained. The compiler reduced stored binding rows from 48 to 36 by sharing read-only data across repeated visits. Strict cache-only lowering took 195.63 s, including 118.2 s attributed to cache reads. It skipped 7,903,641,600 bytes of saved calibration activations after checking the record layout. Linking took 18.85 s, including 6.8 s in the linker subphase. The build had a 4 GiB cap and peaked at 1,949.58 MiB sampled RSS during linking. These times cover the complete commands under these cache conditions. [Phase measurements](../../measurements/evidence.md#second-lowering-from-the-inkling-calibration-cache)

The comparison used a retained-header relink as A and the freshly lowered binary as B. The machine instructions in `__TEXT,__text` went from 557,932 to 470,480 bytes. The zero-filled `__bss` increased from 242,031,960 to 250,420,584 bytes and `__common` stayed at zero. The executable file shrank by 82,016 bytes. These are package measures. A separate 6 GiB run measured scratch actually allocated by the runtime. In B, compiler-assigned slots reduced that row pool from 15 to 14 buffers (135 → 126 MiB) with either direct or interpreted dispatch. Across A and B the pool changed from 144 to 126 MiB. Peak group RSS in the paired package comparison was 5,417.45 MiB. [Mach-O, headers and memory counters](../../measurements/inkling-lowering-qualification.json)

Both relinks matched five archived prefill and five stepwise decode rows of the original executable. The original remains the one covered by the full quality gate. On the same short continuation, the package and all four dispatch/workspace cells matched logit checksums. In the two package ABBA blocks, B took 76.11 and 20.45 ms longer in prefill. The decode change reversed sign (+8.69 and −6.04 ms). The four-block workspace matrix also showed varying decode times. The recorded result is smaller text and fewer allocated row buffers with matched outputs on these inputs. The protocol leaves long requests and energy open. The runner removed 10,899,949,699 logical bytes of scratch files after verifying the retained copies. [Quality gate](../../measurements/inkling-gate.json) · [Matrix and package comparisons](../../measurements/evidence.md#second-lowering-from-the-inkling-calibration-cache)
