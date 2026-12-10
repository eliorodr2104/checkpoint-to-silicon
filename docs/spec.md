# C2Si compiler interface

C2Si compiles a supported local text-model checkpoint for macOS arm64. The host driver is C, with Objective-C for Metal integration. It uses the system compiler, linker and Apple frameworks. Build from the repository root with `make -j1`, then use `build/c2si --help` for the available commands. [Command parser](../src/main.c) · [Supported compositions](en/support/matrix.md)

## Commands

| Command | Input and output |
|---|---|
| `c2si inspect MODEL_DIR` | Read configuration and tensor metadata, validate bindings and report the model composition. |
| `c2si extract-shard MODEL_INDEX SHARD SHA256 OUTPUT TENSOR...` | Extract named tensors from one verified source shard into a new safetensors file. The index supplies the shard assignments. Bytes, types and shapes are preserved. |
| `c2si extract-shard --batch MODEL_INDEX SHARD SHA256 GROUPS.json` | Read the source shard and validate its layout once, then publish several tensor groups as independent fragments. |
| `c2si export-ple MODEL_LAYOUT MANIFEST_SHA256 --deps` | List the unique original PLE table shards as NUL-terminated names. |
| `c2si export-ple MODEL_LAYOUT MANIFEST_SHA256 SHARD_DIR BUNDLE [--resume STATE_DIR CHECKPOINT_SHA256\|-] < SHARDS` | Assemble a canonical PLE bundle as original table shards arrive. Resume mode can recover the final receipt of an existing bundle. |
| `c2si quantize-layer MODEL_LAYOUT MANIFEST_SHA256 LAYER\|embed\|head --bits SHA256:/PLAN PREVIOUS\|- OUTPUT ... < IDS` | Calibrate a bound-text embedding, layer or readout from authenticated fragments and publish its packed codes. Decoder stages also publish the next carry. |
| `c2si lower-stages MODEL_LAYOUT MANIFEST_SHA256 --bits SHA256:/PLAN OUTPUT ... < RECEIPTS` | Assemble verified model-level and layer codes into the ordinary native link inputs. |
| `c2si apply-layer MODEL_LAYOUT MANIFEST_SHA256 LAYER\|embed\|readout --deps` | List the selected stage's original shard and tensor names as alternating NUL-terminated fields. |
| `c2si apply-layer MODEL_LAYOUT MANIFEST_SHA256 LAYER\|embed\|readout [--memory GIB] [--score] CARRY_IN OUTPUT [SHARD SHA256 FRAGMENT]... < IDS` | Build the initial carry, apply a bound-text reference layer or score a final carry using verified `extract-shard` fragments. |
| `c2si tokenize MODEL_DIR [FILE]` | Tokenize a file or standard input with the checkpoint vocabulary. Emit a token count and IDs. |
| `c2si score MODEL_DIR` | Read counted token sequences from standard input and score them against the floating-point checkpoint reference. |
| `c2si hidden MODEL_DIR FILE` | Write the layer residuals, final normalized state and logits of an input sequence as float32 for independent comparison. |
| `c2si route MODEL_DIR` | Measure MoE expert selection on local corpora. Select a split and token count, and optionally emit the routing trace. |
| `c2si bits MODEL_DIR` | Measure or load sensitivity and select widths for a storage budget. Emit a JSON width plan. |
| `c2si quantize MODEL_DIR BITS.json` | Fit the supplied widths against calibration data and evaluate the quantized C candidate. |
| `c2si lower MODEL_DIR BITS.json -o DIR` | Generate the schedule and forward driver and write the core payload and any expert payload. |
| `c2si link SCHEDULE.h WEIGHTS.bin OUTPUT [--target PROFILE]` | Compile and link the native model using matching retained lowering artifacts. |
| `c2si link-staged MODEL_LAYOUT MANIFEST_SHA256 LOWER_SHA256:/RECEIPT OUTPUT_DIR [--target PROFILE] [--languages LANGS]` | Verify a `lower-stages` receipt and link a standalone package without the original weight shards. |
| `c2si probe [-o PROFILE.json] [--ssd DIR\|off]` | Measure a machine profile. The optional SSD test creates a temporary 2 GiB file. |
| `c2si compile MODEL_DIR -o OUTPUT` | Run allocation, calibration, evaluation, lowering and linking. On a host target, tune supported execution choices. Record the validation verdict and measurements. |
| `c2si gate MODEL_DIR BINARY` | Evaluate an existing native executable on held-out prefill and decode panels against the original checkpoint. |
| `c2si gate-teacher MODEL_DIR OUT` | Export a fresh original-checkpoint reference for the full gate and print its SHA-256. Accepts the same corpora or frozen gate IDs, languages and memory budget as `gate`. |
| `c2si gate --teacher SHA256:/PATH BINARY --candidate-report SHA256:/PATH` | Run the full gate from a pinned teacher and a pinned compile report. The original weights may be absent. |

`link-staged` authenticates the lowered schedule, driver and payloads from the pinned receipt. It publishes a new directory containing `model`, required expert and PLE sidecars, prefixed config and tokenizer assets, and `model.json`. The lower directory and output parent must be on the same APFS volume for the verified clones. Its stdout acknowledgement gives `candidate_report_sha256`. Keep that digest and the report for the detached gate. Select the same domains as the teacher with `--languages` (all five by default). The report attests source and package identity. Search scores and quality results belong to the separate evaluation outputs.

A saved package works with `python3 frontend/chat/run.py --binary OUTPUT_DIR/model --prompt 'Your prompt'`. The command uses the tokenizer and required sidecars saved next to the executable, including after relocation.

Keep the teacher digest and candidate report digest from their trusted production steps. The teacher file contains the held-out token IDs. Keep it in private campaign storage. A detached gate verifies the ordered checkpoint digests, config, index, tokenizer assets, executable and required sidecars before scoring. The pinned compile report must include the gate protocol and context. The executable’s effective logit mask must match the report’s readout mask, and the teacher’s served domains and exact row order determine the requests. Both gate commands score 64 prefill rows and 16 decode rows per served domain under the full protocol.

The detached command stages APFS clones of the executable and its weight sidecars for verification and execution. Place compiler scratch on the same APFS volume as the candidate using `MODELC_TMPDIR` when necessary. Use `gate MODEL_DIR BINARY` with the original checkpoint for reports that predate `gate_binding`.

## Inputs and outputs

Supply a Hugging Face model directory with `config.json`, safetensors weights (single file or indexed shards) and tokenizer metadata. The recipe validates tensor shapes against its operations. The corpus directory contains English and Italian splits, plus code, math and reasoning for MoE evaluation. See [supported checkpoints](en/support/matrix.md) and [corpus preparation](../tools/make_corpora.py).

`extract-shard` writes one JSON receipt to standard output after publishing the fragment. It contains the pinned `source_sha256`, the `fragment_sha256` computed during writing and `fragment_bytes`. The fragment header records `c2si_source_shard` and `c2si_source_sha256` under `__metadata__`. Store the receipt with the shard's manifest entry at extraction time. A later reader must use that saved fragment digest to verify the file it receives.

For several groups from the same shard, pass an ordered JSON array such as `[{"output":"layer0.st","tensors":["net.layers.0.key"]},{"output":"layer1.st","tensors":["net.layers.1.key"]}]` with `--batch`. All groups share one whole-source SHA-256 verification. Each receives the same bytes and receipt as its individual extraction, including when two groups request the same tensor. On success stdout contains one JSON line per group in request order. Each output file is published atomically. If a batch is interrupted, keep the source shard until the requested fragments have been verified. A retry must use new output paths or remove its own unacknowledged files.

`apply-layer` reads `shards.json` from the layout directory and checks `MANIFEST_SHA256` against its bytes. The manifest contains `schema: 1`, `config_sha256`, `index_sha256` and a `shards` object keyed by original shard name. Every shard entry gives `source_sha256`, `file_bytes` and `header_sha256`. Put `config.json` and `model.safetensors.index.json` in the layout directory. Save each original JSON header as `headers/SHARD.json`, with exactly the bytes after the original eight-byte length and before the tensor payload. The pinned file sizes and original index validate the extents without opening the original source shards.

The layer number is zero-based. Supply one `COUNT ID...` row on standard input. The `embed` stage takes `-` in place of `CARRY_IN` and uses the original embedding to fill the first little-endian FP32 carry. A numeric stage consumes a carry and writes the result of the same application the reference runs. Each fragment needs its original shard name and the digest from its extraction receipt.

The default carry shape is `[COUNT, streams, width]`. Use `--score` for teacher scoring geometry, with the last ID as the final target and `COUNT-1` forwarded positions. Numeric stages in this mode require `SHA256:/absolute/path` for the incoming carry. Verify the same manifest, ordered ID digest and shape across stage receipts and pass each published carry digest to its successor. The ordered ID digest covers all `COUNT` little-endian uint32 IDs, including the final target. The receipt also gives model-wide descriptor, layer weight, PLE hash, PLE table and actual fragment sizes.

With `--score`, standard input can contain multiple rows with the same `COUNT`. Their FP32 carries are concatenated in that order. The stage opens and verifies each fragment once and reuses the loaded layer across rows. The receipt distinguishes positions per row and total positions, counts fragment opens and hash passes, and records the carry bytes read and written. The command publishes the carry after checking the complete input digest.

Place `--memory GIB` before `--score` to apply the compiler memory budget to a staged run. Fragment mappings belong to the reference model, so it can release source pages after widening an expert or a tile of the output projection. The receipt reports the requested budget in bytes. Actual peak RSS and physical footprint require process sampling.

To carry the provenance of a scoring run from the embedding through the decoder, retain the exact JSON emitted by each successful stage and its SHA-256. On the next numeric stage add `--after SHA256:/absolute/path/to/receipt.json` after the output path and before any PLE arguments. This verifies the immediate predecessor, its reference implementation, manifest, ordered IDs (including the targets), shape and output carry. A scoring embedding starts with `chain_steps=1`. Each verified layer adds one. A numeric stage run independently records zero. The new receipt includes the digest of the predecessor. Supply pins recorded when the trusted stages produced their receipts.

The chain also verifies `reference_settings_sha256` for the host and the four environment variables used by the normal reference cache key. Recreate any earlier stage receipts that lack this field before resuming a verified chain.

The `readout` stage requires `--score` and a pinned final carry. It reads the final hyper merge and readout head through the fragment provider and uses the ordinary reference scorer. The default output has one `ROW` line per input with an NLL sum, prediction count and top-1 hits, followed by the same `SCORE` total as `c2si score`. With `--after`, the receipt must come from the final layer in the chain. Publication follows verification of the full carry and fragment files.

To publish the gate teacher from a verified carry, use the same readout stage with a new output file:

```sh
c2si apply-layer MODEL_LAYOUT MANIFEST_SHA256 readout --memory 4 --score SHA256:/final.f32 TEACHER_OUT \
  --after SHA256:/last-layer.json --gate-rows GATE_IDS_SHA256:/absolute/rows \
  --languages en,it SHARD FRAGMENT_SHA256 FRAGMENT
```

Pin `gate_ids_sha256` from the pre-registered gate workload cohort. It hashes the domain mask and the canonical sequence of 64 rows of 512 IDs for each served domain. The readout checks it before scoring and takes the rows from the directory of `DOMAIN.ids` files. Feed the earlier stages those same rows in the order `en`, `it`, `code`, `math`, `reasoning`, including only served domains. The ordinary MoE domain selection applies. The layout manifest must also pin `tokenizer_json_sha256` and `tokenizer_fingerprint_sha256`. Supply the effective tokenizer files under the layout directory, including `tokenizer-source.json` for a declared codec. The fingerprint is empty for a legacy tokenizer. Original-teacher publication requires `MODELC_ROPE_SCALING` and `MODELC_REFERENCE_CACHE_FROM` to be unset. The output uses the same v1 format as `gate-teacher`. Standard output gives its SHA-256 and the pinned cohort and predecessor identities.

The bound-text path works from position zero and supports one application per stored layer. PLE dependencies include that layer's original BF16 table fragments by default. Add `--ple-bundle` after `--deps` to omit the table while retaining the original three I64 hash parameters. To replay from the canonical bundle, put `--ple-bundle RECEIPT_SHA256 RECEIPT BUNDLE` before the fragment arguments.

The PLE receipt contains `schema: 1`, `source_manifest_sha256`, `producer`, `index_sha256`, `row_bytes`, `payload_bytes` and `layers: [{layer, offset, rows}, ...]`. Record the byte offsets, row counts and `MODEL_PLE_INDEX_SHA256` from the canonical exporter or its generated schedule when it writes the bundle from the pinned checkpoint. Store the source manifest pin and the receipt SHA-256 at that time. The `producer` string records where the index pin was obtained. An exploratory bundle is suitable for a campaign once its receipt is tied to that campaign's authenticated source. Computing an index digest from a bundle received for replay cannot establish that provenance.

`export-ple` accepts NUL-terminated shard names from the same layout in any order, once per required shard. For one-at-a-time staging, place a shard in `SHARD_DIR`, send its name and wait for the JSON `event: "shard"` acknowledgement. Each acknowledgement follows whole-file and header verification, copying into the bundle's final offsets, closing the source and flushing the staged bundle. The receipt gives the source's logical and allocated bytes and the bundle's logical and allocated bytes at that point. The caller manages the source files.

Close standard input after the last acknowledgement. The producer checks coverage, reads the staged payload in canonical order to check each extent against the digest recorded while reading its source shard and compute the block index and full digest, and publishes the bundle atomically. Save the final JSON `event: "bundle"` line and pin its SHA-256 for `apply-layer`. The receipt includes `file_sha256`, `file_bytes` and `allocated_bytes` in addition to the reader's fields. Allocated bytes are the file's reported block count times 512. The assembler stages payload and index in the same file. Without `--resume`, a failed invocation requires all original sources again. Checked failures remove the unpublished staging file, and an interrupted process can leave its `.part.*` file.

For resumable export, start with `--resume STATE_DIR -`. Place the state directory and final bundle on the same filesystem. The producer locks the state directory and uses a single sparse file tied to the source manifest. Each shard acknowledgement includes `checkpoint_sha256` after the producer verifies the staged extents, flushes the file and publishes an immutable `CHECKPOINT_SHA256.json` in the state directory. Durably record that pin and the acknowledged shard in the controller before releasing its source. Retain the state directory through final receipt collection.

On restart, pass `--resume STATE_DIR CHECKPOINT_SHA256` with the last acknowledged pin. Pinned configuration, index and headers are required on every invocation. The producer verifies the stage identity and the SHA-256 of every acknowledged extent before continuing. Send only the remaining shard names. If a crash interrupted a shard or lost its acknowledgement, send that source again from the staging directory. Retaining past receipts lets an older pin recover even when a newer receipt reached disk. A changed acknowledged extent fails verification. Startup with `-` credits no prior bytes.

If the final bundle was already published but its receipt was lost, retry with the last shard pin and empty input. The producer checks the existing inode, extent digests, padding and index without changing the bundle. This mode adds local reads to verify new and restored extents. It uses the original sparse payload for publication, so it avoids a second full table file.

The reader checks the receipt's geometry against the pinned source layout, authenticates the appended index once, and verifies the requested blocks as it reads them. Its stage receipt records the verified PLE receipt SHA-256, index bytes, requested rows, block reads and logical payload bytes read. The full-file digest `sha256.ple` serves distribution verification. Reading selected PLE rows uses the pinned index digest.

`quantize-layer` uses the ordinary `bits` plan and calibration projection and expert fitters. Discover fragment dependencies with `apply-layer --deps`. Supply the exact complete calibration rows as `COUNT ID...`. Every ID contributes to the calibration moments. The separate `embed` stage accepts `-` for `PREVIOUS`. A numeric stage takes `SHA256:/path/to/receipt.json` from its immediate predecessor and opens the sibling `carry.f32`. The receipt binds the pinned checkpoint, width plan, ordered rows, fitting policy, reference implementation, host and reference environment, and incoming carry.

The command accepts `--memory GIB` and the same optional `--ple-bundle SHA256 RECEIPT BUNDLE` and fragment triples as `apply-layer`. It publishes a new directory containing `codes.bin` and `receipt.json`. The embedding and decoder stages also publish `carry.f32`. The code file is the stage's own GPTQ mapping. The receipt gives the byte extents of the codes and the routing counts over all calibration rows. It reports logical and allocated bytes for the package's data files, current fragment allocation and process peak RSS. File counters cover the named data files and fragment inputs. Transient calibration scratch has a separate lifetime and must be budgeted for admission.

`quantize-layer head` calibrates the readout using the original BF16 final state, as in ordinary compilation. Run `apply-layer ... --calibrate` from `embed` through the final decoder layer with the same complete calibration rows and original-weight fragments. Each numeric stage requires the previous receipt in `--after` and a pinned incoming carry. This mode forwards every ID. Scoring with `--score` forwards only the prefix, and ordinary `quantize-layer` advances the packed model. Keep `MODELC_ROPE_SCALING` unset for the original BF16 chain.

On a numeric BF16 calibration layer with a softmax router, `--calibration-domains COHORT_SHA256:/LABELS` after `--after` adds a `router_observation` to the receipt. Pass one domain byte per calibration row in input order. The indices 0 through 4 correspond to en, it, code, math and reasoning. The pin is the existing labeled `calibration_ids_sha256` for the whole cohort, covering its geometry, ordered token IDs and label bytes. The receipt gives rows and tokens by domain, including empty domains. Its `uses`, `weight_sum` and `term_squared_l2_sum` arrays are indexed by expert ID. The last statistic sums the squared norms of the expert's weighted outputs before the shared expert. It measures the local contribution removed by deleting that term with the other routes and weights fixed. The forward uses the original routing and emits the same carry.

Save the last BF16 receipt next to its `carry.f32` and pass its pin as `PREVIOUS`. Use the final hyper merge and readout fragments from `apply-layer ... readout --deps`. The head stage verifies the source, complete ordered rows, predecessor, carry contents and reference settings, then publishes one `head` code span without another carry.

### Lowering the stage packages

`lower-stages LAYOUT MANIFEST_SHA256 --deps` lists the original operands needed for placement as NUL-separated shard and tensor pairs. The packed matrices come from the stage packages, so the dependency list omits their original weights. Use `--deps --ple-bundle` when supplying a progressive PLE bundle. That keeps the original I64 hash parameters in the list and omits the BF16 PLE tables. The layout must also include the pinned tokenizer assets and `generation_config_sha256` in its manifest. Set the generation field to null when the original has no generation config.

For an experimental PLE candidate, append `--ple-bits 4|6|8` after the sealed bundle arguments. Lower into a new directory with the same plan, codes and fixed fragments. The exporter keeps the original hash parameters and recalculates the table offsets and authenticated block index. Each compact row stores a little-endian FP16 scale and signed samples of the selected width, rounded to nearest with ties to even. A 16 KiB block holds whole rows and ends with an authenticated format and row-width tag. BF16 remains the default. Link the candidate with its own schedule and receipt, then compare its gate against the same original BF16 teacher and held-out cohort as the BF16 package. This candidate keeps the original calibration and can reuse the fitted codes. `--ple-bits mixed:BITS[:GROUP_ROWS[:MINWIDTH]]` instead gives each group of GROUP_ROWS rows (default 4096) its own width, so that the table averages at most BITS stored bits per value including scales, group padding and width maps. The widths on offer are INT4, INT6 and INT8, plus INT3 (3-bit signed samples) when MINWIDTH is `3`, plus ternary (five trits per byte and an FP16 scale, about 1.6 bits per value) as well when MINWIDTH is `ternary`; the default is `4`. A BITS below 4 needs MINWIDTH `3` or `ternary`, and a BITS below the size with every group at the lowest offered width fails and names that size. `apply-layer --packed ... --search ... --ple-preview-mixed BITS[:GROUP_ROWS[:MINWIDTH]]` replays the search with the rows that the same planner writes when every row weighs the same. Add `--ple-ids SHA256:/IDS` (`COUNT ID...` rows whose IDs hash to the calibration cohort) to weigh rows by how often calibration touches them through the hash. Without it all rows weigh the same. The receipt gains a `ple_mixed` record with the budget, group size, lowest width, group counts per width and weighted error.

```sh
c2si lower-stages LAYOUT MANIFEST_SHA256 --bits SHA256:/plan.json OUT \
  --ple-bundle RECEIPT_SHA256 RECEIPT BUNDLE SHARD FRAGMENT_SHA256 FRAGMENT < RECEIPTS
c2si link OUT/schedule.h OUT/weights.bin BINARY
```

In `RECEIPTS`, provide one `SHA256:/absolute/path/to/receipt.json` per line in order from `embed` through the last decoder layer, then `head`. Each receipt uses the same builder, reference settings, manifest, calibration rows and widths plan. The packed chain links the embedding to all decoder applications. The head receipt records its separate BF16 predecessor. The necessary carry files may already have been released. Each receipt's sibling `codes.bin` is checked against its digest and canonical matrix spans. The writer also checks the calibration routing counts and uses them in the ordinary expert layout.

The command uses the full source readout. It accepts a widths plan and has no vocabulary-pruning option. Keep the candidate's actual readout and domain selection consistent when qualifying a gate. The lowering receipt describes the link inputs and their source. A native compile report and gate are separate.

The output directory is published only after the writer checks the stage data and flushes the artifacts. The stage packages remain read-only, so budget the retained code files plus the new core and expert outputs. A progressive PLE bundle is authenticated and cloned on the same APFS volume. When exporting PLE from original fragments, budget a new full PLE payload as well. A failed check leaves any existing output directory intact. An interrupted writer may leave its unpublished staging directory.

### Scoring the sealed search rows in C

Use the packed codes from each completed calibration stage for reference replay:

```sh
c2si apply-layer LAYOUT MANIFEST_SHA256 STAGE --memory 4 --score CARRY_IN OUTPUT \
  --after SHA256:/previous-search.json --packed SHA256:/plan.json SHA256:/quant/receipt.json \
  --search SHA256:/inputs/search.json SHARD FRAGMENT_SHA256 FRAGMENT < search.ids
```

For `embed`, pass `-` as the input and omit `--after`. For each numeric stage, supply its own calibration receipt and the previous packed search receipt. For `readout`, supply the calibrated head receipt. The head's calibration receipt links back to the original BF16 final carry. Its search replay reads the packed decoder's final search carry. An ordinary BF16 scoring stage rejects the packed search carry.

Freeze `search.json` before replay. Set `kind` to `c2si-search-workload-v1` and record `manifest_sha256`, `domain_mask`, `ids_sha256`, `readout_mask_sha256` and `calibration_ids_sha256`. Use the ordinary search fingerprints for the IDs and full readout mask. The search rows follow panel, domain and row order with six 512-ID rows per panel and domain. The `COUNT ID...` rows in the sibling `calibration.ids` must reproduce the selected packed stage's calibration digest. A search row that contains a complete calibration row is rejected. Preserve the separate source splits used to choose the rows.

`apply-layer ... STAGE --deps --packed` lists the original operands for that stage. Add `--ple-bundle` when using a verified progressive PLE bundle. Dense projections, routed experts, embedding and head read the stage's authenticated packed spans. The remaining operands, including the shared experts, retain their source precision. The PLE table still supplies verified BF16 rows. Each stage opens its code file and fragments once and reuses them over the batch. The decoder forwards the 511-token prefix and keeps the final ID as its target.

To screen a compact table before lowering, append `--ple-preview-bits 4|6|8` immediately after the search pin. Supply the verified BF16 bundle at each PLE layer. The reference encodes and decodes each addressed row with the native compact format and feeds its recovered features into the rest of the model. Prefix receipts from before the first PLE layer can be shared. After the first lookup, keep the same preview for all stages, including readout.

Alternatively, pass `--ple-preview-plan SHA256:/plan.json` in the same position. It selects a learned 3- or 4-bit codebook or ternary groups for search and pins the plan in subsequent receipts. Fit each codebook on separate training rows and retain their identity with the search record. The compact native writer currently accepts the three uniform widths. Selection compares each candidate against the same packed decoder with original BF16 rows and against the original teacher.

The readout publishes negative log-likelihood and prediction counts as `ROW` and `SCORE` records, in the same format as ordinary C scoring. Its receipt pins the search manifest, ordered IDs, effective readout, width plan and calibration stage. It records code file bytes, source fragment bytes and PLE reads separately. Search replay does not compute the truncated KL from the original teacher, and the final native quality gate remains a separate check.

### Recovering a staged calibration

Keep the pinned source manifest and headers, width plan, exact ordered calibration IDs and immutable receipts. After each layer, verify the carry and code file digests with the receipt before marking the stage complete. Release a raw source shard after verifying the receipts for every fragment still needed from that shard. Keep those fragments until calibration and native weight placement have consumed them. An interrupted calibration can resume at the next layer with the verified boundary carry and the already saved packed extents. For the BF16 head chain, release the preceding carry after verifying the next publication. Retain the small receipts and the latest carry. Budget each active chain's incoming and outgoing carries alongside the fragments, accumulated codes and scratch.

To select a separate local codec for a checkpoint, add `tokenizer-source.json` in the checkpoint directory:

```json
{"version": 1, "directory": "tokenizer-compat", "corpus": "ordinary"}
```

The directory is relative to the checkpoint. Use `.` for a codec staged in the checkpoint root. The selected `tokenizer.json` is required. `ordinary` treats added-token spellings in corpus text as ordinary input. `legacy` recognizes added tokens in corpora. Without a declaration, the compiler uses root `tokenizer.json` and the existing corpus policy.

Calibration, routing, search, gate corpora and vocabulary selection use one snapshot of the selected tokenizer files. An explicit selection adds `tokenizer.fingerprint_sha256` to the report. That identity covers the corpus policy and the snapshot’s file digests. The report lists each selected asset under `sha256` and the compiler copies the same bytes beside the binary. Cohort hashes still describe the token IDs used in each evaluation. The standalone `tokenize` command honors the declaration for file selection and uses `--ordinary` or `--segments` to control how it encodes the supplied text.

A dense build embeds core weights in the executable. A streamed MoE also needs the adjacent `OUTPUT.experts`. Models with per-layer embedding tables also need `OUTPUT.ple`. When the compiler publishes this sidecar, the report includes its full-file digest in `sha256.ple`. The digest covers the table, alignment padding and block index. Older reports can lack this field. Available tokenizer configuration and chat-template files are copied beside the output. The default report is `OUTPUT.json`. Core payload bytes, executable size and total distribution size measure different things. A failed gate returns exit status 2. A binary that agrees with its quantized C model can remain available for diagnosis after a quality failure. [Linker](../src/emit/link.c) · [Validation and report writer](../src/compile.c)

When invoking a local executable, give an absolute path or a relative path containing a slash, such as `./model` or `build/model`. The native validation process looks up a bare executable name on `PATH`. Current report output interpolates the checkpoint path and architecture into JSON strings. A double quote, backslash or newline in either value can invalidate the report. [Process launch](../src/common/util.c) · [Report writer](../src/compile.c)

## Allocation, scope and quality

| Option | Effect |
|---|---|
| `--budget BYTES` or `--reduction PCT` | Target weight storage. The reduction baseline uses two bytes per source tensor element. This can differ substantially from a packed checkpoint's file size. |
| `--quality PCT` | Set the allowed relative perplexity increase per served panel. The default is 5%. |
| `--bits FILE`, `--sensitivity FILE` | Supply explicit widths or cache sensitivity measurements. Sensitivity reuse checks input identity and the table version. |
| `--verification full\|sample\|search` | Full runs the independent native gate. Sample scores one held-out row per served domain in prefill and decode. Search checks the native binary against C on the search panels without computing held-out references or native gate scores. Both exploratory modes report native/C agreement and leave the full gate deferred. |
| `--domain-alloc on\|off` | Use domain-aware expert allocation during compile or bits. On the bits command, `candidates` emits distinct plans proposed at the same byte cap. |
| `bits --domain-alloc candidates --projection-candidates on --sensitivity FILE` | On a supported MoE, propose gate/up and down widths at the same aligned byte count using measured domain errors. A matching pooled table can replay the local measurements alone. Add `--require-pooled on` to stop before cold sensitivity or router-target creation when the table is missing or incompatible. |
| `--stop PCT` | Bound size-search attempts when the projected saving is small. Zero requests the complete search supported by the policy. |
| `--reconstruct on\|off` | Enable or disable dense block-level reconstruction. This fits quantized headers and norm gains where supported. |
| `--loop-passes 2\|3\|4` | Change the candidate's visits to an eligible shared block. The checkpoint's original schedule remains the quality reference. |
| `--languages en,it`, `--focus LANG` | Select prose languages and readout vocabulary, or adjust the relative loss allowance on other served panels. Masking preserves token IDs and necessary special tokens. MoE retains the three domain panels. |
| `--corpora DIR`, `--report FILE` | Supply calibration and evaluation inputs or select the report path. |

`MODELC_GATE_PARITY=1` runs the full 64-row prefill panel and compares two native decode rows per panel with the corresponding prefill rows. A mismatch in reported NLL, KL or top-token agreement expands decode to the full 16 rows per panel. The default measures all 16. The reported row counts define the scope of each verdict. [Gate](../src/eval/eval.c) · [Measurement protocol](en/measurements/protocol.md)

## Memory, tuning and reusable work

`--memory GIB` sizes compilation working memory. Disk-backed activation scratch and a tiled readout can reduce resident working sets. Native evaluation and tuning children share the remaining allowance. A smaller inherited native budget still applies. The expert-residency setting in the delivered model is a separate runtime control. [Memory and energy](en/hardware/memory-and-energy.md)

`--cache DIR` retains compatible calibrated segments. `--keep-build DIR` retains the chosen schedule, forward driver, core weights and expert payload in a fresh directory. A runtime change can then be relinked with `c2si link`. For an MoE relink, keep the lowered expert payload and the output on the same clone-capable APFS volume. The linker uses `clonefile` for the expert sidecar. For a schedule change at fixed widths, `lower --bits FILE --cache DIR --cache-only on --reconstruct off` restores compatible calibrated segments and fails on a missing or invalid record. This mode skips activation carry data after validating its extent. If router refitting is enabled, its cached inputs must also be present. The two original-checkpoint references can also be reused from an authenticated compiler producer. [Cache identity and relinking](design/compiler-pipeline.md)

`--target host` measures eligible choices on the current Mac and model. Named targets (`m2`, `m3`, `m4`) and saved JSON profiles use target defaults. `--prefer speed|eco` selects the preference for automatic backend choice. CPU features, threshold measurements, kernel eligibility and the request shape determine which path a particular invocation takes. Check the binary's `info` output for the available features. [Target profiles](../src/target/target.c) · [Host tuner](../src/lower/tune.c)

`c2si link SCHEDULE.h WEIGHTS.bin OUTPUT --target PROFILE` selects the same CPU as `compile` for `m2`, `m3`, `m4`, `host`, or a saved JSON profile. For `host`, the relink identifies the current Mac and uses the tuning defines already in `schedule.h`. With three arguments, it uses `-mcpu=native`. [CPU selection](../src/target/target.c)

## Native interface

Run `OUTPUT info` to inspect dimensions, expert-file size, KV formats and enabled backends. `generate`, `bench`, `score` and `serve` operate on token IDs. The text frontend uses the checkpoint's template and tokenizer. The runtime exposes independent controls for backend selection, total memory, expert residency, cache layout, drafting and diagnostics. [CLI and chat](en/interfaces/cli-and-chat.md) · [Native runtime](design/runtime.md) · [Verified measurements](measurements/evidence.md)
