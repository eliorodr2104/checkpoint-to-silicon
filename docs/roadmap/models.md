# Long context and later models

[Roadmap](README.md) · [Status](status.md)

<a id="ctx-base"></a>

## CTX-BASE · KV formats, dynamic allocation, YaRN and attention compute

**Priority** P3 · **Models** long-context dense and MoE · **Area** context · **Stage** implemented · **Tiny** verified · **Real** dense partial, 1.5B/30B follow-ups under [CTX-QUALIFY](#ctx-qualify) · **Depends on** none

- **EN** Preserve exact behavior on supported dense paths below the YaRN switch, check growth and rewind without reallocation, and compare compact KV and SME against FP16 on the documented panels.
- **IT** Preserva il comportamento esatto dei percorsi dense supportati sotto la soglia YaRN, controlla crescita e rewind senza riallocazione e confronta KV compatta e SME con FP16 sui pannelli documentati.
- **ES-VE** Conserva el comportamiento exacto de las rutas densas compatibles por debajo del cambio de YaRN, revisa el crecimiento y el retroceso sin realojar memoria y compara KV compacto y SME con FP16 en los paneles documentados.
- **Evidence** Compact KV, dynamic page growth, long panels, YaRN and SME int8 attention are implemented. Dense 0.5B compact KV changed NLL by +0.00044 ± 0.00037 nat at 4k. YaRN preserved outputs below 32,768 and recovered needles at 48k and 64k on that model. A dense 32k prefill attention measurement went from 156 to 119 s with int8 scores, with +0.0018 nat at 4k. [Context tools](../../tools/long_panels.py) · [Cache formats](../en/runtime/context-and-cache.md) · [Runtime total budget](runtime.md#run-memory)

<a id="ctx-select"></a>

## CTX-SELECT · Page summaries and selected attention

**Priority** P3 · **Models** long-context dense and MoE · **Area** page selection · **Stage** experimental · **Tiny** native FP16 selection, rewind and fallback verified · **Real** pending · **Depends on** [CTX-BASE](#ctx-base)

- **EN** Build page summaries and score/select pages in RAM. Require exact output below the selection threshold or with unlimited K. Tune K, recent window and dense layers on the long panels, then time 30B at 32k.
- **IT** Costruisci riepiloghi per pagina e seleziona l’attenzione in RAM. Richiedi output esatto sotto la soglia o con K illimitato. Regola K, finestra recente e layer densi sui pannelli lunghi, poi misura il 30B a 32k.
- **ES-VE** Construye resúmenes por página y selecciona la atención en RAM. Exige una salida exacta por debajo del umbral o con K ilimitado. Ajusta K, ventana reciente y capas densas con paneles largos y mide el 30B a 32k.
- **Evidence** The FP16 [page-selection replay](../../tools/context_select.py) estimates attention from int8 page summaries and compares it with a separate dense oracle. It handles grouped query heads, causal and sliding bounds, sink mass and rewind. In a three-query fixture it read 170 group rows against 362 for dense and retained at least 99.55% of token attention mass. A constructed counterexample retained under 1%. These describe attention outputs in the replay. A native quality gate on long prompts is still required. [Reproducible cases](../../tests/test_context_select.py)
- **Implementation and next check** Dense FP16 attention can select pages before loading their K/V rows for one configured layer. The paired scorer evaluates both policies from the same prefix and counts steps that actually selected pages. Acceptance requires long-context quality and latency at matched memory. [Page tests](../../tests/test_attention_pages.c)

<a id="ctx-trace"></a>

## CTX-TRACE · Locality before SSD

**Priority** P3 · **Models** long-context dense and MoE · **Area** SSD locality · **Stage** implemented · **Tiny** dense Q/K/V export and capacity replay verified · **Real** trace pending · **Depends on** [CTX-SELECT](#ctx-select)

- **EN** Log selected page IDs and replay 64–1,024 MB warm caches. Proceed with a cold KV tier only if misses are at most 5% at 512 MB or less, or revise selection first.
- **IT** Registra gli ID delle pagine selezionate e simula cache da 64 a 1.024 MB. Prosegui con il tier freddo solo se i miss sono al massimo il 5% con 512 MB o meno. Altrimenti rivedi la selezione.
- **ES-VE** Registra los ID de las páginas seleccionadas y reproduce cachés de 64 a 1.024 MB. Avanza al nivel frío solo si los fallos son de hasta 5% con 512 MB o menos. Si no, ajusta la selección primero.
- **Evidence** The SSD probe covers 8, 16 and 64 KiB reads across queue depths 1–64 and a prefill read-back pattern. On a dense decoder, `attention-trace LAYER` captures the post-RoPE query, resident FP16 keys and values, and the NEON pre-projection output. The export is bounded to one layer, one request and 256 tokens. Two tiny layers with 49 tokens reproduced the native mixed output within 4.77×10⁻⁷ using the scalar dense oracle. Keeping one older page plus the latest page reduced logical KV-group rows per layer from 2,450 to 1,874, with minimum retained mass of 25.66% and 21.13%. These short traces provide a correctness check. The offline replay accepts `--locality-only` and byte budgets for a per-state LRU. It distinguishes compulsory and invalidation misses from capacity misses and reports whether the working set fits. In an 8 KiB fixture there were four capacity misses at a 1 KiB budget and zero at 64 MiB. A long-context, multi-state trace is still required for the SSD decision. [Locality replay](../../tools/context_select.py) [Native export regression](../../tests/check_context_export.py) [SSD probe](../../src/target/target.c#L340) · [Existing expert-tier simulator](../../tools/simulate_tiers.py)

<a id="ctx-spill"></a>

## CTX-SPILL · Conditional KV cold tier

**Priority** P3 · **Models** long-context dense and MoE · **Area** SSD-backed KV · **Stage** conditional · **Tiny** pending · **Real** pending · **Depends on** [CTX-TRACE](#ctx-trace)

- **EN** Qualify SSD read-back of selected KV pages after the locality decision. Require exact greedy and score parity with a one-byte, 64 MB and full cache. Measure I/O, latency and writes, and account for the expert/KV split under one budget.
- **IT** Qualifica il rientro da SSD delle pagine KV dopo la decisione sulla località. Richiedi parità esatta dei token e degli score con cache da un byte, 64 MB e completa. Misura I/O, latenza e scritture, col budget condiviso fra esperti e KV.
- **ES-VE** Valida la lectura desde SSD de las páginas KV una vez decidida la política de localidad. Exige la misma salida greedy y los mismos puntajes con cachés de un byte, 64 MB y completa. Mide E/S, latencia y escrituras con el presupuesto compartido entre expertos y KV.
- **Evidence** The candidate uses an unlinked spill file, a shared reader, coalesced misses and read/write counters. The existing SSD target probe and expert read path provide comparison points. [SSD read patterns](../../src/target/target.c) · [Expert read path](../../runtime/native.c)

<a id="ctx-prefetch"></a>

## CTX-PREFETCH · KV prefetch one layer ahead

**Priority** P3 · **Models** long-context dense and MoE · **Area** KV prefetch · **Stage** validation · **Tiny** 64 addresses and byte-identical attention on fixture · **Real** 32k decode pending · **Depends on** [CTX-TRACE](#ctx-trace), [CTX-SPILL](#ctx-spill) for SSD reads

- **EN** Compare previous-token and optional query hints on the trace. Report recall and matched ABBA decode at 32k with identical output.
- **IT** Confronta sulla traccia i suggerimenti dal token precedente e, se utile, dalla query. Riporta richiamo e misure ABBA di decode a 32k con output identico.
- **ES-VE** Compara en la traza las pistas del token anterior y, si vale la pena, de la consulta. Registra cuántas predicciones aciertan y mide decode ABBA a 32k con la misma salida.
- **Evidence** Replay `--previous-token` predicts optional page requests using the previous query in the same attention state and head. A rewind discards the prediction. On a 72-token native trace from the second tiny Qwen2 layer, one optional page plus one recent page predicted 91 of 112 optional requests (81.25%). With one 8 KiB slot, this covered 91 of 112 capacity misses. At 64 MiB all 80 KiB of referenced slots fit, leaving zero capacity misses. These counts describe the demand trace. SSD reads, shared-service contention with experts and latency at 32k still need qualification. [Causal replay](../../tools/context_select.py) · [Prediction and rewind tests](../../tests/test_context_select.py) [Storage service example](../../runtime/tech/ngram.c) · [Expert prefetch](inkling.md#ink-prefetch)
- **Implementation and next check** The preceding FFN can hint RAM reads using the last optional pages for the selected layer. A matched comparison requires nonzero native hint counters. The SSD variant depends on CTX-SPILL. Measure useful overlap and excess traffic at 32k. [Native page hints](../../runtime/tech/attention.c)

<a id="ctx-options"></a>

## CTX-OPTIONS · Gated context options

**Priority** P3 · **Models** long-context dense and MoE · **Area** gated KV policies · **Stage** experimental · **Tiny** paired quality gate rejects incomplete or inactive variants · **Real** pending · **Depends on** [CTX-SELECT](#ctx-select), [CTX-QUALIFY](#ctx-qualify)

- **EN** Evaluate warm int4, hierarchical summaries, old-page quantization, calibrated streaming heads, eviction and merging. Choose each retained-token budget from the long-context quality gate and report per-option gains.
- **IT** Valuta int4 nel tier caldo, riepiloghi gerarchici, quantizzazione delle pagine vecchie, head streaming calibrate, espulsione e fusione. Scegli la quota di token trattenuti dal gate lungo e riporta il guadagno per opzione.
- **ES-VE** Evalúa int4 en el nivel cálido, resúmenes jerárquicos, cuantización de páginas viejas, cabezas de streaming calibradas, descarte y fusión. Escoge cuántos tokens conservar según el gate de contexto largo y reporta lo ganado por cada opción.
- **Evidence** The proposed long-context gate compares paired target NLL (≤0.01 nat/token) and exact match (within one row) against the dense all-resident baseline on every panel and length. Require bit-identical output below the selection threshold and for changes to residency alone. [Long panel generator](../../tools/long_panels.py) · [Measured quality protocol](../en/measurements/protocol.md)
- **Implementation and next check** The paired gate groups native rows by task, panel and length, checks NLL and exact-match loss and requires the candidate to execute. A 512-token superpage contains 32 closed 16-token leaves. The hierarchy discards a node only if its bound cannot enter the flat top-K. On a synthetic query it avoided 128 of 202 leaf evaluations with identical output and deterministic ties. Optional summaries yield to the flat path under pressure. Warm int4, calibrated streaming heads and eviction or merging require long-context evidence. [Gate](../../tools/long_panels.py)

<a id="ctx-qualify"></a>

## CTX-QUALIFY · Long-context model qualification

**Priority** P3 · **Models** dense 0.5B/1.5B and Qwen3-30B-A3B · **Area** context verification · **Stage** deferred · **Tiny** dense baselines partial · **Real** 1.5B and 30B panels pending · **Depends on** [CTX-BASE](#ctx-base), [MODEL-QWEN3](#model-qwen3) for 30B

- **EN** Complete 1.5B and 30B long-panel baselines and YaRN needle tasks at 48k and 100k on 30B. Qualify its total-memory accounting and long-context SME with 8k, 32k and accumulated 128k sessions, stable swap and matching outputs.
- **IT** Completa le baseline lunghe di 1.5B e 30B e i test di recupero YaRN a 48k e 100k sul 30B. Qualifica memoria totale e SME sul contesto lungo con sessioni a 8k, 32k e 128k cumulati, swap stabile e output concordi.
- **ES-VE** Completa las referencias largas para 1.5B y 30B y las pruebas de recuperación con YaRN a 48k y 100k en el 30B. Valida la memoria total y SME en contexto largo con sesiones a 8k, 32k y 128k acumulados, swap estable y salidas iguales.
- **Evidence** The dense 0.5B evidence is in [CTX-BASE](#ctx-base). The panel generator exercises retrieval and task quality separately. [Long panels](../../tools/long_panels.py) · [Context harness](../../tools/context.c)

<a id="model-qwen3"></a>

## MODEL-QWEN3 · Qwen3-30B-A3B size, memory and quality

**Priority** P3 · **Models** Qwen3-30B-A3B · **Area** checkpoint and quality · **Stage** deferred · **Tiny** routed quantization and tuning verified · **Real** previous measurements retained, current executable and weights unavailable · **Depends on** [INK-GATE](inkling.md#ink-gate), [CTX-SELECT](#ctx-select) for selected-attention tests

- **EN** When this qualification resumes, restore the pinned 61 GB checkpoint after checking available disk space. Qualify a whole build of at most 10 GB on disk and 6 GB total process RAM under the agreed metric. Run all five panels and verify 30B expert precision tuning. Test per-expert widths and P0/T1 while protecting code quality.
- **IT** Quando riprenderà questa qualifica, verifica lo spazio libero e ripristina il checkpoint di circa 61 GB. Qualifica una build completa da massimo 10 GB su disco e 6 GB di RAM totale con la metrica concordata. Esegui i cinque pannelli e verifica il tuning di precisione degli esperti sul 30B. Prova bit per esperto e P0/T1 proteggendo il codice.
- **ES-VE** Cuando se retome esta validación, revisa el espacio disponible y recupera el checkpoint de unos 61 GB. Valida una compilación completa de hasta 10 GB en disco y 6 GB de RAM total con la métrica acordada. Corre los cinco paneles y verifica el ajuste de precisión de expertos en 30B. Prueba distintos bits por experto y P0/T1 cuidando la calidad del código.
- **Evidence** An earlier 12.6 GB build missed the code prefill gate (+5.23%). The pinned source contains 16 BF16 shards. The 23 files needed to load weights and tokenizer total 61,084,157,680 bytes. The disk target includes the executable and expert sidecar. The inference limit covers total process memory, so 6,000,000,000 bytes is `MODEL_MEMORY=5859375K`. A 6 GiB expert cache uses a different budget. [Pinned checkpoint](https://huggingface.co/Qwen/Qwen3-30B-A3B/tree/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39) [Measured MoE results](../measurements/evidence.md#routed-weights-and-trained-loops) · [Expert packing](../en/compiler/weights/experts.md) · [MoE native test](../../tests/test_moe_native.c)

**Disk forecast for the five-domain qualification.** Restoring the pinned checkpoint uses 61,084,157,680 bytes for the 16 weight shards and seven loader/tokenizer files. At 32 calibration rows of 512 tokens per domain, a streamed layer carries `5 × 32 × 512 × 2,048 × 4 = 671,088,640` bytes of FP32 activations. Keeping a restart record for all 48 layers adds 32,212,254,720 bytes per plan before the packed weights in those records. A strict restore can skip reading the activations while the files still occupy disk. [Calibration record writer and reader](../../src/quant/calibrate.c)

| Work on the same volume | Estimated free space before download, decimal GB |
|---|---:|
| Checkpoint and 15 GB host reserve | 76.08 |
| Checkpoint, reserve and one retained build without calibration segment files | 101.44 |
| Checkpoint, reserve and one retained build with calibration segment files | 143.75 |

The estimates allow for routed teacher targets, working activations, packed scratch and the retained lowering and executable. They assume one active build and a shared APFS clone for its expert sidecar. Unrelated outputs already on the volume reduce the free space. These figures describe disk preparation. Peak disk and total inference RAM on the proposed candidate still need measurement.

<a id="model-qwen4"></a>

## MODEL-QWEN4 · Generic Qwen4-35B-A3B composition

**Priority** P3 · **Models** Qwen4-35B-A3B · **Area** composition and model bring-up · **Stage** active · **Tiny** C and native compile search verified on mixed-bit fixtures, opt-in direct DeltaNet scan passed and default chunked prefill exceeded the fixture tolerance · **Real** tokenizer IDs and tensor descriptors verified against the pinned source, inference pending · **Depends on** verified fragment-backed lowering, native/reference agreement and disk availability for weights and build scratch

- **EN** After Inkling, finish the staged lowering checks and verify free space before qualifying the real Qwen4 checkpoint. Compose Gated DeltaNet, hyper-connections and the shared SSD n-gram service using generic technologies. Verify vendor tokenizer IDs and reference/native agreement. Keep context at 2,048 pending the indexer.
- **IT** Dopo Inkling, completa le verifiche del lowering per stadi e controlla lo spazio prima della qualifica sul checkpoint Qwen4 reale. Componi Gated DeltaNet, iperconnessioni e il servizio SSD per gli n-grammi usando tecnologie generiche. Verifica ID del tokenizer e accordo reference/nativo. Mantieni il limite di 2.048 posizioni fino all’indexer.
- **ES-VE** Después de Inkling, completa las pruebas de generación de pesos por etapas y verifica el espacio antes de evaluar el checkpoint real de Qwen4. Compón Gated DeltaNet, hiperconexiones y el servicio SSD de n-gramas con tecnologías genéricas. Verifica los ID del tokenizador y el acuerdo entre referencia y ejecución nativa. Mantén 2.048 posiciones hasta tener el indexador.
- **Evidence** Generic implementations and fixture tests cover all three operations. [Composable technologies](../../src/ir/composition.h) · [Runtime parity test](../../tests/test_tech.c) · [Checkpoint coverage](../en/support/matrix.md)

The pinned Qwen4-35B-A3B index and all 33 safetensors headers describe 1,466 tensors. The 198,656 header bytes establish their names, shapes, extents and file sizes. The BF16 n-gram table alone has 160,003,584 rows of 128 values, split into 128 tensors across 11 files (40,960,917,504 bytes). The runtime row reader can bind each range at its original offset, share a descriptor for all ranges in a file and read just the blocks that contain the requested rows. Its arm64 fixture covers unaligned ranges, repeated requests, file truncation and cleanup. The planned download, including tokenizer files, totals 113,675,667,985 bytes. The C tokenizer reproduced nine raw cases and all 36 IDs in the official preformatted chat example. The comparison covered all 248,044 ordinary byte-to-ID ranks. The source tokenizer declares 276 control IDs and the compatibility export declares 33. The C attention fixture reproduced gated grouped-query attention with partial rotary embeddings to a relative error of 2.43 × 10⁻⁷. [Pinned checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/e45bb9529f2e6c3f4c2c91984926a3e1619f296d) · [Row reader](../../runtime/tech/ngram.c) · [Fixture](../../tests/test_tech.c)

The shard extractor uses the checkpoint index to find the owner of each requested tensor and verifies the entire source shard against its expected SHA-256. A two-shard fixture extracted tensors from one file while the other was absent. On the vendor tiny checkpoint, the 24 selected tensors of the first layer preserved all 507,216 data bytes. The reference can also execute a single bound-text layer using the incoming FP32 residual state and authenticated fragments. An eight-token test of a PLE layer spanning two source shards produced the same 16,384 output bytes as the complete checkpoint. Its fragments supplied 678,224 bytes of layer weights, 88 bytes of PLE hash parameters and 17,408 bytes of embedding tables. The embedding stage also runs from a verified fragment. In teacher scoring, eight ordered IDs yield seven forwarded positions. The final ID is the last prediction target. Changing only that target changed the row digest while preserving the embedding output. The embedding and first decoder layer reproduced the full-checkpoint reference for the same prefix, with identical 14,336-byte FP32 states after layer zero. A scoring batch carries these same ordered IDs through the remaining layers and the readout. [Single-layer reference comparison](../../tests/check_layer_source.py) [CLI](../spec.md) · [Extent and digest checks](../../tests/check_checkpoint_metadata.py)

The BF16 reference can read PLE rows from the published table using its authenticated block index. In the 37-token vendor tiny test, three groups requested a total of 52,224 bytes from a 17,408-byte table. Repeated reads count each time. A two-layer fixture exercised different table contents with the original shards removed. Each layer read 98,304 of its 148,480 table bytes in six block reads, using a 640-byte index shared by the two tables. Each 75,776-byte residual state matched the corresponding full-checkpoint state byte for byte. Source-manifest substitutions, changed index bytes and blocks moved between layers were rejected. The progressive exporter accepts one verified source shard at a time, in arbitrary order, and writes its tensor ranges directly into the final layout. It checks each range against the source bytes during the final sequential pass. The vendor tiny and two-layer bundles matched the classic export byte for byte, including padding and the appended index. The test rejected a change to the staging file after the last source shard was released. The explicit `--resume` path used the last controller-pinned acknowledgement after an interruption. On the interlaced two-table fixture it emitted the same 328,320 bytes and index as the classic exporter with the first source absent from the input directory. The test rejected altered acknowledged extents, a substituted staging file and a concurrent writer. Recovering a published bundle reverified its index without writing to it. The 35B export and full teacher still need qualification. [Block verification and exact output comparisons](../../tests/check_layer_ple.py)

The same reference stage accepts a batch of equal-length scoring rows. On vendor tiny, three eight-ID rows in A/B/A order opened the first layer once and verified its 510,472-byte fragment once. All 43,008 output bytes matched three independent evaluations. A PLE layer reused its verified block index across rows while reproducing each separate output. The batch writes an output file only after checking the whole incoming carry against its digest. [Batched replay](../../tests/check_layer_source.py) · [PLE batch](../../tests/check_layer_ple.py)

The reference can also link each scoring layer to its predecessor using the digest of the receipt emitted by that stage. On the four-layer tiny fixture, the embedding and all four layers ran in order. Each layer produced the exact 14,336-byte state found at the corresponding position in the full-checkpoint trace. Changing only the final target left the input carry unchanged and caused the receipt check to reject the mismatched row. The vocabulary readout consumes the final carry, combines the residual streams and scores the targets. On three rows with 21 total predictions, the staged run reproduced the row losses, hit counts and aggregate score of the full checkpoint. The two paths also agreed exactly on the top token IDs and their log probabilities. A second check compared masked losses and hit counts. Qualifying the full held-out cohort requires exporting and consuming the teacher with the original codec and source identities. [Stage identity and state comparison](../../tests/check_layer_source.py) · [Readout parity](../../tests/test_bound_carry.c)

Under `apply-layer --memory`, the reference releases the pages of a verified BF16 expert or output-head tile after widening it. The tiny replay produced the same residual states and scores at a 0.5 GiB budget as with its default settings. For the production Qwen4 source, the head has 248,320 rows of width 2,048. Its 1,017,118,720 BF16 bytes become 2,034,237,440 FP32 bytes in the file-backed readout. Account for that temporary file during the readout phase when checking disk space, together with the live fragments and carries. Production RSS, file allocation and timings remain unmeasured. [Reference readout](../../src/reference/reference.c) · [Storage forecast](../measurements/qwen4-storage-plan.json)

The detached gate was also run end to end on a four-layer vendor fixture. Code, math and reasoning each contributed 64 fixed rows of 512 IDs. The first 16 rows per domain were replayed in decode. The ordinary reference and the reference reconstructed from the embedding, four layer outputs and final readout emitted the same teacher bytes. Both native gates then returned the same metrics for 98,112 prefill predictions and 24,528 decode predictions. The fixture has 257 logical readout rows and 320 vocabulary IDs, including an excluded target beyond the packed final tile. Its scores establish equivalence of the two evaluation paths on this synthetic vocabulary. [Byte identities, row counts, peak memory and disk](../measurements/qwen4-tiny-detached-gate.json) · [Gate consumer](../../src/eval/eval.c) · [Fragment scoring regression](../../tests/check_layer_source.py)

A reproducible four-layer checkpoint uses the provider’s implementation with random weights, split embedding tables, three recurrent layers and one attention layer. The same eight input IDs exercise all four layers and include the end-of-sequence token. The C reference agreed with PyTorch to within 2.24 × 10⁻⁸ on intermediate states and 1.04 × 10⁻⁷ on prefill logits. Recomputing each prefix in C agreed with PyTorch’s incremental decode to within 1.79 × 10⁻⁷. The native executable built from this fixture used 1,118,768 bytes of core weights, 262,144 bytes of routed experts and a 32,832-byte PLE table. Its top token matched the packed C reference at 8/8 positions and the BF16 provider reference at 6/8. The 35B checkpoint still needs independent quality, RAM and throughput measurements. [Native results](../measurements/qwen4-tiny-native.json) [Checkpoint generator](../../tools/make_tiny_qwen4.py) · [Reference comparison](../../tests/check_bound_text_reference.py)

A 512-position version of the same synthetic checkpoint covered the normal compile search. C and native evaluated 90 rows and 45,990 next-token predictions across five domains. The maximum difference between native and C with the same packed operands was 0.000007 nat/token. Default chunked prefill differed from tokenwise scoring by up to 1.79 × 10⁻⁵ nat/token on the short rows and 2.95 × 10⁻⁶ at 512 positions, both above the 2 × 10⁻⁶ fixture tolerance. With `MODEL_DELTANET_DIRECT_TOKENS=512` on the same executable and payload, both score streams matched tokenwise scoring byte for byte. The independent gate remains pending on production weights. [Compile receipt](../measurements/qwen4-tiny-compile.json) · [Per-domain scores](../measurements/evidence.md#synthetic-qwen4-compile-at-512-positions)

The native checker records both prefill verdicts in `result.json` before testing either. Its output directory also retains the executable, sidecars and both request files. To replay a retained trial that supports the DeltaNet threshold, run these commands against that directory. The checker uses one thread, NEON prefill and FP16 KV for all three scoring modes. [Native checker](../../tests/check_qwen4_native.py)

```sh
trial=/path/to/retained-trial
limit=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["deltanet_scans"]["direct"]["threshold_tokens"])' "$trial/result.json")
run_score() {
    env -i PATH="$PATH" VECLIB_MAXIMUM_THREADS=1 MODEL_THREADS=1 MODEL_PREFILL=neon \
        MODEL_DECODE=cpu MODEL_SME_DECODE=0 MODEL_KV=0 MODEL_DRAFT=0 MODEL_SKIP=0 \
        MODEL_GENERATED_Q4=0 MODEL_LOCK=0 MODEL_MEMORY=128M "$@" "$trial/bin" score
}
for ids in "$trial/ids" "$trial/score-boundary.ids"; do
    run_score < "$ids"
    run_score MODEL_SCORE_STEP=1 < "$ids"
    run_score MODEL_DELTANET_DIRECT_TOKENS="$limit" < "$ids"
done
```

On arm64, the recurrent kernel kept relative output error below 6.8 × 10⁻⁷ in its chunked fixture. The residual-stream fixture projected the final row to the same logits byte for byte whether it read the whole batch or only that row. Both tests exercise individual parts of the native decoder. [DeltaNet](../../tests/test_deltanet_native.c) · [Residual streams](../../tests/test_hyper_native.c)

<a id="model-options"></a>

## MODEL-OPTIONS · Optional MoE and Qwen4 runtime features

**Priority** P3 · **Models** Qwen4 and applicable MoE · **Area** runtime and quality · **Stage** conditional · **Tiny** some inputs available · **Real** qualification pending · **Depends on** [MODEL-QWEN4](#model-qwen4), [INK-MTP](inkling.md#ink-mtp), [CTX-SELECT](#ctx-select)

- **EN** Qualify the Qwen4 indexer, applicable vendor draft heads, opt-in low-weight miss skipping, and shared NVFP4 kernels independently. Reuse shared technologies and report speed and KL per option before changing defaults.
- **IT** Qualifica separatamente indexer Qwen4, draft head disponibili, skip opzionale dei miss a peso basso e kernel NVFP4 condivisi. Riusa le tecnologie comuni e riporta velocità e KL per opzione prima di cambiare i default.
- **ES-VE** Valida por separado el indexador Qwen4, los cabezales de propuestas disponibles, el descarte opcional de fallos con peso bajo y los kernels NVFP4 compartidos. Reutiliza tecnologías comunes y registra velocidad y KL por opción antes de cambiar los valores por defecto.
- **Evidence** Each option has its own quality and speed qualification. Inkling DSpark and next-layer prefetch have their own records. [Existing route and skip logic](../../runtime/tech/moe.c) · [DSpark validation](inkling.md#ink-mtp) · [Expert prefetch](inkling.md#ink-prefetch)
- **Implementation and next check** The low-weight skip study streams one full vocabulary row from each distribution, checks all 257 positions and rejects missing probability mass. The timing report records skipped experts and labels teacher-forced records that lack a logit checksum. The tool’s expert-only allowance is separate from the total runtime cap. The vendor indexer, applicable draft heads and shared NVFP4 option require the corresponding composition, weights and separate quality and speed evidence under §11 P3. [MoE comparison](../../tools/moe_matrix.py)

<a id="model-loop-adapter"></a>

## MODEL-LOOP-ADAPTER · Compile a trained recurrent-depth adapter on a qualified base checkpoint

**Priority** P3 · **Models** Qwen4 first, compatible compositions thereafter · **Area** composition and quality · **Stage** deferred · **Tiny** pending · **Real** external research only · **Depends on** [MODEL-QWEN4](#model-qwen4)

- **EN** After qualifying the base, study an explicit adapter input. Bind its declared block, pass count and bridge tensors to shared weight extents and give each visit the state prescribed by the adapter. Require one-pass parity with the base and multi-pass parity with the adapter’s own reference. Compare correctness, wall time and energy per completed answer under the same decoding settings and memory budget.
- **IT** Dopo la qualifica del modello base, studia un ingresso esplicito per l’adattatore. Associa il blocco da ripetere, il numero di visite e i tensori di collegamento ai pesi condivisi. Ogni visita deve ricevere lo stato previsto dall’adattatore. Verifica la parità con il modello base a un passaggio e con il riferimento dell’adattatore a più passaggi. Confronta risposte corrette, tempo ed energia per risposta completata a parità di decodifica e memoria.
- **ES-VE** Una vez validado el modelo base, estudia una entrada explícita para el adaptador. Asocia el bloque que se repite, la cantidad de pasadas y los tensores de enlace con los pesos compartidos. Cada visita debe recibir el estado que especifica el adaptador. Comprueba la paridad con el modelo base en una pasada y con la referencia del adaptador en varias. Compara los aciertos, el tiempo y la energía por respuesta completa con la misma configuración de generación y memoria.
- **Evidence** The published Qwen4 adapter adds trained tensors to a specific base. Its current v2.2 evaluation compares 40, 56 and 72 layer visits. A separate H100 evaluation of a released adapter observed 368 correct answers out of 475 in both arms and 2.06 times the elapsed time at three passes. Record the adapter revision, base digest, workload and output budget for each comparison. [Original article](https://pasqualepillitteri.it/en/news/39787/looped-qwen4-35b-a3b-recurrent-depth-adapter) · [Adapter and author’s controlled comparison](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) · [Independent paired evaluation](https://huggingface.co/datasets/akhilaaa3/qwen4-35b-looped-vs-stock-eval)

<a id="model-compare"></a>

## MODEL-COMPARE · Idle-machine energy and quality comparison

**Priority** P0 · **Models** qualified dense and MoE models · **Area** benchmark · **Stage** validation · **Tiny** matched output and request energy receipts tested · **Real** Ollama HTTP startup measured on Inkling, throughput and matched quality pending · **Depends on** available compatible checkpoint and backend for the baseline, independent gate for the final comparison

- **EN** Record the available baseline early with MLX, llama.cpp or Ollama where the architecture is supported. After qualification, repeat it, measure NEON and GPU decode energy and compare the qualified models with Ollama/llama.cpp using the matched Q4_K_M baseline. Match prompts, context, memory, output and quality. Report prefill, decode, RAM, CPU/GPU, system energy and model files separately.
- **IT** Raccogli subito la baseline disponibile con MLX, llama.cpp o Ollama dove è supportata l’architettura. Dopo la qualifica ripetila, misura l’energia di decode NEON e GPU e confronta i modelli qualificati con Ollama/llama.cpp usando una baseline Q4_K_M comparabile. Allinea prompt, contesto, memoria, output e qualità. Riporta separatamente prefill, decode, RAM, CPU/GPU, energia di sistema e file.
- **ES-VE** Toma una referencia inicial con MLX, llama.cpp u Ollama donde se admita la arquitectura. Tras la validación repítela, mide la energía de decode en NEON y GPU y compara los modelos validados con Ollama/llama.cpp usando una referencia Q4_K_M comparable. Iguala prompt, contexto, memoria, salida y calidad. Reporta por separado prefill, decode, RAM, CPU/GPU, energía total y archivos.
- **Evidence** The comparison harness records work counts, optional model digests and raw counters, and excludes incomplete or mismatched rounds. Its native-only ablation uses teacher-forced continuation. In the Inkling CPU pilot, C2Si and llama.cpp with the Omko IQ2_XXS GGUF accepted identical Wiki input IDs and each completed one 64-to-32 greedy request. The outputs diverged. The second llama.cpp load crossed 8 GiB of process-tree RSS, ending the run without a complete ABBA block. Process rusage energy and system GPU energy were sampled. PMGR CPU, ANE and DRAM did not advance. [Inkling pilot](../measurements/evidence.md#inkling-external-memory-stop) · [Prior dense comparison](../en/measurements/results.md#comparison-with-ollama-on-qwen25-05b) · [Protocol tests](../../tests/test_bench_compare.py) · [Energy instrument](../../tools/energy.c)
- **Ollama HTTP** The installed server registered the pinned IQ2_XXS GGUF. The default CPU loader triggered host pressure during weight repacking. With repacking disabled, context creation failed on Metal. Explicit CPU-only loading reached the early RSS stop on a separate attempt. The three attempts returned zero generated tokens. The admitted C2Si-only measurements remain a separate reference. [Measurements and limits](../measurements/inkling-ollama-comparison.json)
- **Implementation and next check** The harness can require identical generated output and attach system energy per request. A baseline engine still needs an equivalent checkpoint and tokenizer. Match quality, prompt, context, continuation and load before comparing energy and throughput. [External comparison](../../tools/bench_compare.py)

<a id="model-ablation"></a>

## MODEL-ABLATION · Attribute gains with matched, paired runs

**Priority** P0 · **Models** supported models · **Area** measurement · **Stage** validation · **Tiny** direct/interpreted block equality and cap pairing tested · **Real** real fixed-payload runtime and second-lowering matrices qualified · **Depends on** [INK-BUILD](inkling.md#ink-build)

- **EN** Capture an initial baseline and repeat after qualification. Isolate specialization, kernels, fusions, scheduling, expert residency and tuning at fixed payload. For quantization hold the checkpoint, byte budget, calibration and evaluation inputs fixed. Report paired samples and output parity.
- **IT** Raccogli una baseline iniziale e ripetila dopo la qualifica. Isola specializzazione, kernel, fusioni, scheduling, residenza e tuning con lo stesso payload. Per la quantizzazione fissa checkpoint, budget, calibrazione e input di valutazione. Pubblica campioni appaiati e parità.
- **ES-VE** Toma una referencia inicial y repítela tras la validación. Aísla especialización, kernels, fusiones, planificación, residencia y ajuste con los mismos pesos. Para cuantización fija checkpoint, presupuesto, calibración y entradas de evaluación. Reporta las muestras pareadas y la paridad.
- **Evidence** The generated Q4 kernel and controller scheduling were each isolated on the same real Inkling payload at 4 GiB. [Fixed-weight runtime comparison](../measurements/evidence.md#retained-inkling-runtime-comparisons) ABBA comparisons measure two native configurations. Isolating AOT codegen needs a comparable generic driver with identical arithmetic and kernels. External engine comparisons combine several factors. [Benchmark tooling](../../tools/bench_compare.py) · [External baseline](#model-compare)
- **Implementation and next check** Lower a general driver with `MODELC_BLOCK_PROGRAM=1 MODELC_MEMORY_PLAN=1` to combine both switches in one executable. `info` reports `block_program_available` and `workspace_plan_available`. Vary `MODEL_BLOCK_PROGRAM` at a fixed `MODEL_REUSE_WORKSPACE` to isolate direct calls versus interpretation. Vary `MODEL_REUSE_WORKSPACE` at a fixed `MODEL_BLOCK_PROGRAM` to isolate the row allocation strategy. Each paired run varies one switch and checks output parity at fixed weights, input IDs, runtime cap and other controls. `--candidate-memory` isolates the process memory cap. The plan comparison checks that independently quantized executables share a checkpoint, target, cohort and actual packed byte count. Each arm must agree with its C score and reproduce its own fixed-continuation checksums. Real quantization comparisons still need two qualifying payloads. [Paired harness](../../tools/bench_ablation.py)
- **Retained M4 result** Fixed and greedy trials compare the previous and relinked runtime. Isolated trials use one executable and change one setting. The retained headers cannot qualify a newly emitted block program, packed-width mask or new quantization plan. [Results](../measurements/inkling-runtime.md)
A runtime ablation can also compare two weight allocations when a recovered link lacks a full compile report. The campaign caller must authenticate the paired search and both independent quality gates. The benchmark checks the two executables, embedded weights and expert files against those identities and requires equal packed bytes. The runtime comparison records its own provenance. Ranking candidates on the Pareto frontier still requires complete compile reports. The Inkling scalar and Code timings depend on both quality outcomes. [Benchmark](../../tools/bench_ablation.py) · [Acceptance tests](../../tests/test_bench_ablation.py)

- **Held-out M4 pilot** Thirty of 32 cases qualified with one timed ABBA block each. The interpreted driver was unavailable in the retained schedule and the CPU fallback was unnecessary after the hybrid matched. The export records each intervention, payload, input, cap and output checksum. Equal-byte candidate plans still require independent qualification. [Held-out comparison protocol and results](../measurements/inkling-runtime.md#held-out-fixed-weight-runtime-qualification)
- **Fixed-weight second lowering** The second comparison held runtime, packed bytes and tuning fixed. Four blocks isolated dispatch and workspace inside the newly lowered binary, and two ABBA blocks compared the full packages. Prefill rose by 76.11 and 20.45 ms in the package comparison, while decode changed by +8.69 and −6.04 ms. The two retained binaries reproduced the archived rows and short checksum. The independent full gate remains attached to the original build. [M4 evidence](../measurements/evidence.md#second-lowering-from-the-inkling-calibration-cache)
