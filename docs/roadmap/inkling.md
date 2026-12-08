# Inkling 2 Mini

[Roadmap](README.md) · [Status](status.md)

<a id="ink-build"></a>

## INK-BUILD · Reproducible 4 GiB host build

**Priority** P0 · **Models** Inkling 2 Mini · **Area** compiler · **Stage** validation · **Tiny** verified · **Real** one same-weight relink in 13.83 s with 1,947 MiB peak group RSS · **Depends on** [CMP-MEMORY](compiler.md#cmp-memory)

- **EN** Finish the real build within 4 GiB and retain `schedule.h`, `forward.h`, core weights and expert weights. Relink a runtime-only change and compare native scores on the same weights. Record C search, native search and sampled gate coverage separately.
- **IT** Completa la build reale entro 4 GiB e conserva `schedule.h`, `forward.h`, pesi principali e pesi degli esperti. Ricollega una modifica al solo runtime e confronta gli score nativi sugli stessi pesi. Registra separatamente i pannelli C, quelli nativi e la copertura del gate a campione.
- **ES-VE** Termina la compilación real dentro de 4 GiB y guarda `schedule.h`, `forward.h`, los pesos principales y los de los expertos. Vuelve a enlazar un cambio que solo afecte al runtime y compara los puntajes nativos con los mismos pesos. Anota por separado la búsqueda C, la nativa y la cobertura del gate por muestreo.
- **Evidence** The final schedule and packed operands were relinked in 13.73 s, including 8.7 s at the linker. The new binary preserved the original core and expert hashes. [Fixed-weight runtime comparison](../measurements/evidence.md#retained-inkling-runtime-comparisons) Tiny relink took 5.3 s and reproduced eight score rows. The resumed real run reused both teacher baselines, sensitivity and all calibrated segments. Its local log (`data/builds/inkling-4g/resume-score/compile.log`) records all 90 C-candidate search rows, 31.91 s for lowering, 10.3 s for the first link and host tuning (9,289.6 s) and the final link (8.5 s). The final executable and expert sidecar occupy 10,907,837,344 bytes. Peak sampled group RSS was 3,901 MiB. The KV comparison completed in 1,886.1 s, including 695.83 s for two quality score calls over 32,760 next-token positions. The [emitted expert formats](../measurements/evidence.md#expert-widths-in-the-linked-inkling-build) give the actual P0/T1/2/3/4-bit allocation before final tuning. [Run measurements](../measurements/evidence.md#compilation-with-constrained-memory) · [Retained artifacts and relink](../en/compiler/pipeline.md) · [Link regression](../../tests/link.sh)
- **Implementation and next check** The retained runtime can link directly from the authenticated lowered headers and weight blobs. The recovery link needs the original M4 CPU target to reproduce the linker inputs. Use `c2si link SCHEDULE WEIGHTS OUT --target m4` and record the input digests before each relink. A new quantization plan or emitted schedule needs its own lowering. A fresh end-to-end cold run at the same cap is still required to establish repeatability. [Runtime and payload](../measurements/inkling-runtime.md)
- **Retained M4 result** The new executable is 955,950,496 bytes. The original build and the new runtime share the packed operands. The relink checks cover fixed checksums and greedy output. The original executable passed its independent gate. [Runtime comparison](../measurements/inkling-runtime.md) · [Original executable's gate](#ink-gate)

<a id="ink-gate"></a>

## INK-GATE · Five-panel native gate and code quality

**Priority** P0 · **Models** Inkling 2 Mini · **Area** quality · **Stage** complete · **Tiny** verified · **Real** both modes passed on the original retained 10.91 GB executable · **Depends on** [INK-BUILD](#ink-build)

- **EN** Run the full native prefill and decode gate for EN, IT, code, math and reasoning on the selected binary, and retain the JSON verdict. If code exceeds the configured threshold, compare extra code calibration, widths for code-heavy experts and a larger weight budget at otherwise fixed settings.
- **IT** Esegui il gate nativo completo in prefill e decode per EN, IT, codice, matematica e ragionamento sul binario scelto e conserva il verdetto JSON. Se il codice supera la soglia configurata, confronta più righe di calibrazione, bit aggiuntivi per gli esperti usati dal codice e un budget pesi maggiore a parità delle altre impostazioni.
- **ES-VE** Corre el gate nativo completo de prefill y decode para EN, IT, código, matemáticas y razonamiento sobre el binario seleccionado y guarda el resultado JSON. Si el código supera el umbral, compara más calibración, más bits para los expertos usados por código y un presupuesto mayor para los pesos con las demás condiciones fijas.
- **Evidence** Tiny passed all five panels. The original retained executable passed all ten held-out domain and mode checks at the +5% point-estimate threshold. It scored 320 prefill rows and 80 stepwise decode rows, the first 16 prefill rows in each domain. Code was +4.285% in prefill and +4.600% in decode, with one-sided 95% upper bounds of +5.043% and +6.978%. Peak sampled group RSS was 7.14 GiB with the 8 GiB guard. [Held-out results](../measurements/evidence.md#full-held-out-inkling-gate) · [JSON verdict](../measurements/inkling-gate.json) · [Gate regression](../../tests/test_gate.c)
- **Scope** The separate search measured +5.531% code perplexity for the C candidate and +5.46% for the native executable. Their maximum NLL gap was 0.0016 nat/token. The held-out verdict applies to the fingerprinted baseline. Relink checks and alternative allocations have their own acceptance tests. [Search measurements](../measurements/evidence.md#compilation-with-constrained-memory) · [Relink comparisons](../measurements/inkling-runtime.md)

<a id="ink-refit"></a>

## INK-REFIT · Router refit experiment

**Priority** P1 · **Models** Inkling 2 Mini · **Area** quality · **Stage** experimental · **Tiny** router input replay reproduced every native assignment · **Real** pending · **Depends on** [INK-GATE](#ink-gate)

- **EN** Compare `MODELC_MOE_REFIT=1` with the checkpoint router using the same widths and all five panels. Keep the existing default until both native/C agreement and the native quality gate pass.
- **IT** Confronta `MODELC_MOE_REFIT=1` con il router del checkpoint a parità di larghezze sui cinque pannelli. Mantieni il default finché passano sia il confronto nativo/C sia il gate nativo.
- **ES-VE** Compara `MODELC_MOE_REFIT=1` con el router del checkpoint usando los mismos bits y los cinco paneles. Mantén el valor por defecto hasta que pasen tanto la comparación nativa/C como el gate nativo.
- **Evidence** Tiny round-trips the shared BF16 routers. The residual-plane native/C median was 0.003751 nat against a 0.002 limit. [Refit implementation](../../src/quant/calibrate.c) · [Native refit regression](../../tests/test_inkling_native.c)
- **Implementation and next check** The report fingerprints the calibration and gate cohorts and counts fitted routers. On tiny, all eight routers round-tripped through BF16. Matching the native inputs reproduced all 6,016 native choices. Independent forwards differed on 111 choices. The residual-plane median gap was 0.003751 nat against the 0.002 limit. The first divergence is the precision of the embedding lookup. Rounding the native embedding to FP16 matched all 24,064 C lookup values but worsened the median score gap to 0.006844 nat. The first Q projection on identical input matched a scalar reconstruction of the native residual planes on all 24,064 outputs. Retain the current arithmetic and compare identical widths on the five panels before promoting refit. [Native test](../../tests/test_inkling_native.c)

<a id="ink-decode"></a>

## INK-DECODE · Decode kernels and synchronization

**Priority** P0 · **Models** Inkling 2 Mini · **Area** runtime · **Stage** implemented · **Tiny** verified · **Real** greedy and teacher-forced A/B at 4/6/8 GiB · **Depends on** [INK-BUILD](#ink-build)

- **EN** Profile serial work, short-context attention, grouped small matrices, BF16, routing and worker tails. Compare 4 threads and all cores at fixed memory. Keep exact outputs and improvements that survive matched ABBA timings. Include the optional controller fusion and pool wait when measuring them.
- **IT** Profila il lavoro seriale, l’attenzione a contesto breve, le piccole matrici raggruppate, BF16, routing e attese dei worker. Confronta quattro thread e tutti i core a memoria fissa. Conserva gli output esatti e i guadagni confermati dalle sequenze ABBA, includendo fusione dei controller e attesa del pool se misurate.
- **ES-VE** Perfila el trabajo en serie, la atención con contexto corto, las matrices pequeñas agrupadas, BF16, el enrutamiento y la espera de los hilos. Compara cuatro hilos con todos los núcleos a memoria fija. Conserva la salida exacta y los avances confirmados por mediciones ABBA, incluyendo la fusión de controladores y la espera del pool si se prueban.
- **Evidence** Two ABBA blocks on the retained 4 GiB binary measured 5.18 to 5.19 tok/s for generated Q4 and 5.10 to 4.43 tok/s for chained controllers on 16 teacher-forced steps. Output checksums agreed. [Request and memory settings](../measurements/evidence.md#retained-inkling-runtime-comparisons) Earlier real reference 14.5 tok/s and 405 phases/token. Synthetic full-shape controller projections and blend went from 52.28 to 32.06 µs with identical outputs. Tiny forced hardware wait was slower and remains optional. Implemented optimizations include exact exponential, a larger phase profiler, shared BF16 projection reads and relative-bias tiles. [MoE decode measurement](../en/measurements/results.md#partial-moe-results) · [Controller](../../runtime/tech/loop.c) · [Attention/BF16 parity](../../tests/test_attention_bf16.c) · [Pool wait test](../../tests/test_pool_wait.c)
- **Implementation and next check** See the native counters for expert bytes and waits, and the difference between teacher-forced continuation and greedy generation. [M4 decode](../measurements/inkling-runtime.md)
- **Retained M4 result** The kept weights produced identical greedy continuations and teacher-forced logit checksums. The remaining quality gate uses independent text. [Per-cap results](../measurements/inkling-runtime.md)

<a id="ink-prefetch"></a>

## INK-PREFETCH · Expert prefetch, slots and pressure

**Priority** P0 · **Models** Inkling 2 Mini · **Area** runtime · **Stage** implemented · **Tiny** verified · **Real** fixed 4 GiB and greedy cap study at 4/6/8 GiB · **Depends on** [INK-DECODE](#ink-decode), [RUN-MEMORY](runtime.md#run-memory)

- **EN** Compare `MODEL_PREFETCH` and `MODEL_SLOTS` at 6 and 8 GiB using short alternating runs. Record cache hits, read submission and wait time, faults and page-ins by phase, then retain passing defaults.
- **IT** Confronta `MODEL_PREFETCH` e `MODEL_SLOTS` a 6 e 8 GiB con prove brevi alternate. Registra hit, invio e attesa delle letture, page fault e page-in per fase, poi conserva i default validati.
- **ES-VE** Compara `MODEL_PREFETCH` y `MODEL_SLOTS` a 6 y 8 GiB con pruebas cortas alternadas. Registra aciertos, envío y espera de lecturas, fallos de página y cargas desde disco por fase. Conserva los valores que pasen las pruebas.
- **Evidence** Next-application prefetch and phase-specific memory-pressure counters exist. Tiny forced streaming with expert budgets of one byte and 512 KiB matched resident scores. [Expert residency and reuse](../en/runtime/context-and-cache.md#reuse-and-expert-residency) · [Runtime counters](../../runtime/native.c) · [Native streaming test](../../tests/test_inkling_native.c)
- **Retained M4 result** The runtime falls back to a maximum of eight speculative experts outside the host tuner’s measured range. Cap-dependent selection now has its own record. [RUN-PREFETCH-BUDGET](runtime.md#run-prefetch-budget)

<a id="ink-mtp-data"></a>

## INK-MTP-DATA · Official DSpark weights

**Priority** P1 · **Models** Inkling 2 Mini · **Area** checkpoint data · **Stage** complete · **Tiny** synthetic fixture available · **Real** artifact verified · **Depends on** none

- **EN** Obtain the official `mtp.safetensors`, verify the publisher digest and check the BF16 schema.
- **IT** Recupera `mtp.safetensors` ufficiale, verifica il digest del produttore e controlla lo schema BF16.
- **ES-VE** Descarga el `mtp.safetensors` oficial, verifica el hash publicado y revisa el esquema BF16.
- **Evidence** The 635,801,416-byte `mtp.safetensors` passed the publisher SHA-256 and local schema validation via `test_inkling --dspark-checkpoint`. [Schema validation](../../src/frontend/dspark.c) · [Checkpoint inspection](../../tests/test_inkling.c#L313)

<a id="ink-mtp"></a>

## INK-MTP · DSpark native validation

**Priority** P1 · **Models** Inkling 2 Mini · **Area** decode · **Stage** validation · **Tiny** two-turn parity and timing counters verified · **Real** real BF16 depth-three sidecar matched greedy outputs at 6/8 GiB and was slower · **Depends on** [INK-BUILD](#ink-build), [INK-MTP-DATA](#ink-mtp-data)

- **EN** Compare official DSpark with `MODEL_DRAFT=0` on non-repeating text and multiple serve turns. Require greedy parity and record acceptance, context and verification cost, end-to-end decode and total memory at 6 and 8 GiB.
- **IT** Confronta DSpark ufficiale con `MODEL_DRAFT=0` su testo non ripetitivo e più turni di `serve`. Richiedi parità greedy e registra accettazione, costi di contesto e verifica, decode complessivo e memoria totale a 6 e 8 GiB.
- **ES-VE** Compara DSpark oficial con `MODEL_DRAFT=0` sobre texto no repetitivo y varios turnos de `serve`. Verifica que la salida greedy coincida y registra la aceptación, el costo de contexto y verificación, el tiempo total de decode y la memoria a 6 y 8 GiB.
- **Evidence** Tiny synthetic BF16 sidecar verified accepted and rejected proposals, rollback, two serve turns and fallback. Two independent serve prompts are replayed in ABBA order. Each request records committed output IDs, proposal counts, context time and target verification time. [Two-turn comparison](../../tools/qualify_draft.py) · [Runtime entry](../en/runtime/decode-and-prefill.md) · [Native sidecar fixture](../../tests/test_dspark_schema.py#L93) · [Proposal state](../../runtime/tech/mtp.c)
- **Held-out M4 pilot** Two Wiki/code turns per server matched every greedy output. At each cap 68 of 168 draft proposals were accepted across the four timed draft turns. Pooled decode fell from 9.40 to 0.92 tok/s at 6 GiB and from 14.21 to 1.03 at 8 GiB. The depth-three trial leaves longer requests and other draft policies open. [Matched DSpark measurements](../measurements/inkling-runtime.md#held-out-fixed-weight-runtime-qualification)


<a id="ink-loop"></a>

## INK-LOOP · Loop visits versus expert widths

**Priority** P1 · **Models** Inkling 2 Mini · **Area** compiler and quality · **Stage** complete · **Tiny** sweep recorded · **Real** three scalar depths and compact three passes measured, original scalar retained · **Depends on** [INK-GATE](#ink-gate)

- **EN** Cross 2, 3 and 4 loop passes with expert widths and record size, five-panel losses and decode. Use the best passing point measured on the real checkpoint.
- **IT** Incrocia 2, 3 e 4 passaggi del loop con i bit degli esperti e registra dimensione, scarti sui cinque pannelli e decode. Usa il punto migliore tra quelli che passano sul checkpoint reale.
- **ES-VE** Cruza 2, 3 y 4 pasadas del bucle con distintos anchos de expertos. Registra tamaño, pérdidas en los cinco paneles y decode. Escoge la mejor opción que pase con el checkpoint real.
- **Evidence** `--loop-passes` works and tiny two-pass tests exceeded the code threshold at both evaluated widths. The real checkpoint has 24 stored layers and applies 48 layers at its original three passes. [Composition validation](../../src/frontend/compose.c#L525) · [Teacher versus candidate setup](../../src/compile.c#L534)
- **Real comparison** The checkpoint repeats layers 6–17. Changing only the visit count preserves the 24 stored layers. The two-pass schedule removes 12 of the baseline’s 48 layer applications per token. The four-pass schedule adds 12. The second width plan lowers 650 experts in the repeated block from four to three bits, for a projected reduction of 649,625,600 packed bytes. The quality screen compares all five domains against the original three-pass teacher. Timing uses identical fresh prompts and target tokens under a fixed memory cap.
- **Three-pass control** All 90 score rows and 15 panel totals reproduced the archived native results. Across 45,990 predictions, perplexity was 2.65% above the original checkpoint overall and 5.59% above it on the code search panel. In the 4 GiB group-cap pilot, prefill/decode reached 18.28/4.47 tok/s at 64 fresh prompt tokens and 57.14/3.93 at 1,024. Each context has one timed request and a fixed 16-token continuation. [Native loop measurements](../measurements/inkling-loop.json)
- **Two-pass search** With identical packed weights, two passes raised perplexity 73.07% overall and 75.42% on code against the original teacher, versus 2.65% and 5.59% with three passes. All five domains deteriorated. On the paired 4 GiB run, median decode went from 4.55 to 6.06 tok/s at 64 fresh prompt tokens and from 3.92 to 5.64 at 1,024. Median prefill went from 18.90 to 25.69 and from 54.64 to 76.35 tok/s on those prompts. Each arm has two timed observations per context. The quality loss excludes the two-pass model from promotion.
- **Four-pass search and decode** Four visits to the recurrent block raised aggregate perplexity 44.07% and code perplexity 44.26% against the original teacher, on the same 45,990 predictions used for the other depths. In the 4 GiB paired run with 64 fresh prompt tokens, the median prefill rate went from 18.28 to 15.16 tok/s and decode from 4.52 to 3.31. At 1,024 tokens prefill went from 55.61 to 42.80 and decode from 3.93 to 3.19. Each context used one ABBA block and 16 identical supplied continuation tokens per timed request. At 1,024 tokens, four passes raised median logical expert reads from 671 to 824 MB per supplied decode token, and the median exposed expert wait from 201 to 246 ms per token. These are logical reads requested by the runtime. [Measurements by package, context and arm](../measurements/inkling-loop.json)

- **Compact width** The completed fit produced 947,775,744 bytes of core weights and a 9,302,278,144-byte expert sidecar. The sidecar shrank by 649,625,600 bytes (6.53%). A journal preserved completed groups following host swap and memory guard stops. It restored the unchanged prefix, recorded the repeated block and resumed subsequent layers from their exact calibration states. On the original 12,800 calibration tokens the 650 selected experts accounted for 2,310,509 of 4,915,200 routing assignments (47.0% overall, 62.7% inside the repeated block). Multiplying each unchanged route count by its proposed aligned extent reduces total referenced expert bytes by 12.55%. [Fit receipts and native depth results](../measurements/inkling-loop.json)
- **Three passes at both widths** The compact executable and required expert sidecar total 10,258,175,712 bytes versus 10,907,801,312 for scalar (649,625,600 bytes saved, 5.96%). On the identical 90 search rows (45,990 predictions) against the original teacher, perplexity rose 2.65% with scalar and 2.95% with compact overall, and 5.59% and 5.85% on Code. These search rows compare the plans. Promotion requires the independent five-domain prefill and stepwise decode gate. [Per-domain and per-panel measurements](../measurements/inkling-loop.json)
- **Three-pass ABBA** At 64 fresh prompt tokens, scalar to compact prefill went from 18.25 to 18.37 tok/s and decode from 4.55 to 4.61 tok/s (-1.33% paired decode time). Median logical expert reads per decode token went from 574 to 501 MB and exposed wait from 171 to 168 ms/token. At 1,024 fresh prompt tokens, scalar to compact prefill went from 54.93 to 52.43 tok/s and decode from 3.94 to 3.96 tok/s (-0.54% paired decode time). Median logical expert reads per decode token went from 671 to 588 MB and exposed wait from 201 to 199 ms/token. The 4 GiB group-cap run used one block per context, four timed requests in each block and the same 16 supplied continuation tokens per request. [Timing and runtime counters](../measurements/inkling-loop.json)
- **Independent Code prefill** Compact three-pass perplexity was +5.050% against the pinned teacher at a +5% limit (64 rows, 32,704 predictions). The Code result exceeds the point-estimate threshold and rules out promotion of this package under the stated gate. This probe covers one of ten domain and mode checks. The archived original executable scored +4.285% on the same independent Code prefill panel. [Independent probe receipt](../measurements/inkling-loop.json) · [Original gate](../measurements/inkling-gate.json)
- **Selection and scope** The TUI retains the original scalar three-pass package. The compact three-pass package failed the independent Code prefill check. The campaign stopped after that check, leaving the other nine compact gate checks and compact depths two and four unmeasured.

<a id="ink-vocab"></a>

## INK-VOCAB · Compact English/Italian readout

**Priority** P1 · **Models** Inkling 2 Mini · **Area** tokenizer and readout · **Stage** implemented · **Tiny** verified · **Real** tokenizer verified, model pending · **Depends on** [INK-GATE](#ink-gate)

- **EN** Lower with `--languages en,it`, check the original token IDs and chat specials, run the retained language and task panels, and measure packed head bytes and decode at fixed memory.
- **IT** Usa `--languages en,it`, controlla gli ID originali e i token speciali della chat, esegui i pannelli di lingua e compito conservati e misura dimensione dell’head e decode a parità di memoria.
- **ES-VE** Aplica `--languages en,it`, revisa los ID originales y los tokens especiales del chat, corre los paneles de idioma y tareas conservados y mide el tamaño del cabezal y el decode a igual memoria.
- **Evidence** The real tokenizer mask retains 122,224 of 200,058 active IDs and all 60 special IDs. [Vocabulary selection](../../src/frontend/corpus.c) · [Native feature regression](../../tests/features.sh) · [Mixed-precision weights](../en/compiler/weights/mixed-precision.md)

<a id="ink-prefill"></a>

## INK-PREFILL · Fresh prefill, prefix reuse and hybrid Metal

**Priority** P0 · **Models** Inkling 2 Mini · **Area** prefill · **Stage** implemented · **Tiny** verified for five partial offloads · **Real** matched 1,024-token CPU/Metal hybrid pilot at 8 GiB with parity and dispatch · **Depends on** [INK-BUILD](#ink-build), [RUN-METAL](runtime.md#run-metal), [RUN-RING](runtime.md#run-ring)

- **EN** Compare fresh 1,024-token CPU/SME and hybrid Metal prefill on the real model at matched memory and quality. Measure prefix reuse separately and account for transfers, synchronization and fallback. Qualify the full GPU driver before choosing automatic offload.
- **IT** Confronta sul modello reale il prefill a freddo di 1.024 token su CPU/SME e Metal ibrido, a memoria e qualità uguali. Misura il riuso del prefisso a parte e conteggia trasferimenti, sincronizzazione e fallback. Qualifica il driver GPU completo prima dell’uso automatico.
- **ES-VE** Compara en el modelo real el prefill en frío de 1.024 tokens en CPU/SME y Metal híbrido, a igual memoria y calidad. Mide aparte la reutilización del prefijo y cuenta transferencias, sincronización y fallback. Valida el driver completo para GPU antes de activarlo automáticamente.
- **Evidence** On the retained 4 GiB binary, 16 fresh prompt tokens with NEON took approximately 1.45 s at the median in the Q4 comparison. [Short prompt measurements](../measurements/evidence.md#retained-inkling-runtime-comparisons) Five offloads dispatched with matching tiny scores in KV 0/4/5. At 1,037 tokens the combined hybrid took 297.41 ms versus 70.45 ms on CPU, and GPU device time was 15.00 ms. Automatic Inkling prefill remains on CPU. [Hybrid measurements](../measurements/evidence.md#small-fixtures-and-targeted-comparisons) · [Hybrid dispatch and parity test](../../tests/check_hybrid.py)
- **Implementation and next check** The short CPU prompts identify exposure to expert I/O. Follow up with transfer counters, repeated blocks and a separate prefix-reuse comparison. [M4 prefill](../measurements/inkling-runtime.md)
- **Retained M4 result** The 128-token case separates fresh CPU prefill from the short continuations used for decode. [Per-request counters](../measurements/inkling-runtime-samples.json)
- **Held-out M4 pilot** CPU prefill with SME allowed reached 89.47 tok/s and the message-gate hybrid reached 77.63 on the same fresh Wiki prompt. The hybrid submitted 96 commands per timed request. The checksum matched. One ABBA block covers this pair. Qualification still needs transfer costs, prefix reuse and the full driver. [Matched long prefill](../measurements/inkling-runtime.md#held-out-fixed-weight-runtime-qualification)
