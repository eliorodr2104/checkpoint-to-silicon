# Runtime reliability and hardware follow-ups

[Roadmap](README.md) · [Status](status.md)

<a id="run-ring"></a>

## RUN-RING · Deterministic sliding-window SME attention

**Priority** P2 · **Models** sliding-window models · **Area** correctness · **Stage** implemented · **Tiny** verified · **Real** performance pending under [INK-PREFILL](inkling.md#ink-prefill) · **Depends on** none

- **EN** Keep ring tiles inside scratch bounds at the wrap and reproduce the same prefill scores on repeated runs. Compare real prefill speed separately.
- **IT** Mantieni i tile della ring entro lo scratch al riavvolgimento e riproduci gli stessi score di prefill. Misura a parte la velocità sul reale.
- **ES-VE** Mantén los bloques del anillo dentro de su memoria de trabajo cuando se reinicia y reproduce los mismos puntajes de prefill. Mide aparte la velocidad real.
- **Evidence** Sentinel/oracle validation covers 252–255 positions in a second block. Scores at 509–512 positions repeated 20 times at one and four requested threads. [Ring regression](../../tests/test_sme_ring.c) · [SME kernel](../../runtime/tech/sme_attention.c)

<a id="run-memory"></a>

## RUN-MEMORY · Total runtime memory and pressure

**Priority** P0 · **Models** dense, MoE, Inkling · **Area** memory · **Stage** implemented · **Tiny** verified · **Real** short fixed and greedy requests completed at 4/6/8 GiB · **Depends on** [INK-BUILD](inkling.md#ink-build)

- **EN** Include fixed state, core, KV, workspaces and experts in `MODEL_MEMORY`, and compare peak RSS with the budget plus 2%. Check page-ins, pressure handling and output stability in the real 6/8 GiB sessions.
- **IT** Includi stato fisso, pesi principali, KV, scratch ed esperti in `MODEL_MEMORY`. Confronta il picco RSS con il budget più il 2%. Verifica page-in, reazione alla pressione e stabilità dell’output nelle sessioni reali a 6 e 8 GiB.
- **ES-VE** Incluye estado fijo, pesos principales, KV, buffers y expertos en `MODEL_MEMORY`. Compara el pico de RSS con el presupuesto más 2%. Revisa las cargas de páginas, la respuesta a presión y la salida en las sesiones reales de 6 y 8 GiB.
- **Evidence** Dense and looped tiny passed at 64 MiB and MoE tiny at 96 MiB. An older real run under an expert/KV budget of 8 GiB reached 9.46 GB RSS. [Total memory accounting](../../runtime/native.c) · [Budget-and-score tests](../../tests/features.sh) · [Cache overview](../en/runtime/context-and-cache.md)
- **Implementation and next check** The retained binary completed matched short runs at three total memory limits. The number of bytes requested for expert reads and the main-thread wait changed sharply with the cap. [M4 comparison](../measurements/inkling-runtime.md)
- **Retained M4 result** The process tree was sampled throughout each paired comparison. Device-level PMGR status and the process energy receipt are recorded separately. [Per-request counters](../measurements/inkling-runtime-samples.json)

<a id="run-tests"></a>

## RUN-TESTS · Fixture failures and reference values

**Priority** P2 · **Models** supported text models · **Area** tests · **Stage** complete · **Tiny** verified · **Real** separate qualification · **Depends on** none

- **EN** Fail missing-checkpoint tests with the missing path by default, support explicit `MODELC_ALLOW_SKIP=1`, compile runtime sources without a checkpoint, and retain known score references for `make test` and the feature matrix.
- **IT** Fai fallire i test di default indicando il checkpoint mancante, prevedi `MODELC_ALLOW_SKIP=1` esplicito, controlla il runtime senza checkpoint e conserva i risultati di riferimento dei test.
- **ES-VE** Haz que las pruebas fallen por defecto indicando el checkpoint faltante, permite `MODELC_ALLOW_SKIP=1` de forma explícita, revisa el runtime sin checkpoint y conserva los puntajes de referencia.
- **Evidence** The fixture wrapper fails missing checkpoints by default. `make runtime-check` is independent of model weights. Tiny NLL reference values include 5.292025863 (dense), 12.222137504 (MoE), and 6.238963440 (Inkling). [Fixture wrapper](../../tests/with_model.py) · [Make targets](../../Makefile) · [Inkling reference check](../../tests/test_inkling.c)

<a id="run-log"></a>

## RUN-LOG · Quiet serve startup

**Priority** P2 · **Models** looped models · **Area** diagnostics · **Stage** complete · **Tiny** verified · **Real** covered by the same message path · **Depends on** none

- **EN** Keep standard serve quiet and emit one prompt-reuse notice per process only with `MODEL_VERBOSE`.
- **IT** Mantieni `serve` silenzioso di default ed emetti una sola riga sul riuso del prefisso per processo con `MODEL_VERBOSE`.
- **ES-VE** Mantén `serve` silencioso por defecto y muestra un solo aviso de reutilización del prefijo por proceso con `MODEL_VERBOSE`.
- **Evidence** The feature script exercises quiet mode and counts the single verbose prompt-reuse notice. [Feature tests](../../tests/features.sh)

<a id="run-tools"></a>

## RUN-TOOLS · Clear Inkling behavior in tooling

**Priority** P2 · **Models** Inkling 2 Mini · **Area** CLI and tools · **Stage** implemented · **Tiny** padded and unpadded vocabulary checks passed · **Real** retained binary and checkpoint metadata agree · **Depends on** none

- **EN** Check `check_*.py`, `bench_compare.py` and `replay.py` with Inkling. Each relevant path must support its configuration or exit with a clear reason. Cover nested vocabulary, context and stop IDs.
- **IT** Verifica `check_*.py`, `bench_compare.py` e `replay.py` con Inkling. Ogni percorso deve gestirne la configurazione o spiegare chiaramente il rifiuto. Includi vocabolario, contesto e stop ID annidati.
- **ES-VE** Revisa `check_*.py`, `bench_compare.py` y `replay.py` con Inkling. Cada ruta pertinente debe aceptar su configuración o explicar claramente por qué se detiene. Incluye vocabulario, contexto e ID de parada anidados.
- **Evidence** Chat and the frontend read stop IDs in generation, top-level and nested config order. The client can read a missing context limit from the binary. When the allowance expires during reasoning, the client reports the stop cause and keeps incomplete turns out of history. Six CLI fixtures cover stdout, stderr, metadata and subsequent turns. [Regression](../../tests/test_chat_run.py) [Chat entry point](../../frontend/chat/run.py) · [Checkpoint helper](../../tools/model_spec.py) · [Interfaces](../en/interfaces/cli-and-chat.md)
- **Implementation and next check** Metadata validation uses the unpadded readout. The retained binary and checkpoint agree on 200,058 valid IDs and a 32,768-token context. The checkpoint specifies stop ID 200006. Unsupported reference tools route looped models to the appropriate checker. [Checkpoint metadata](../../tools/model_spec.py) · [Chat regression](../../tests/test_chat_run.py)

<a id="run-metal"></a>

## RUN-METAL · Offline builds past MTLCompilerService XPC 141

**Priority** P1 · **Models** dense and hybrid Inkling · **Area** Metal pipeline creation · **Stage** complete · **Tiny** M4 verified · **Real** targeted timings tracked under [INK-PREFILL](inkling.md#ink-prefill) · **Depends on** none

- **EN** Ship working offline AIR/native pipelines on M4 when online pipeline creation fails. Exercise dense GPU/split and all supported Inkling hybrid operations, recording fallback.
- **IT** Usa pipeline AIR/native offline su M4 quando fallisce la compilazione online. Prova GPU/split dense e le operazioni ibride Inkling supportate, registrando il fallback.
- **ES-VE** Usa pipelines AIR/nativos sin conexión en M4 cuando falle la creación en línea. Prueba GPU/split en el modelo denso y las operaciones híbridas soportadas en Inkling, incluyendo el fallback.
- **Evidence** `MODELC_METAL_ARCH=applegpu_g16g` passed dense GPU/split on tiny Qwen2 and five tiny Inkling partial offloads on M4 after online `MTLCompilerService` pipeline creation returned XPC 141. [Archive creation](../../runtime/metal_archive.sh) · [Pipeline loader](../../runtime/metal_pipeline.h) · [Metal parity test](../../tests/test_metal_ops.m)

<a id="run-sme"></a>

## RUN-SME · SME operand precision and long-context attention

**Priority** P2 · **Models** dense and MoE · **Area** SME · **Stage** experimental · **Tiny** synthetic SME2 outlier, accumulation, scheduling and mixed-width expert checks · **Real** same-weight 128-token prefill, 3,597 capped batches per candidate request · **Depends on** [CMP-TUNE](compiler.md#cmp-tune), [CTX-BASE](models.md#ctx-base)

- **EN** Gate token-dependent int16 on all panels. Compare the remaining KIVI/SMOPA and FP32 FMOPA cases with the current long-context path. Keep exact-output tests for SME worker shares and work moved from the main thread to the pool.
- **IT** Valida la scelta dell’int16 per token su tutti i pannelli. Confronta i casi ancora aperti per KIVI/SMOPA e FMOPA FP32 con il percorso per il contesto lungo. Mantieni i test di output esatto per la distribuzione ai worker SME e il lavoro spostato dal thread principale al pool.
- **ES-VE** Valida la selección de int16 por token en todos los paneles. Compara los casos pendientes de KIVI/SMOPA y FMOPA en FP32 con la ruta actual de contexto largo. Conserva las pruebas de salida exacta para el reparto entre hilos SME y el trabajo que pasó del hilo principal al pool.
- **Evidence** With `MODEL_SME_OUTLIERS=1`, eligible int8 down projections promote a 32-token tile to int16 when its rotated peak exceeds eight times its RMS in a quantization span. On a synthetic 67-token affine Q4 projection, the selected tiles matched the existing narrow or wide kernels bit for bit and reduced error by more than fivefold on the constructed outlier. The real cost of scanning and rerunning short tile groups, and the five-domain quality effect, remain open. The int16 operand limit now checks that the integer dot fits in int32. Four of 256 tested spans needed one fewer level. [Outlier regression](../../tests/test_sme_outliers.c) · [Accumulator regression](../../tests/test_sme_ring.c) SMOPA int8 scores cover decode with int8 keys and some prefill paths from 8,192 positions. Expert int16 tuning has a tiny result in [CMP-TUNE](compiler.md#cmp-tune). The NEON verification epilogue remains a separate low-gain candidate. [SME attention implementation](../../runtime/tech/sme_attention.c) · [Execution units](../en/hardware/execution-units.md)
- **Implementation and next check** Measure separately the precision choice, activation and synchronization work. The opt-in softcapped epilogue computes the activation in SME worker tiles and avoids writing the full up intermediate. Two operand widths and partial 33/67-token tiles agreed bit for bit with the scalar oracle on M4. The comparison harness requires a positive count of executed capped batches. End-to-end tests still require a matching model, five panels and a workload which executes the SME path. [SME fixtures](../../tests/test_sme_outliers.c)
- **Retained M4 result** The worker epilogue and the original path shared the native checksum. Their median prefill rates were 35.37 and 35.49 tok/s respectively in one ABBA block. The independent panel requirements for approximate operand selection remain open. [Measurements](../measurements/inkling-runtime.md)

<a id="run-gpu-kernels"></a>

## RUN-GPU-KERNELS · Metal epilogue, tiles and attention

**Priority** P2 · **Models** Inkling and shared Metal paths · **Area** Metal · **Stage** experimental · **Tiny** paired Metal expert tile and FP32 oracle tested on M4 · **Real** pending · **Depends on** [INK-PREFILL](inkling.md#ink-prefill)

- **EN** When a qualifying GPU driver is available, compare the fused SiLU·up/int8 epilogue, tile shapes and simdgroup attention against the same CPU and GPU baselines. Require parity and report total wall time including transfers.
- **IT** Quando è disponibile un driver GPU qualificato, confronta l’epilogo fuso SiLU·up/int8, le forme dei tile e l’attenzione simdgroup con le stesse baseline CPU e GPU. Richiedi parità e riporta il tempo totale inclusi i trasferimenti.
- **ES-VE** Cuando haya un driver GPU validado, compara el epílogo fusionado SiLU·up/int8, las formas de los bloques y la atención simdgroup con las mismas referencias CPU y GPU. Exige paridad y registra el tiempo total, incluyendo transferencias.
- **Evidence** The 1,037-token hybrid tiny test took 297.41 ms end to end for 15.00 ms of GPU work. Its matched CPU result was 70.45 ms. [Timing scope](inkling.md#ink-prefill) · [Hybrid test](../../tests/check_hybrid.py) · [Prefill kernels](../../runtime/prefill.metal)
- **Implementation and next check** A two-token Metal tile reuses decoded expert weights before moving to the next row. On M4 the scalar and paired tiles agreed at 2, 3 and 4 bits. Fused epilogue and simdgroup attention are separate candidates gated by an end-to-end hybrid profile. [Metal parity tests](../../tests/test_metal_ops.m)

<a id="run-format"></a>

## RUN-FORMAT · LUTI4-ready weights and ANE feasibility

**Priority** P3 · **Models** dense, then qualifying MoE · **Area** format and accelerator · **Stage** conditional · **Tiny** existing affine limitation measured · **Real** pending · **Depends on** [RUN-SME](#run-sme)

- **EN** Qualify the lookup-table weight format and panel cache needed by LUTI4 inside SMOPA. Compare packed size, quality and steady-state speed. Evaluate ANE feasibility after the new format is qualified.
- **IT** Qualifica il formato pesi a tabella e la cache dei pannelli richiesti da LUTI4 dentro SMOPA. Confronta dimensione, qualità e velocità a regime. Valuta la fattibilità su ANE dopo la qualifica del formato.
- **ES-VE** Valida el formato de pesos con tabla y la caché de paneles que necesita LUTI4 dentro de SMOPA. Compara tamaño, calidad y velocidad sostenida. Evalúa la viabilidad en ANE después de validar el formato.
- **Evidence** Current affine groups need their own scale and offset, which a LUTI4 table lookup alone cannot reproduce. The existing table and affine paths have separate regression coverage. [Packed format definitions](../../src/quant/quant.h) · [Native table test](../../tests/test_table_native.c) · [Execution units](../en/hardware/execution-units.md)

<a id="run-expert-locality"></a>

## RUN-EXPERT-LOCALITY · Predict expert prefetch from routing transitions

**Priority** P1 · **Models** routed and looped MoE · **Area** expert residency · **Stage** validation · **Tiny** streaming, mixed hidden widths and pressure tested · **Real** paired routing-history and slot tests at 6/8 GiB on held-out input · **Depends on** [INK-PREFETCH](inkling.md#ink-prefetch), [RUN-MEMORY](runtime.md#run-memory)

- **EN** Train forecasts on training traces and evaluate unseen validation rows. Compare marginal frequency, previous token, preceding routed application and previous visit of a shared layer. Qualify an exact prefetch policy at matched 6/8 GiB with miss time, wasted reads, p50/p95/p99, footprint, swap and token parity.
- **IT** Stima le transizioni sul train e valutale sul valid. Confronta frequenza, token precedente, applicazione precedente e visita precedente del layer condiviso. Per promuovere il prefetch misura attese, byte inutili, p50/p95/p99, footprint, swap e parità dei token a 6/8 GiB.
- **ES-VE** Estima las transiciones con entrenamiento y evalúalas con validación. Compara frecuencia, token anterior, aplicación anterior y visita anterior de la misma capa. Para activar la lectura anticipada mide esperas, bytes desperdiciados, p50/p95/p99, huella, swap y paridad a 6/8 GiB.
- **Evidence** At lowering, `MODELC_EXPERT_ORDER=miss-density` ranks prefix-eligible experts by calibration uses per aligned resident byte, assuming equal cost per miss. Ternary experts still need a decode slot. On a held-out tiny trace with 768 assignments, a 256 KiB prefix and three slots reduced simulated misses from 470 to 352 and requested bytes from 7,700,480 to 5,767,168. With a 768 KiB prefix and 16 slots, misses increased from one to three. Runtime latency and physical I/O require a paired measurement. [Physical layout regression](../../tests/test_expert_order.c) `MODEL_PREFETCH_HISTORY=1` learns transitions between real application visits and affects prefetch only. The streaming tiny test preserved logits. A separate real 4 GiB comparison recorded about 10.05 GB of expert reads in 16 steps under the existing policy. [Fixed-weight runtime comparison](../measurements/evidence.md#retained-inkling-runtime-comparisons) The CLI observes the reference router. The offline scorer conditions on the first selected expert and predicts top-k; its recall measures agreement, while physical I/O depends on extent widths, residency and the runtime. Compare frequency and miss time saved per resident byte before enabling prefetch. Keep approximate routing (MODEL_SKIP) separate. [Trace producer](../../src/reference/routing.c) · [Held-out scorer](../../tools/routing_locality.py)
- **Implementation and next check** Demand reads can begin during activation preparation. History storage is reserved before leasing expert slots. One eligible victim is waited on when slots are busy and activation strides use the actual expert shape. Check matched token output and exposed waits against the retained binary. [Retained native instructions](../measurements/inkling-runtime.md)
- **Retained M4 result** Use native expert bytes and main-thread waits to identify the limiting stage. Native output checks passed at each tested horizon. Follow-up [RUN-PREFETCH-BUDGET](#run-prefetch-budget) addresses the switch outside the measured expert-budget range. [Matched requests](../measurements/inkling-runtime.md)
- **Held-out M4 pilot** The online predictor matched 201 of 286 predictions per timed code request at both caps. Decode went from 10.12 to 10.07 tok/s at 6 GiB and from 14.58 to 14.76 at 8 GiB. On Wiki, varying slots shifted memory from the resident prefix to streaming slots without growing the expert budget. Train/validation strategy comparisons, wasted reads and latency tails remain open. [Held-out locality and slot comparisons](../measurements/inkling-runtime.md#held-out-fixed-weight-runtime-qualification)
- **Cross-visit residency** Compare the existing replacement policy with retaining experts across visits to the same stored layer. Use a held-out route trace, the same exact router, byte cap and expert representations. Record eviction before reuse, logical bytes and main-thread wait per output token. Compare fused arithmetic on the same resident inputs to isolate its contribution. [Inkling serving implementations and experiments](../en/research/loop-serving.md)


<a id="run-persistent-sched"></a>

## RUN-PERSISTENT-SCHED · Reduce synchronization in one measured decode region

**Priority** P1 · **Models** dense and looped MoE · **Area** decode scheduling · **Stage** experimental · **Tiny** controller parity and dispatch count in a fixture · **Real** slower on the 4 GiB short teacher-forced comparison · **Depends on** [INK-DECODE](inkling.md#ink-decode), [MODEL-ABLATION](models.md#model-ablation)

- **EN** Measure useful work, idle workers, synchronization, routing and I/O separately. Select one frequent region for local dependencies. Keep necessary barriers for routing, reductions, causal attention and state. Accept only with matched ABBA timing, parity, energy and memory.
- **IT** Separa lavoro utile, inattività, sincronizzazione, routing e I/O. Prova dipendenze locali in una regione frequente. Mantieni le barriere necessarie per riduzioni, routing, causalità e stato. Confronta ABBA, parità, energia e memoria.
- **ES-VE** Separa trabajo útil, inactividad, sincronización, enrutamiento y E/S. Prueba dependencias locales en una región frecuente. Conserva las barreras que protegen las reducciones, el enrutamiento, la causalidad y el estado. Compara ABBA, paridad, energía y memoria.
- **Evidence** On real Inkling the chained controller increased decode time in both ABBA blocks at 4 GiB. It stays opt-in. [Fixed-weight runtime comparison](../measurements/evidence.md#retained-inkling-runtime-comparisons) The opt-in decode setting `MODEL_CACHE_MESSAGE_SOURCES=1` computes normalized snapshots once per loop restart for a single token when memory permits. The same weighted residual reduction consumes them throughout that pass. For eligible independent BF16 controllers, `MODEL_MESSAGE_CHAIN=1` runs each down projection, gates and blend in one work unit. The fixture checks that the triplet uses one pool dispatch instead of two, with identical intermediates and outputs. The region offers at most three independent units. End-to-end latency and energy remain open. [Dispatch and alias test](../../tests/test_message_schedule.c) [Loop runtime](../../runtime/tech/loop.c) · [Cache and restart test](../../tests/test_attention_bf16.c)
- **Profile** In the documented Inkling profile, 405 pool phases include 49.3 ms work and 19.4 ms between phases. The latter is a ceiling on what eliminating all gaps could save for that run. 2.56 GB/token is estimated operand traffic. [Decode evidence](inkling.md#ink-decode)
- **Implementation and next check** The chained controller remains opt-in after its negative 4 GiB result. Compare an independent region or change the pipeline only when it has a concrete dependency that can be removed. [Retained controller comparison](../measurements/evidence.md#retained-inkling-runtime-comparisons)

- **Candidate for single-token decode** The compiler emits a four-tap convolution after the routed MLP and a separate residual addition. A fused path could add the base vector to the rounded convolution result before storing it, while retaining the original MLP output in the convolution history. At width 2,304, 48 visits could avoid one intermediate store and load per visit, or 884,736 logical scratch bytes per token. This estimate covers scratch traffic only. The isolated M4 probe matched every output and ring byte over 154 steps including startup and wrap. Median latency was 1.396 µs for separate operators and 1.446 µs for the fused operator, with mixed directions across paired observations. The default retains the separate calls. [Probe source](../../bench/inkling_conv_write.c) Partial residual writes at block boundaries need the existing state update. [Emitter](../../src/lower/general.c) · [Convolution and history](../../runtime/tech/conv.c) · [Residual write](../../runtime/tech/residual.c) · [Measured expert I/O](../measurements/inkling-loop.json)

<a id="run-adaptive-plan"></a>

## RUN-ADAPTIVE-PLAN · Choose among precompiled schedules under load

**Priority** P2 · **Models** supported compositions · **Area** runtime policy · **Stage** validation · **Tiny** exact expert prefetch hysteresis, pressure and recovery verified · **Real** normal and reduced expert prefetch observed at 4/6/8 GiB on held-out Wiki and code · **Depends on** [CMP-KERNEL-IR](compiler.md#cmp-kernel-ir), [CMP-PARETO](compiler.md#cmp-pareto)

- **EN** Choose among validated variants for short decode, prompt prefill and pressure changes. Measure dispatch, transfers and synchronization by region. Check hysteresis, fallback, thermal behavior, latency tails, energy and cap compliance on workload transitions.
- **IT** Scegli fra varianti validate per decode breve, prefill e pressione di memoria. Misura invio, trasferimenti e sincronizzazioni per regione. Verifica isteresi, fallback, temperatura, code di latenza, energia e rispetto del limite al cambio del carico.
- **ES-VE** Selecciona variantes validadas para decode corto, prefill y presión de memoria. Mide envío, transferencias y sincronización por región. Comprueba histéresis, respaldo, temperatura, colas de latencia, energía y cumplimiento del límite cuando cambia la carga.
- **Evidence** Opt into request-level selection with `MODEL_ADAPTIVE_PLAN=1` on a binary with measured, full Metal prefill. The runtime budgets KV, temporary hidden states and format-specific shadow storage, and drops cached prefixes when switching execution paths. A fixture verifies the one-byte memory boundary, pressure and two-request recovery. Split and hybrid compositions still use their tuned policies. End-to-end timing and energy on dense hardware remain open. [Policy test](../../tests/test_adaptive_prefill.c) Tiny hybrid prefill at 1,037 tokens took 297.41 ms versus 70.45 ms on CPU. Measure end-to-end transitions before extending offload. [Hybrid prefill](inkling.md#ink-prefill) · [Host tuner](../../src/lower/tune.c)
- **Implementation and next check** With exact routing, the runtime can choose full, reduced or disabled speculative expert reads from actual consumption and unused evictions. Pressure limits the horizon and the policy probes for recovery. The fixture checks output, counters and the unchanged fixed path. Compare tails, bytes, energy and waits at each cap. [Runtime test](../../tests/test_expert_io.c)
- **Retained M4 result** The 4 GiB policy trial used horizon two. It did not enter the reduced or off state. Pressure recovery is exercised in the fixture. Effect on real workload transitions, tails and energy is open. [Measurements](../measurements/inkling-runtime.md)
- **Held-out M4 pilot** The six adaptive pairs reduced logical reads by 12–28%. Both 8 GiB Wiki requests stayed in reduced mode for all 752 decisions. The disabled state and pressure recovery were outside the observed pilot. Workload transitions, sustained tails and energy remain open. [Matched policy measurements](../measurements/inkling-runtime.md#held-out-fixed-weight-runtime-qualification)


<a id="run-expert-scheduler"></a>

## RUN-EXPERT-SCHEDULER · Schedule expert reads against their consumption time

**Priority** P1 · **Models** streamed MoE, including shared layers in loops · **Area** compiler lowering and decode I/O · **Stage** validation · **Tiny** compiler schedule, native I/O policy and comparison protocol · **Real** Inkling smoke, short matched decode and five-row prefill sample · **Depends on** [RUN-EXPERT-LOCALITY](#run-expert-locality), [RUN-PREFETCH-BUDGET](#run-prefetch-budget)

- **Scope** The combined switch exercises [prefetch admission](#run-io-deadline) and [shared-weight retention](#run-loop-retention) together. The child records track their separate acceptance criteria.
- **EN** Compare temporal admission and retention with the previous prefetch policy on identical weights, budgets and routes. Require matching output, report exposed main-thread wait per decode step, total decode time and bytes read. Include a repeated-layer workload and a single-pass MoE. Count a rejected speculation as a scheduling decision.
- **IT** Confronta le politiche di lettura anticipata e di mantenimento in RAM a parità di pesi, budget e routing. Verifica l’identità dell’output e misura attesa del thread principale per passo, durata del decode e byte letti. Includi un modello con layer ripetuti e un MoE senza loop. Conta anche le letture speculative rifiutate.
- **ES-VE** Compara las políticas de lectura anticipada y permanencia en caché con los mismos pesos, presupuesto y rutas. Verifica que la salida coincida y mide la espera del hilo principal por paso, el tiempo de decodificación y los bytes leídos. Incluye una carga con capas repetidas y un MoE de una sola pasada. Cuenta también las lecturas especulativas descartadas.
- **Evidence** The generated test schedule drives the native slot service. A completed speculative read of 16,384 bytes is consumed once. When demand arrives before dispatch, one demand read supplies the same bytes. With demand already in flight, the policy starts zero speculative bytes. The two resulting MoE output rows match the resident reference byte for byte. [Compiler visit table](../../src/lower/expert_schedule.c) · [Generated fixture](../../tests/test_expert_schedule.c) · [Native I/O test](../../tests/test_expert_io.c) · [Controlled comparison](../../tools/bench_ablation.py) · [Usage and interpretation](../en/runtime/decode-and-prefill.md#which-expert-is-worth-reading-now)
- **Inkling M4 smoke** The recorded greedy request for each setting used the same AOT-enabled relink, weights and input. Both settings emitted the same 12 token IDs over 11 decode steps. The runtime limit was 3 GiB under a sampled 4 GiB group RSS guard. The scheduler ran on all 528 visits, rejected 1,746 candidates on estimated value, and started zero speculative reads. In the enabled arm, the victim chosen for a demand read differed from the legacy choice for the same slot state 1,704 times. This smoke verifies output and policy activity on one input. [Smoke receipt](../measurements/inkling-expert-scheduler.json)

- **Matched M4 decode** On the same AOT relink, both arms used prefetch depth eight, a 3 GiB runtime limit and a sampled 4 GiB group guard. With scheduler off → on, median decode was 4.05 → 4.46 tok/s at 64 prompt tokens and 3.87 → 4.40 tok/s at 256. Each request decoded the same fixed 16-token continuation. Two ABBA blocks at 64 and one at 256 gave B−A decode deltas of -0.379, -0.365, -0.501 s. Separate proof requests before and after timing had matching logit checksums. The 64- and 256-token contexts are nested inputs from the same sequence. [M4 measurement receipt](../measurements/inkling-expert-scheduler-3g.json)
- **Five-row quality sample** The AOT executable scored one 512-token prefill row per domain against the original checkpoint teacher with NVFP4 experts. The perplexity changes in English, Italian, code, math and reasoning were +3.139%, +2.850%, +4.182%, -0.323%, -0.181% over 2,555 predictions. The new score used FP16 KV and ran without the decode scheduler. The original executable's gate used KV format 5 and remains scoped to that executable. The sample is a prefill check. [M4 measurement receipt](../measurements/inkling-expert-scheduler-3g.json)
- **Chat check** The five exact-answer requests at 12 output tokens and the free-form request at 48 all ended during reasoning, before a visible answer. With a limit of 256 on the same questions, 5 of 5 produced visible answers and 5 matched the expected answer. All ended at EOS after 50–155 output tokens. [M4 measurement receipt](../measurements/inkling-expert-scheduler-3g.json)

<a id="run-prefetch-budget"></a>

## RUN-PREFETCH-BUDGET · Select the expert prefetch horizon for the available runtime memory

**Priority** P1 · **Models** routed MoE · **Area** host tuning and runtime · **Stage** validation · **Tiny** budget changes, slot layout and pressure recovery verified · **Real** held-out depth comparison at 4/6/8 GiB with matching logit checksums · **Depends on** [RUN-EXPERT-LOCALITY](#run-expert-locality), [CMP-TUNE](compiler.md#cmp-tune)

- **EN** Fit and reuse a prefetch depth for the expert bytes actually available after allocating the core, KV and scratch. Outside the tested range, compare candidate horizons on a held-out native route. Check requested bytes, useful prefetches, exposed waits, output and tail latency as the KV grows. Keep the compile memory cap independent of the inference budget. The adaptive default also admits each speculative read by its observed value: the router probe's hit rate for that layer and rank, the device busy share and how often a displaced expert is demanded again. It reads nothing while two reads are in flight, and only into a slot holding nothing more used than the candidate. An explicit MODEL_PREFETCH stays a fixed ceiling.
- **IT** Scegli e riusa una profondità di prefetch per i byte che rimangono davvero agli esperti dopo core, KV e scratch. Fuori dall’intervallo misurato confronta più profondità sul routing nativo di testi riservati. Controlla byte richiesti, anticipi utili, attese, output e code di latenza al crescere della KV. Mantieni separati il limite di compilazione e il budget di inferenza. Il default adattivo ammette ogni lettura speculativa in base al valore osservato: la frequenza con cui la sonda del router indovina per quel layer e posizione, la quota di tempo in cui il disco è occupato e quanto spesso un esperto rimosso viene richiesto di nuovo. Non legge nulla con due letture già in corso e usa solo uno slot che non contiene nulla di più usato del candidato. Un MODEL_PREFETCH esplicito resta un tetto fisso.
- **ES-VE** Ajusta y reutiliza la profundidad de prefetch según los bytes disponibles para expertos después de reservar el núcleo, la KV y la memoria temporal. Fuera del intervalo medido, compara varias profundidades usando el enrutamiento nativo de textos reservados. Comprueba los bytes solicitados, las lecturas anticipadas útiles, la espera, la salida y las latencias de cola al crecer la KV. Conserva independientes los límites de compilación e inferencia. El valor por defecto adaptativo admite cada lectura especulativa según su valor observado: la tasa de acierto de la sonda del router para esa capa y posición, la fracción de tiempo con el disco ocupado y con qué frecuencia se vuelve a pedir un experto desalojado. No lee nada mientras haya dos lecturas en curso y solo usa un slot que no contenga nada más usado que el candidato. Un MODEL_PREFETCH explícito sigue siendo un tope fijo.
- **Evidence** This follow-up comes from the fixed-weight comparison. The retained schedule tuned expert residency with 512 MiB and applies those settings below 768 MiB. A 4 GiB process assigns about 2.60 GiB to experts and falls back to the router’s top-k of eight. Reducing the horizon to two changes reads and latency on an identical token sequence. The opt-in policy now selects its starting depth from the effective expert bytes and slot layout, then uses completed reads and useful hits to adjust it. An explicit depth still takes precedence. [Runtime fixture](../../tests/test_expert_io.c) [Native budget selection](../../runtime/native.c) · [Measured trade-off](../measurements/inkling-runtime.md)
- **Speculation check** On the tiny two-expert fixture the estimator gives identical state for identical observations. A router probe that is always wrong costs at most 5 speculative reads in its first 40 decode pairs and none in the next 30, and one that is always right brings them back. With an explicit depth every pair still reads, and with two reads in flight none do. Output matched prefetch off in every case, and the five tiny MoE native budget fixtures matched the resident run. No real-model result: the effect on Qwen4 decode is to be measured against prefetch off. [Policy](../../runtime/tech/expert_speculation.h) · [Fixture test](../../tests/test_expert_io.c)
- **Held-out M4 pilot** Eight → two reduced logical decode expert reads by 24–33% on the three validation inputs at each cap. The same test with 128 configured slots on code at 8 GiB cut reads but increased exposed wait. Each comparison has one timed block. Repeat on longer requests as KV grows before choosing a default. [Matched depth and residency measurements](../measurements/inkling-runtime.md#held-out-fixed-weight-runtime-qualification)

<a id="run-io-deadline"></a>

## RUN-IO-DEADLINE · Schedule expert reads against the time of consumption

**Priority** P1 · **Models** streamed MoE · **Area** critical-path I/O · **Stage** validation · **Tiny** native deadline and urgent-read ordering tested · **Real** rejection and short matched I/O comparisons on Inkling · **Depends on** [RUN-EXPERT-SCHEDULER](#run-expert-scheduler)

- **EN** The scheduler already estimates overlap, eviction and contention. Compare against the previous policy with identical payloads, outputs and RAM. Report exposed wait per decode step and end-to-end decode time.
- **IT** Lo scheduler stima già sovrapposizione, sfratti e contesa. Confronta le politiche a parità di pesi, output e RAM. Riporta attesa esposta per passo e durata totale del decode.
- **ES-VE** El planificador ya estima el solapamiento, los desalojos y la contención. Compara ambas políticas con los mismos pesos, salida y RAM. Registra la espera por paso y la duración total de la decodificación.
- **Evidence** [Native scheduling and feedback](../../runtime/tech/moe.c) · [Priority regression](../../tests/test_expert_io.c)
- **Qwen4 baseline** At 3 GiB, the indexed package spent 164.04 ms of one 231.00 ms decode step waiting on experts. Compare an early-issue candidate against this path with the same IDs and residency. Record request-to-issue delay, first use, ready time, consumer wait and p95 urgent latency. [M4 evidence and engine comparison](../measurements/evidence.md#which-qwen4-reads-can-start-before-demand)
- **Compiled visit order** Staged QSA relinking can recover the expert schedule after checking the stored block offsets against the compiled graph. The installed indexed Qwen4 package predates this change. With tracing enabled, a probe can run the successor router on the current activation and record suggestions before the real routing decision. Compare with calibrated expert frequency, record misses covered before use, and charge false reads. [Measurement and flags](../measurements/evidence.md#measuring-read-deadlines-in-decode)
- **Qwen4 matched decode** With 3 GiB and depth four, the AOT policy reduced median logical expert reads by 249 MB over 16 steps and increased foreground expert wait by 477 ms. The early successor router was considerably more accurate than static frequency, but many cold suggestions would arrive late. Qualify changes to admission and retention against demand latency at equal resident capacity. [Measured comparisons](../measurements/evidence.md#fixed-weight-qwen4-35b-comparisons-on-m4)
- **Inkling smoke** The admission policy rejected every candidate in this request. A real request that starts a speculative read and paired timings are still needed to evaluate useful overlap. [Smoke receipt](../measurements/inkling-expert-scheduler.json)

- **Matched M4 I/O** At 64 and 256 prompt tokens, median logical decode reads were 12.939 → 9.443 GB and 13.510 → 9.574 GB respectively. Median main-thread wait per decode step was 189.32 → 169.15 ms and 198.62 → 170.52 ms. The scheduler rejected every candidate and started zero speculative reads in these requests. The byte counts are logical requests to the slot service. Useful overlap from admitted reads and physical SSD traffic remain unmeasured. [M4 measurement receipt](../measurements/inkling-expert-scheduler-3g.json)

<a id="run-loop-retention"></a>

## RUN-LOOP-RETENTION · Retain experts according to upcoming visits to shared weights

**Priority** P1 · **Models** looped MoE · **Area** expert residency · **Stage** validation · **Tiny** shared groups and token wrap tested · **Real** changed victim choices and a no-prefetch control on Inkling · **Depends on** [RUN-EXPERT-SCHEDULER](#run-expert-scheduler)

- **EN** Use the compiled next visit to the same stored group when pricing a victim. To attribute the benefit to retention, keep admission fixed and isolate victim selection. Check payload, output, reread bytes and exposed wait.
- **IT** Il lowering identifica la prossima visita allo stesso gruppo di pesi. Per attribuire un guadagno alla retention, fissa la politica di ammissione e varia solo la scelta della vittima. Confronta pesi, output, byte riletti e attesa.
- **ES-VE** El compilador identifica la próxima visita al mismo grupo de pesos. Para medir el aporte de la retención, mantén fija la admisión y cambia solo la selección del experto que se desaloja. Compara pesos, salida, bytes releídos y espera.
- **Evidence** [Visit table](../../src/lower/expert_schedule.c) · [Replacement and wrap regression](../../tests/test_expert_io.c)
- **Inkling smoke** The retention counter measures different demand-victim choices within the combined policy. An isolated comparison with the same admission policy in both arms is still needed. [Smoke receipt](../measurements/inkling-expert-scheduler.json)

- **No-prefetch control** In one 64-token ABBA block, legacy prefetch zero → scheduler on with a configured depth of eight gave 4.31 → 4.46 decode tok/s, 9.598 → 9.443 GB of logical reads and 181.64 → 172.26 ms of wait per step. The block changed decode by -123.91 ms with matching checksum. Both arms started zero speculative reads. The combined policy changed demand-victim choices in the enabled arm. An isolated retention comparison and wider workload coverage remain open. [M4 measurement receipt](../measurements/inkling-expert-scheduler-3g.json)

The decode-only expert pool can also borrow memory after prefill. The CPU runtime counts the extra expert slots that would fit at the current memory cap before releasing any prompt scratch. It returns slots when KV grows, memory pressure rises or the request ends. Measure hits in the borrowed slots, read bytes, wait per token and the cost of returning the memory before the next prompt. Across four single-row MoE calls alternating between two inputs, borrowing reduced demand reads from four to two. All four output rows matched byte for byte. The loop retains its trained number of passes. [Runtime and counters](../../runtime/native.c) · [Slot tests](../../tests/test_expert_io.c) · [Basalt memory policy](https://github.com/jesdga95/basalt/blob/main/docs/models/inkling2.md#memory)

On Inkling AOT at a 3 GiB cap, the prior executable and both modes of the relinked runtime matched the logit checksum `057dad78cea2250e` on 64 input tokens and 16 forced decode steps, using FP16 KV in all three runs. With borrowing enabled, the active slot count stayed at 193 despite a ceiling of 232. No scratch was released and no borrowed slots were used. Logical expert reads were 9.493 GB with borrowing off and 9.495 GB with it on. This single pair did not exercise extra residency on the real model.

<a id="run-io-energy"></a>

## RUN-IO-ENERGY · Estimate the energy cost of streaming expert weights

**Priority** P2 · **Models** streamed MoE · **Area** energy measurement · **Stage** planned · **Tiny** existing process and system meters · **Real** idle-host paired measurement pending · **Depends on** [MODEL-COMPARE](models.md#model-compare)

- **EN** Compare matched resident and streamed workloads and record joules per token, output, elapsed time, logical read bytes and wait. Label the difference as whole-workload energy attributable to the configuration. Direct SSD energy requires a separately verified hardware counter.
- **IT** Confronta carichi residenti e in streaming a parità di lavoro. Riporta joule per token, output, tempo, byte logici e attesa. La differenza misura l’effetto della configurazione sull’intero carico. Per attribuire joule all’SSD serve un contatore hardware verificato.
- **ES-VE** Compara cargas equivalentes con pesos residentes y en streaming. Registra julios por token, salida, duración, bytes lógicos y espera. La diferencia mide el efecto de la configuración sobre toda la carga. Para atribuir energía al SSD hace falta un contador de hardware verificado.
- **Evidence** [Energy meter](../../tools/energy.c) · [Paired measurement](../../tools/bench_ablation.py)

<a id="run-compact-experts"></a>

## RUN-COMPACT-EXPERTS · Use compact expert formats within the resident memory budget

**Priority** P0 · **Models** streamed MoE · **Area** expert layout and kernels · **Stage** planned · **Tiny** base-3 disk packing per matrix, expanded slots and SME prefill of mixed experts exist · **Real** matched residency pending · **Depends on** [CMP-PROJECTION-PRECISION](compiler.md#cmp-projection-precision), [CMP-TERNARY-FIT](compiler.md#cmp-ternary-fit), [CMP-TERNARY-KERNELS](compiler.md#cmp-ternary-kernels)

- **EN** Compare base-3 payloads (five trits per byte) and two-bit compute layouts with identical weights. Measure unpacking, direct consumption and a cache that can hold differently sized experts. Report actual disk and resident bytes, useful resident experts, exposed read wait, throughput and energy when available. Include metadata, workspace and generated kernel size in the cost model.
- **IT** Confronta gli stessi pesi in base 3 (cinque trit per byte) e nel layout di calcolo a due bit. Misura espansione, calcolo diretto e una cache per esperti di dimensione diversa. Registra byte su disco e residenti, esperti utili in RAM, attesa di lettura, token/s ed energia quando misurabile. Conta anche metadati, memoria di lavoro e dimensione del codice.
- **ES-VE** Compara los mismos pesos en base 3 (cinco dígitos ternarios por byte) y en el formato de cálculo de dos bits. Mide la expansión, el cálculo directo y una caché para expertos de distintos tamaños. Registra bytes en disco y en RAM, expertos útiles residentes, espera por lecturas, tokens/s y energía cuando se pueda medir. Incluye metadatos, memoria de trabajo y tamaño del código.
- **Evidence** [Native expert cache](../../runtime/native.c) · [Measured format costs](compiler.md#cmp-cost-model)

The expert file and the runtime now accept a ternary matrix next to 2 to 4 bit ones in the same expert. The read brings the extent to the end of the slot and unpacks each ternary matrix forward in place into the two-bit layout; the others are moved as they are. The slot is sized for the unpacked expert and the cache counts the read bytes by their extent. An expert with any ternary matrix is never in the mapped prefix. Mixed experts, ternary ones included, also run on SME: each matrix is expanded at its own width (a ternary one from its two-bit codes) and they stay off the Metal path. The tiny Qwen3 MoE model scored within 1.4×10⁻⁵ nat of the C model with ternary projections, with the same scores and greedy tokens at budgets of 1 byte and 319,488 bytes. With every expert sent to SME, five plans (3/4, 4/3, ternary in either position, 4/2 and uniform ones) scored within 0.001015 nat per token of NEON, the fused and panel paths gave identical scores and so did budgets of 1 byte and half the file. A synthetic expert had a relative error against exact weights of 4.2×10⁻⁴ to 5.7×10⁻⁴ on SME with int16 operands, 1.3×10⁻² to 1.8×10⁻² with int8, and 8.7×10⁻³ to 1.4×10⁻² on NEON. [SME expert test](../../tests/test_sme_expert.c) Not measured: unpacking cost, direct consumption of base 3, matched residency, I/O, and SME speed or energy for these experts.

Il file degli esperti e il runtime accettano ora una matrice ternaria accanto a matrici a 2–4 bit nello stesso esperto. La lettura porta l’estensione in fondo allo slot e espande ogni matrice ternaria in avanti, sul posto, nel layout a due bit; le altre sono spostate così come sono. Lo slot è dimensionato per l’esperto espanso e la cache conta i byte letti secondo la loro estensione. Un esperto con una matrice ternaria non entra mai nel prefisso mappato. Gli esperti misti, anche con una matrice ternaria, usano ora anche SME: ogni matrice è espansa con la propria larghezza (quella ternaria dai suoi codici a due bit) e restano fuori dal percorso Metal. Il modello Qwen3 MoE minuscolo, con proiezioni ternarie, ha dato punteggi entro 1,4×10⁻⁵ nat dal modello C, con gli stessi punteggi e gli stessi token greedy con budget di 1 byte e di 319.488 byte. Con tutti gli esperti su SME, cinque piani (3/4, 4/3, ternario in entrambe le posizioni, 4/2 e uniformi) hanno dato punteggi entro 0,001015 nat per token da NEON; i percorsi fuso e a pannelli hanno dato punteggi identici, come i budget di 1 byte e di metà file. Un esperto sintetico ha avuto un errore relativo sui pesi esatti di 4,2×10⁻⁴–5,7×10⁻⁴ su SME con operandi int16, 1,3×10⁻²–1,8×10⁻² con int8 e 8,7×10⁻³–1,4×10⁻² su NEON. [Test dell’esperto SME](../../tests/test_sme_expert.c) Non misurato: costo dell’espansione, uso diretto della base 3, residenza equivalente, I/O e velocità o energia di SME per questi esperti.

El archivo de expertos y el runtime ahora aceptan una matriz ternaria junto a matrices de 2 a 4 bits en el mismo experto. La lectura lleva la extensión al final del slot y expande cada matriz ternaria hacia adelante, en el sitio, al formato de dos bits; las demás se mueven tal cual. El slot se dimensiona para el experto expandido y la caché cuenta los bytes leídos según su extensión. Un experto con alguna matriz ternaria nunca entra en el prefijo mapeado. Los expertos mixtos, también con una matriz ternaria, ahora se ejecutan además en SME: cada matriz se expande con su propio ancho (la ternaria desde sus códigos de dos bits) y siguen fuera de la ruta Metal. El modelo Qwen3 MoE pequeño, con proyecciones ternarias, dio puntuaciones a 1,4×10⁻⁵ nat del modelo C, con las mismas puntuaciones y los mismos tokens greedy con presupuestos de 1 byte y de 319.488 bytes. Con todos los expertos en SME, cinco planes (3/4, 4/3, ternario en cualquier posición, 4/2 y uniformes) dieron puntuaciones a 0,001015 nat por token de NEON; las rutas fusionada y por paneles dieron puntuaciones idénticas, igual que los presupuestos de 1 byte y de medio archivo. Un experto sintético tuvo un error relativo frente a los pesos exactos de 4,2×10⁻⁴ a 5,7×10⁻⁴ en SME con operandos int16, de 1,3×10⁻² a 1,8×10⁻² con int8 y de 8,7×10⁻³ a 1,4×10⁻² en NEON. [Prueba del experto en SME](../../tests/test_sme_expert.c) No se midió: costo de la expansión, uso directo de la base 3, residencia equivalente, I/O ni velocidad o energía de SME en estos expertos.
