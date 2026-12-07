# Compiler and validation

[Roadmap](README.md) · [Status](status.md)

<a id="cmp-cost"></a>

## CMP-COST · Build cost at fixed memory and quality

**Priority** P1 · **Models** compiler and Inkling reference workload · **Area** compiler · **Stage** validation · **Tiny** lazy SME scoring and reference replay tested · **Real** 4 GiB host tuning measured; cold/warm comparisons open · **Depends on** [INK-BUILD](inkling.md#ink-build)

- **EN** Compare cold and warm builds with the same model, widths, calibration rows, gate coverage and resource caps. Separate reference, sensitivity, calibration, lower/link, tune and validation costs. Optimize the largest remaining phase and retain reproducible passing results. Historical durations and estimates are comparison points.
- **IT** Confronta build a freddo e a caldo con modello, bit, righe di calibrazione, copertura e limiti uguali. Misura separatamente reference, sensibilità, calibrazione, lower/link, tune e validazione. Ottimizza la fase più costosa e conserva i risultati riproducibili che passano. Tempi storici e stime servono per il confronto.
- **ES-VE** Compara compilaciones en frío y en caliente con el mismo modelo, bits, filas, cobertura y límites. Mide por separado referencia, sensibilidad, calibración, lower/link, tune y validación. Optimiza la fase más costosa y guarda los resultados reproducibles que pasen. Usa los tiempos históricos y las estimaciones como referencia.
- **Evidence** A tiny cold-reference host build took 108.05 s, of which 36.6 s was tuning. With a cached gate reference and fresh sensitivity, calibration and tuning, the integrated tiny run took 89.97 s. The earlier real 10.9 GB host tune alone took 10,794 s. [Tiny host measurements](../measurements/evidence.md#small-fixtures-and-targeted-comparisons) · [Measurement protocol](../en/measurements/protocol.md) · [Compiler stages](../en/compiler/pipeline.md)

- **Measured on Inkling** The original 320-row teacher reference took 5,540 s and the 90 search reference rows took 2,068 s. In the linked run, host tuning took 9,290 s, including 3,194 s for SME and 1,886 s for KV. SME quality checks alone took 2,741 s. The initial lowering took 32 s and the final link 8.5 s. Preserve calibration and gate coverage when evaluating reuse of these expensive stages. [Measurement protocol](../en/measurements/protocol.md)
- **Implementation and next check** A cold SME search now evaluates the quality reference only when a contender survives the timing filter. The no-contender fixture starts zero quality scorers. Compare complete cold and warm runs with the same panels, shape, physical cap and selected settings. [Tuning regression](../../tests/test_tune_cache.c)

<a id="cmp-memory"></a>

## CMP-MEMORY · Bound compilation and release file-backed pages

**Priority** P0 · **Models** compiler and Inkling reference workload · **Area** memory · **Stage** implemented · **Tiny** bounded readout, carry and payload parity verified · **Real** end-to-end cap pending · **Depends on** none

- **EN** Preserve forward batch shape and gate arithmetic. Check that cold reference, cache store/restore, C-candidate scoring, lowering and tuning remain under the aggregate limit, with both RSS and physical footprint recorded.
- **IT** Mantieni la forma dei batch e l’aritmetica del gate. Verifica che reference a freddo, scrittura e ripristino cache, scoring C, lowering e tuning rientrino nel limite aggregato. Registra RSS e footprint fisico.
- **ES-VE** Conserva la forma de los lotes y la aritmética del gate. Verifica que la referencia en frío, la escritura y restauración de caché, la puntuación C, el lowering y el tuning respeten el límite total. Registra tanto RSS como la huella física.
- **Evidence** Tiny matched baseline core and expert blobs under 0.5 GiB. The first real run stopped at 4,000.5 MiB RSS with 458.7 MiB footprint in the same sample. The resumed real C search stayed at or below 1.80 GiB sampled RSS through that phase. File-backed codes have explicit release points. [Constrained-memory measurements](../measurements/evidence.md#compilation-with-constrained-memory) · [Readout guard](../../src/reference/reference.c) · [Packed-score regression](../../tests/test_inkling.c)

<a id="cmp-sample"></a>

## CMP-SAMPLE · Explicit exploratory and full gate modes

**Priority** P1 · **Models** all built text models · **Area** validation · **Stage** implemented · **Tiny** sampled compile verified · **Real** comparable sample run externally · **Depends on** [INK-BUILD](inkling.md#ink-build)

- **EN** Let the compiler finish with a tuned binary plus an explicitly sampled report. Select rows before computing their teacher, cache matching rows for the full gate, and report real coverage and full-gate status separately. Compare the two modes on one binary.
- **IT** Fai terminare il compilatore con binario ottimizzato e report esplicitamente a campione. Scegli le righe prima di calcolare il teacher, riusa quelle corrispondenti nel gate completo e riporta separatamente copertura e stato completo. Confronta le modalità sullo stesso binario.
- **ES-VE** Permite que el compilador termine con un binario afinado y un informe que indique el muestreo. Selecciona las filas antes de calcular la referencia, reutiliza las que coincidan en el gate completo e informa por separado la cobertura y el estado de ese gate. Compara los dos modos con el mismo binario.
- **Evidence** With `compile --verification sample`, the teacher computes the first full-shape batch for each domain or reuses authenticated full-reference rows. The executable scores the first held-out row in each mode. The report records predictions, domain limits, native/C agreement and `passed_quality_gate: false`. Scores exceeding the sample limits are reported without changing the chosen widths. A tiny five-domain compile exercised this case. Full verification remains the default. A cold sample saves the exact first teacher batch per domain in a separate checksummed partial record. A subsequent full gate reuses those batches and evaluates the remaining rows. For tiny Inkling the final full record matched a cold full evaluation byte for byte after reusing 8 of 64 rows per domain. The full mode with a pinned producer still requires a complete record from that producer. [Gate regression](../../tests/test_gate.c) · [Real exploratory sample](../measurements/evidence.md#native-scores-and-free-generation-under-the-memory-cap)

<a id="cmp-reference"></a>

## CMP-REFERENCE · Reuse weights during cold teacher forward

**Priority** P1 · **Models** mapped MoE, starting with Inkling · **Area** reference · **Stage** validation · **Tiny** paired expert reuse, exact states and scores · **Real** main I/O cost observed · **Depends on** [CMP-MEMORY](#cmp-memory)

- **EN** Measure checkpoint reads, expert widening and forward separately. Try reusing a layer's weights across multiple fixed-shape row batches within the cap. Require the same logits and row scores and compare read bytes and wall time.
- **IT** Misura a parte letture del checkpoint, conversione degli esperti e forward. Prova a riusare i pesi di un layer fra batch della stessa forma entro il limite. Richiedi gli stessi logit e score per riga e confronta byte letti e tempo reale.
- **ES-VE** Mide por separado la lectura del checkpoint, la conversión de expertos y el forward. Prueba reutilizar los pesos de una capa entre lotes de forma fija dentro del límite. Exige los mismos logits y puntajes por fila y compara bytes leídos y tiempo transcurrido.
- **Evidence** The reference decoder widens interleaved gate/up weights directly into their final FP32 row order for NVFP4 and MXFP8. At width 2,304 and expert hidden width 1,152 this removes 20.25 MiB of temporary storage and 40.5 MiB of logical copy traffic per expert expansion. The fixture checks both layouts across chunk and expert boundaries. Read bandwidth, resident memory and elapsed time on the real teacher still require measurement. With `MODELC_REFERENCE_PAIRED=1`, two equal forward batches share the widened trunk layer. Each batch keeps its own carry, original GEMM dimensions and expert routing. A capped run first executes a single batch, then checks peak RSS, current residency, footprint and the estimated extra carry before admitting each pair. A tiny 25-row score opened 48 layers instead of 64 at 512 MiB. A one-byte cap restored all 64 openings. Hidden states, logits and scores matched the original path byte for byte. The real 8×511 shape needs about 287 MiB of extra carry if admitted. Real time and memory savings require a cold teacher measurement. [Decoder](../../src/frontend/nvfp4.c) · [Layout regression](../../tests/test_expert_widen.c)
- **Implementation and next check** When both forward batches fit, they share the widened expert for the same visit. The tiny agreement fixture reduced expert expansions from 256 to 128 and preserved hidden states, logits and row scores. A tight budget falls back to one batch. The remaining test is cold real forward time, I/O and peak memory. [Paired reference regression](../../tests/test_inkling.c)

<a id="cmp-tune"></a>

## CMP-TUNE · Cold KV, SME and draft verification

**Priority** P1 · **Models** dense and MoE · **Area** tuning · **Stage** implemented · **Tiny** verified · **Real** Inkling cold KV/SME and final tuning measured · **Depends on** [INK-BUILD](inkling.md#ink-build)

- **EN** Separate link, prefill, score, energy and draft-verification wall time. Compare selected settings with the exhaustive choice, keep every candidate that can win, and rerun matched real native prefill and decode. Reuse an exact prefix only when expert residency and rollback are comparable.
- **IT** Misura separatamente link, prefill, score, energia e verifica delle bozze. Confronta le impostazioni con la selezione esaustiva, conserva tutti i candidati che possono vincere e ripeti prefill e decode nativi sul reale. Riusa un prefisso esatto solo con residenza esperti e rollback comparabili.
- **ES-VE** Mide por separado el enlace, prefill, puntaje, energía y verificación de propuestas. Compara la selección con la búsqueda exhaustiva, conserva todos los candidatos que puedan ganar y repite prefill y decode nativos en el modelo real. Reutiliza el prefijo exacto solo cuando la residencia de expertos y la restauración sean comparables.
- **Evidence** SME candidates share a binary, exact score reuse and bounded readout are implemented, and compatible draft trials reuse prefixes. Fixed tiny KV scoring improved 4.0–5.3%. In a separate tiny test the combined cold sweep took 12.05 s before and 12.67 s after. Looped tiny host tuning selected expert `SME_INT16=15`. [Tuner](../../src/lower/tune.c) · [KV/SME reproducer](../../tests/check_kv_tune.py) · [Verification reproducer](../../tests/check_verify.py)

<a id="cmp-cache"></a>

## CMP-CACHE · Reuse calibration, sensitivity, tune and artifacts

**Priority** P1 · **Models** compiler and Inkling reference workload · **Area** compiler · **Stage** implemented · **Tiny** byte parity verified · **Real** partial replay verified · **Depends on** none

- **EN** Reuse teacher panels, unchanged calibrated segments and sensitivity, and qualify tuned settings by runtime, inputs and effective resource limits. Compare payload bytes and gate results after restore, and retain lowering artifacts for direct relink.
- **IT** Riusa pannelli teacher, segmenti calibrati invariati e sensibilità. Valida le impostazioni di tuning rispetto a runtime, input e limiti effettivi. Confronta byte del payload e risultati del gate dopo il ripristino e conserva i file del lowering per il relink diretto.
- **ES-VE** Reutiliza los paneles de referencia, los segmentos calibrados que no hayan cambiado y la sensibilidad. Valida la configuración según el runtime, las entradas y los límites efectivos. Compara los bytes del payload y los resultados del gate tras restaurar la caché y guarda los archivos del lowering para reenlazar directamente.
- **Evidence** The compiler publishes the pooled MoE sensitivity JSON with an atomic rename after flushing and synchronizing the replacement. A forced short write preserves the previous table byte for byte, and a reader that already opened it finishes on the same version. [Cache replacement regression](../../tests/test_moe_cache.c) One paired tiny test took 127.74 s cold and 39.25 s warm, with identical core, experts and gate scores. The real 4 GiB resume restored both teacher caches and every calibrated segment, with 125.8 s reported for cache reads. Grouped native search and gate reuse keep separate processes for positive approximate expert skipping. [Gate and cache regression](../../tests/test_gate.c) · [Tuning cache test](../../tests/test_tune_cache.c) · [Pipeline](../en/compiler/pipeline.md)

<a id="cmp-sens"></a>

## CMP-SENS · Cheaper MoE sensitivity and loop calibration

**Priority** P1 · **Models** MoE, looped Inkling · **Area** quantization · **Stage** validation · **Tiny** exact worker scheduling verified · **Real** anchor and scheduling impact pending · **Depends on** [INK-GATE](inkling.md#ink-gate)

- **EN** Compare the optional four-bit-anchor sensitivity and possible cross-layer scheduling at fixed rows and caps. Record exact payload parity for scheduling and all five gate panels for approximations. Retain the full-sensitivity baseline.
- **IT** Confronta sensibilità con ancora opzionale a quattro bit e possibile pianificazione fra layer, a righe e limiti fissi. Registra parità esatta del payload per la pianificazione e i cinque pannelli per le approssimazioni. Conserva la baseline di sensibilità completa.
- **ES-VE** Compara la sensibilidad con ancla opcional de cuatro bits y la posible planificación entre capas con las mismas filas y límites. Registra la igualdad exacta del payload para la planificación y los cinco paneles para las aproximaciones. Conserva la referencia de sensibilidad completa.
- **Evidence** Ordered reductions and independent expert scheduling preserved tiny payload bytes. The real saved sensitivity matched the current input. The optional four-bit anchor estimates some widths from measured points and still needs an end-to-end real comparison. [Sensitivity and packed widths](../../src/analysis/moe.c) · [Calibrator](../../src/quant/calibrate.c) · [Expert tests](../../tests/test_moe_small.c)
- **Implementation and next check** Compare the four-bit-anchor estimator against exhaustive measurement with the same corpus and memory cap. The exact expert schedule and the approximate estimator have separate acceptance criteria. The real five-domain gate is required for the estimator. [Domain calibration regression](../../tests/check_domain_cache.py)

<a id="cmp-audit"></a>

## CMP-AUDIT · Exact compiler kernels and tiled factor option

**Priority** P2 · **Models** dense and MoE · **Area** kernels · **Stage** implemented · **Tiny** verified · **Real** optional tiled factorization impact pending · **Depends on** [CMP-COST](#cmp-cost)

- **EN** Preserve exact packed bytes in the audited repair, GPTQ, cache and reference optimizations. Compare optional `MODELC_TILED_CHOLESKY=1` against LAPACK on a model build and require the native gate before making it the default.
- **IT** Preserva i byte dei pesi nelle ottimizzazioni verificate di repair, GPTQ, cache e reference. Confronta l’opzione `MODELC_TILED_CHOLESKY=1` con LAPACK su una build e richiedi il gate nativo prima di cambiare il default.
- **ES-VE** Conserva exactamente los bytes empaquetados en las optimizaciones de reparación, GPTQ, caché y referencia. Compara `MODELC_TILED_CHOLESKY=1` con LAPACK en una compilación y exige el gate nativo antes de cambiar el valor por defecto.
- **Evidence** Transposed repair, parallel products, concurrent experts, calibrated-layer reuse and exact reference exponentials are implemented. At width 4,864 tiled factor preparation took 0.262 s versus 0.374 s with LAPACK. Repeated tiled factors and packed weights matched exactly. [Quantizer](../../src/quant/quant.c) · [Factorization test](../../tests/test_quant.c#L506)

<a id="cmp-domain-alloc"></a>

## CMP-DOMAIN-ALLOC · Allocate expert widths against the worst calibration domain

**Priority** P1 · **Models** routed and looped MoE · **Area** quantization · **Stage** experimental · **Tiny** domain calibration and fixed-budget allocation verified · **Real** qualification pending · **Depends on** [CMP-SENS](compiler.md#cmp-sens), [INK-GATE](inkling.md#ink-gate)

- **EN** Fit on training data. Compare scalar allocation, extra code calibration and domain-aware allocation at the same byte budget. Record actual bytes, widths, rare-expert coverage and the five independent prefill/decode gate deltas.
- **IT** Confronta allocazione scalare, calibrazione extra sul codice e piano per dominio con lo stesso budget. Registra byte effettivi, bit, copertura degli esperti rari e scarti sui cinque domini riservati in prefill e decode.
- **ES-VE** Compara la asignación escalar, la calibración adicional con código y el reparto por dominio con el mismo presupuesto. Registra bytes reales, cobertura de expertos poco frecuentes y resultados de los cinco dominios reservados en prefill y decode.
- **Evidence** Enable the prototype with `--domain-alloc on` on `bits` or `compile`. The starting allocator prices a shared gate/up/down width per expert. A cold sensitivity pass accumulates routed output error by training domain. Rare experts are shrunk toward the pooled estimate. A cached table can use a matching domain-error sidecar, while historical or interpolated widths fall back to routing exposure. A tiny looped calibration with a 4-bit anchor measured 256 of 320 expert/width pairs. A separate fixed-budget fixture reassigned an upgrade when only the code-domain error changed. [How the estimate is formed](../en/compiler/weights/experts.md) [Cold and warm check](../../tests/check_domain_cache.py) The version-1 layout and equal-byte fixture below implement the per-projection trial. [Sensitivity and allocation](../../src/analysis/moe.c) · [Gate](inkling.md#ink-gate)
- **Implementation and next check** The versioned expert layout accepts independent affine widths for gate/up and down in supported stacked and split collections. On Qwen3 MoE tiny, all 16 experts used mixed widths in 786,432 aligned bytes. The worst native/C gap on the two prose panels was 0.000580 nat/token. On the looped tiny fixture, eight mixed experts out of 64 occupied the same 1,048,576-byte sidecar as the uniform plan. NEON matched between prefill, decode and streamed/resident modes. Against C the CPU+SME configuration without residual planes differed by −0.026496 nat per token, outside the 0.025 bound. `bits --domain-alloc candidates --projection-candidates on` proposes at most one alternative per domain using real adjacent-width evidence. It can trade a down-width increase in one expert for a decrease in a second. Projection quality remains unmeasured until scoring. Compare domain errors on identical independent texts and check the actual aligned payload, as the core and expert sidecar have separate costs. [Allocation regression](../../tests/test_domain_alloc.c)

<a id="cmp-cost-model"></a>

## CMP-COST-MODEL · Measure the execution cost of an expert format

**Priority** P1 · **Models** routed and looped MoE · **Area** latency, I/O and energy · **Stage** validation · **Tiny** fixed-payload trace and held-out selection guards tested · **Real** qualification pending · **Depends on** [INK-DECODE](inkling.md#ink-decode), [INK-PREFETCH](inkling.md#ink-prefetch)

- **EN** Measure compute, unpack and cold reads by shape, bit width, batch, activation format and backend. Fit on part of the trace, report held-out prediction errors and compare the selected plan with the byte-only baseline.
- **IT** Misura calcolo, decompressione e letture a freddo per forma, bit, batch, attivazioni e backend. Verifica gli errori su tracce riservate e confronta il piano scelto con quello basato sui byte.
- **ES-VE** Mide cómputo, desempaquetado y lecturas en frío por forma, bits, lote, activaciones y backend. Evalúa el error en trazas reservadas y compara el plan con el que usa solo los bytes.
- **Evidence** The [offline cost model](../../tools/expert_cost.py) combines native timing with trace replay on the retained NEON expert layout. It fits resident computation by width and the exposed portion of I/O, checks errors on separate validation rows and retains the baseline if a predicted gain is within twice the largest held-out absolute error. The tiny fully resident trace replayed 384 expert assignments per split. Fitting and selection were tested on controlled fixtures. A measured comparison needs at least two retained plans, matching benchmark token IDs and budgets that distinguish the read costs. A P0 entry has no physical extent. A trace that actually selects a pruned expert cannot stand in for the compiled route. Mixed gate/up and down encodings have their own fitted costs. The retained Inkling table contains 237 pruned and 267 ternary entries among 3,072 experts, with 48 application visits. [Study manifest and regression](../../tests/test_expert_cost.py)
- **Implementation and next check** The cost fit binds trace input IDs and packed operands to the matching benchmark. `route --trace-ids` exports the sequences used by the router. Candidate choice accounts for held-out error. A real study still needs competing formats, matched request IDs and measured I/O. [Calibration](../../tools/expert_cost.py)

<a id="cmp-pareto"></a>

## CMP-PARETO · Keep comparable non-dominated build candidates

**Priority** P1 · **Models** supported models · **Area** candidate selection · **Stage** validation · **Tiny** cohort identity, uncertainty and independent-gate isolation tested · **Real** qualification pending · **Depends on** [CMP-DOMAIN-ALLOC](compiler.md#cmp-domain-alloc), [CMP-COST-MODEL](compiler.md#cmp-cost-model), [MODEL-COMPARE](models.md#model-compare)

- **EN** Compare candidates with matching checkpoint, evaluation protocol and hardware. Keep the trade-offs among size, individual domain losses and measured resource objectives. Select on search panels, then validate the selected candidate once on independent texts.
- **IT** Confronta checkpoint, protocollo e hardware equivalenti. Conserva i compromessi tra dimensione, perdita per dominio e risorse misurate. Scegli sui pannelli di ricerca e valida la scelta su testi indipendenti.
- **ES-VE** Compara candidatos del mismo checkpoint, protocolo y hardware. Conserva los compromisos entre tamaño, pérdida por dominio y recursos medidos. Selecciona con los paneles de búsqueda y valida el resultado con textos independientes.
- **Evidence** For a routed model, `c2si bits --domain-alloc candidates` emits the distinct baseline and per-domain plans at one byte cap (up to six). The CLI pools identical width vectors and records their proposing domains. Each nested `plan` works with `compile --bits`. The training proxy identifies the allocator’s choice. Score candidates on search rows and reserve the independent full gate for the selected artifact. Each compile report fingerprints the ordered search token IDs and effective readout mask. Plans with different masks of equal cardinality stay separate. Historical reports remain inspectable as unverified. A tiny looped compile with sampled verification produced both digests and was admitted to a matching cohort. In the archive, `--panel-consensus` keeps a contender whenever a matched search panel reverses its aggregate quality ranking for a domain. A dominance decision requires equal or better NLL on every panel and domain, alongside the other objectives. Runtime replicate uncertainty, promotion with measured cost and comparison against sequential search remain open. Compile cap, measured runtime memory, energy, tail latency and build time have distinct meanings. [Report analysis](../../tools/pareto.py) · [Existing host tuner](../../src/lower/tune.c)
- **Implementation and next check** The frontier can use calibrated latency and observed memory for comparable studies. `compile --verification search` stops after search and reserves independent rows for the winner. Real selection and the comparison with sequential search still need matched candidates and a final independent gate. [Frontier](../../tools/pareto.py) · [Gate checks](../../tests/test_gate.c)

<a id="cmp-kernel-ir"></a>

## CMP-KERNEL-IR · Represent target kernel choices in lowering

**Priority** P2 · **Models** supported compositions · **Area** code generation · **Stage** experimental · **Tiny** generated Q4/RMS parity and packed NEON dispatch equivalence · **Real** fixed-weight 4 GiB trial, two short ABBA blocks · **Depends on** [MODEL-ABLATION](models.md#model-ablation), [INK-DECODE](inkling.md#ink-decode)

- **EN** Profile a hot shape before adding a typed kernel plan. Bind shape, tile, layout, accumulation, activation precision and backend. Inspect generated assembly and code size, compare against the existing kernel at fixed weights and check end-to-end speed and parity.
- **IT** Individua una forma costosa e rappresenta tile, layout, accumulo, precisione e backend. Controlla disassemblato e dimensione del codice, poi confronta a pesi fissi parità e prestazioni della richiesta intera.
- **ES-VE** Identifica una forma costosa y representa bloques, disposición, acumulación, precisión y backend. Revisa el ensamblador y el tamaño del código. Compara paridad y tiempo de la solicitud completa con los mismos pesos.
- **Evidence** A runtime-only Inkling relink enabled a same-executable switch. Two ABBA blocks showed a 0.22–0.37% decrease in teacher-forced decode time with identical output checksums. Longer inputs, energy and broader quality remain open. [Fixed-weight runtime comparison](../measurements/evidence.md#retained-inkling-runtime-comparisons) With `MODELC_EMIT_Q4=1`, lowering also emits single-token affine Q4 NEON kernels for up to three supported widths. On M4 the two integer USDOT accumulation chains feed the same floating-point epilogue as the generic path. With identical tiny Inkling weights the two executables matched across 174,000 bytes of logits and the prefill score. Three paired end-to-end decode changes were −0.78%, +0.89% and −1.31% in time per token. This evidence supports exactness and leaves speed unqualified. [Q4 emitter](../../src/lower/quant_emit.h) · [Generated kernel regression](../../tests/test_emit_q4.c) Setting `MODELC_EMIT_RMS=1` during lowering emits width-specialized weighted F32 RMSNorm arithmetic, with one-row and two-row NEON bodies on SME2 targets. The two-row loop shares a scale load. Other targets and unweighted norms use the existing path. Both drivers and the retained Q4 linker now share the typed tile planner. The simple driver emits a single-token weighted RMS kernel that reads its existing FP16 coefficients. On a two-layer tiny Qwen2, generic and emitted paths shared all 108,273,408 payload bytes, produced 3,646,464 identical bytes of logits, and matched decode checksums at batch sizes 1 and 7. Other kernels and cost-driven admission remain open. [Kernel plan](../../src/lower/kernel_plan.h) [Emitter](../../src/lower/norm_emit.h) · [Parity test](../../tests/test_emit_norm.c) Dynamic routing needs a legal fallback. [Driver emission](../../src/lower/general.c) · [Native kernels](../../runtime/tech)
- **Implementation and next check** The lowering option `MODELC_EMIT_NEON_WIDTHS=1` limits dispatch to the discovered affine and table widths and retains a generic path for older schedules. The fixture saved 97,588 bytes of native text with all 540,672 output bytes unchanged. The retained Inkling headers predate the width mask. Broader operator generation and cost-based admission are open. [Disassembly](../measurements/inkling-runtime.md) · [Regression](../../tests/test_neon_dispatch.c)

<a id="cmp-memory-plan"></a>

## CMP-MEMORY-PLAN · Reuse scratch across disjoint buffer lifetimes

**Priority** P2 · **Models** supported compositions · **Area** scratch allocation · **Stage** validation · **Tiny** last-use and alias checks on dense and looped IR · **Real** qualification pending · **Depends on** [CMP-PASS-PIPELINE](compiler.md#cmp-pass-pipeline), [RUN-MEMORY](runtime.md#run-memory)

- **EN** Annotate reads, writes, aliasing and buffer lifetimes. Reuse an aligned range only after its last consumer. Measure actual peak scratch and footprint and compare outputs across loop re-entry, ring wrap, draft rollback and backend synchronization.
- **IT** Annota letture, scritture, alias e durata dei temporanei. Riusa uno spazio allineato dopo l’ultimo lettore. Verifica picco di scratch, footprint e output nei casi di loop, ring KV, rollback e sincronizzazione tra backend.
- **ES-VE** Registra lecturas, escrituras, alias y vida útil de los temporales. Reutiliza un rango alineado después de su último lector. Comprueba el pico de memoria y la salida con bucles, rotación del KV, rollback y sincronización.
- **Evidence** The simple residual-sum driver supports `MODELC_MEMORY_PLAN=1` at lowering. Attention Q, mixed, K and V arrays share storage with FFN gate/up scratch across synchronous calls. Compile-time checks verify the union size. The tiny Qwen2 comparison saved 3,670,016 static bytes at the linked block size with identical logits and benchmark checksums. In the general driver the compiler tracks the last consumer of each temporary row across grouped messages and convolution. On tiny Inkling the four block variants used 3, 4, 4 and 6 slots. A 103-token streamed prompt followed by decode with batch sizes 1 and 7 reduced the measured row pool from 16 to 13 buffers (4,194,304 to 3,407,872 bytes). Logits and checksums matched, as did greedy tokens after rewinding two positions across a wrapped KV ring. Skip-dependent execution keeps the legacy block body. Runtime RSS is a separate measurement. The model weights, RoPE tables and KV retain independent storage. [Lowering](../../src/lower/lower.c) · [Same-payload relink check](../../tests/check_memory_plan.py) KV and persistent carry outlive a single operation. [Runtime memory](runtime.md#run-memory) · [Native runtime](../../runtime/native.c)
- **Implementation and next check** The emitter can place the final mixer output in its input after checking the last reader, exact kernel contract and layout. The plan applies to both dense and looped compositions. Qualify scratch, rollback and output parity together on the selected model. [Lifetime tests](../../tests/test_lower_plan.c)

<a id="cmp-pass-pipeline"></a>

## CMP-PASS-PIPELINE · Make graph rewrites explicit and test their legality

**Priority** P2 · **Models** supported compositions · **Area** composition and lowering · **Stage** validation · **Tiny** shared last-use rules and normalization legality tested · **Real** qualification pending · **Depends on** [MODEL-ABLATION](models.md#model-ablation)

- **EN** Start from a measured existing fusion. Describe matching, dependencies, state effects and legality. Compare before/after on two compositions, including a rejected pattern. Preserve numerical order where required.
- **IT** Parti da una fusione misurata. Esplicita pattern, dipendenze, effetti sullo stato e condizioni di applicazione. Verifica due composizioni e un caso che deve essere rifiutato, preservando l’ordine numerico richiesto.
- **ES-VE** Parte de una fusión medida. Especifica el patrón, las dependencias, los cambios de estado y cuándo se puede aplicar. Compara dos composiciones e incluye un caso que deba rechazarse sin alterar el orden numérico requerido.
- **Evidence** Model import and composition share the parsed checkpoint configuration and one recipe registry. Router renormalization is resolved from the recipe field used by the MoE op. Storage layout still requires a recognized recipe. The original real Inkling schedule contains 48 visits and 36 distinct block/layer pairs. Repeated visits with the same block and stored layer now share immutable binding rows. Each visit retains its own KV, convolution state, control and prefetch position. With `MODELC_COALESCE_READ_NORM=1` a single-query read writes directly to its RMSNorm destination when the old temporary has no remaining consumer. Carry and alias conflicts retain the original graph. The block transformation pass resolves which controller calls can share a dispatch before assigning row lifetimes. Both the unplanned fallback and the static workspace emitter consume that same call sequence. On tiny Inkling the refactor preserved both headers and both packed payloads byte for byte. [Block transformations](../../src/lower/block_plan.c) · [Legality tests](../../tests/test_lower_plan.c) A generic rewrite needs parity and measurable benefit before replacing them. [Compiler pipeline](../en/compiler/pipeline.md) · [Lowering](../../src/lower/general.c)
- **Implementation and next check** The pass coalesces compatible residual queries with their normalizations. Shared last-use planning also reaches the simple and general lowering paths. Check the real emitted program with the same weights, flags and output rows. [Transformation tests](../../tests/test_lower_plan.c)
