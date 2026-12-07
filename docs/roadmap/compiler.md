# Compiler and validation

[Roadmap](README.md) · [Status](status.md)

<a id="cmp-cost"></a>

## CMP-COST · Build cost at fixed memory and quality

**Priority** P2b · **Models** compiler and Inkling reference workload · **Area** compiler · **Stage** active · **Tiny** measured · **Real** current phase measurements in progress · **Depends on** [INK-BUILD](inkling.md#ink-build)

- **EN** Compare cold and warm builds with the same model, widths, calibration rows, gate coverage and resource caps. Separate reference, sensitivity, calibration, lower/link, tune and validation costs. Optimize the largest remaining phase and retain reproducible passing results. Historical durations and estimates are comparison points.
- **IT** Confronta build a freddo e a caldo con modello, bit, righe di calibrazione, copertura e limiti uguali. Misura separatamente reference, sensibilità, calibrazione, lower/link, tune e validazione. Ottimizza la fase più costosa e conserva i risultati riproducibili che passano. Tempi storici e stime servono per il confronto.
- **ES-VE** Compara compilaciones en frío y en caliente con el mismo modelo, bits, filas, cobertura y límites. Mide por separado referencia, sensibilidad, calibración, lower/link, tune y validación. Optimiza la fase más costosa y guarda los resultados reproducibles que pasen. Usa los tiempos históricos y las estimaciones como referencia.
- **Evidence** A tiny cold-reference host build took 108.05 s, of which 36.6 s was tuning. With a cached gate reference and fresh sensitivity, calibration and tuning, the integrated tiny run took 89.97 s. The earlier real 10.9 GB host tune alone took 10,794 s. [Tiny host measurements](../measurements/evidence.md#small-fixtures-and-targeted-comparisons) · [Measurement protocol](../en/measurements/protocol.md) · [Compiler stages](../en/compiler/pipeline.md)

<a id="cmp-memory"></a>

## CMP-MEMORY · Bound compilation and release file-backed pages

**Priority** P1 · **Models** compiler and Inkling reference workload · **Area** memory · **Stage** implemented · **Tiny** bounded readout, carry and payload parity verified · **Real** end-to-end cap pending · **Depends on** none

- **EN** Preserve forward batch shape and gate arithmetic. Check that cold reference, cache store/restore, C-candidate scoring, lowering and tuning remain under the aggregate limit, with both RSS and physical footprint recorded.
- **IT** Mantieni la forma dei batch e l’aritmetica del gate. Verifica che reference a freddo, scrittura e ripristino cache, scoring C, lowering e tuning rientrino nel limite aggregato. Registra RSS e footprint fisico.
- **ES-VE** Conserva la forma de los lotes y la aritmética del gate. Verifica que la referencia en frío, la escritura y restauración de caché, la puntuación C, el lowering y el tuning respeten el límite total. Registra tanto RSS como la huella física.
- **Evidence** Tiny matched baseline core and expert blobs under 0.5 GiB. The first real run stopped at 4,000.5 MiB RSS with 458.7 MiB footprint in the same sample. The resumed real C search stayed at or below 1.80 GiB sampled RSS through that phase. File-backed codes have explicit release points. [Constrained-memory measurements](../measurements/evidence.md#compilation-with-constrained-memory) · [Readout guard](../../src/reference/reference.c) · [Packed-score regression](../../tests/test_inkling.c)

<a id="cmp-sample"></a>

## CMP-SAMPLE · Explicit exploratory and full gate modes

**Priority** P2b · **Models** all built text models · **Area** validation · **Stage** planned · **Tiny** existing decode fallback verified · **Real** sampled procedure prepared · **Depends on** [INK-BUILD](inkling.md#ink-build)

- **EN** Let the compiler finish with a tuned binary plus an explicitly sampled report. Select rows before computing their teacher, cache matching rows for the full gate, and report real coverage and full-gate status separately. Compare the two modes on one binary.
- **IT** Fai terminare il compilatore con binario ottimizzato e report esplicitamente a campione. Scegli le righe prima di calcolare il teacher, riusa quelle corrispondenti nel gate completo e riporta separatamente copertura e stato completo. Confronta le modalità sullo stesso binario.
- **ES-VE** Permite que el compilador termine con un binario afinado y un informe que indique el muestreo. Selecciona las filas antes de calcular la referencia, reutiliza las que coincidan en el gate completo e informa por separado la cobertura y el estado de ese gate. Compara los dos modos con el mismo binario.
- **Evidence** Existing decode sampling expands to full rows on mismatch. The exploratory procedure uses one row per panel per mode, or 2,555 predictions per side. The ordinary full gate uses 163,520 prefill and 40,880 decode predictions. [Gate implementation](../../src/eval/eval.c) · [Gate regression](../../tests/test_gate.c) · [Measurement protocol](../en/measurements/protocol.md)

<a id="cmp-reference"></a>

## CMP-REFERENCE · Reuse weights during cold teacher forward

**Priority** P2b · **Models** mapped MoE, starting with Inkling · **Area** reference · **Stage** planned · **Tiny** exact tiled arithmetic verified · **Real** main I/O cost observed · **Depends on** [CMP-MEMORY](#cmp-memory)

- **EN** Measure checkpoint reads, expert widening and forward separately. Try reusing a layer's weights across multiple fixed-shape row batches within the cap. Require the same logits and row scores and compare read bytes and wall time.
- **IT** Misura a parte letture del checkpoint, conversione degli esperti e forward. Prova a riusare i pesi di un layer fra batch della stessa forma entro il limite. Richiedi gli stessi logit e score per riga e confronta byte letti e tempo reale.
- **ES-VE** Mide por separado la lectura del checkpoint, la conversión de expertos y el forward. Prueba reutilizar los pesos de una capa entre lotes de forma fija dentro del límite. Exige los mismos logits y puntajes por fila y compara bytes leídos y tiempo transcurrido.
- **Evidence** The real cold teacher completed 320 gate rows in 5,540.13 s and 90 search rows in 2,067.87 s. Each forward used eight fixed-shape rows. The guard attributed 30.5 GiB of reads between its 170 s and 310 s samples. Warm runs can restore both teacher caches. [Reference forward](../../src/reference/reference.c) · [Teacher cache](../../src/eval/eval.c) · [Real run](inkling.md#ink-build)

<a id="cmp-tune"></a>

## CMP-TUNE · Cold KV, SME and draft verification

**Priority** P2b · **Models** dense and MoE · **Area** tuning · **Stage** implemented · **Tiny** verified · **Real** cold timings and chosen settings pending · **Depends on** [INK-BUILD](inkling.md#ink-build)

- **EN** Separate link, prefill, score, energy and draft-verification wall time. Compare selected settings with the exhaustive choice, keep every candidate that can win, and rerun matched real native prefill and decode. Reuse an exact prefix only when expert residency and rollback are comparable.
- **IT** Misura separatamente link, prefill, score, energia e verifica delle bozze. Confronta le impostazioni con la selezione esaustiva, conserva tutti i candidati che possono vincere e ripeti prefill e decode nativi sul reale. Riusa un prefisso esatto solo con residenza esperti e rollback comparabili.
- **ES-VE** Mide por separado el enlace, prefill, puntaje, energía y verificación de propuestas. Compara la selección con la búsqueda exhaustiva, conserva todos los candidatos que puedan ganar y repite prefill y decode nativos en el modelo real. Reutiliza el prefijo exacto solo cuando la residencia de expertos y la restauración sean comparables.
- **Evidence** SME candidates share a binary, exact score reuse and bounded readout are implemented, and compatible draft trials reuse prefixes. Fixed tiny KV scoring improved 4.0–5.3%. In a separate tiny test the combined cold sweep took 12.05 s before and 12.67 s after. Looped tiny host tuning selected expert `SME_INT16=15`. [Tuner](../../src/lower/tune.c) · [KV/SME reproducer](../../tests/check_kv_tune.py) · [Verification reproducer](../../tests/check_verify.py)

<a id="cmp-cache"></a>

## CMP-CACHE · Reuse calibration, sensitivity, tune and artifacts

**Priority** P2b · **Models** compiler and Inkling reference workload · **Area** compiler · **Stage** implemented · **Tiny** byte parity verified · **Real** partial replay verified · **Depends on** none

- **EN** Reuse teacher panels, unchanged calibrated segments and sensitivity, and qualify tuned settings by runtime, inputs and effective resource limits. Compare payload bytes and gate results after restore, and retain lowering artifacts for direct relink.
- **IT** Riusa pannelli teacher, segmenti calibrati invariati e sensibilità. Valida le impostazioni di tuning rispetto a runtime, input e limiti effettivi. Confronta byte del payload e risultati del gate dopo il ripristino e conserva i file del lowering per il relink diretto.
- **ES-VE** Reutiliza los paneles de referencia, los segmentos calibrados que no hayan cambiado y la sensibilidad. Valida la configuración según el runtime, las entradas y los límites efectivos. Compara los bytes del payload y los resultados del gate tras restaurar la caché y guarda los archivos del lowering para reenlazar directamente.
- **Evidence** One paired tiny test took 127.74 s cold and 39.25 s warm, with identical core, experts and gate scores. The real 4 GiB resume restored both teacher caches and every calibrated segment, with 125.8 s reported for cache reads. Grouped native search and gate reuse keep separate processes for positive approximate expert skipping. [Gate and cache regression](../../tests/test_gate.c) · [Tuning cache test](../../tests/test_tune_cache.c) · [Pipeline](../en/compiler/pipeline.md)

<a id="cmp-sens"></a>

## CMP-SENS · Cheaper MoE sensitivity and loop calibration

**Priority** P2b · **Models** MoE, looped Inkling · **Area** quantization · **Stage** experimental · **Tiny** exact worker scheduling verified · **Real** anchor and scheduling impact pending · **Depends on** [INK-GATE](inkling.md#ink-gate)

- **EN** Compare the optional four-bit-anchor sensitivity and possible cross-layer scheduling at fixed rows and caps. Record exact payload parity for scheduling and all five gate panels for approximations. Retain the full-sensitivity baseline.
- **IT** Confronta sensibilità con ancora opzionale a quattro bit e possibile pianificazione fra layer, a righe e limiti fissi. Registra parità esatta del payload per la pianificazione e i cinque pannelli per le approssimazioni. Conserva la baseline di sensibilità completa.
- **ES-VE** Compara la sensibilidad con ancla opcional de cuatro bits y la posible planificación entre capas con las mismas filas y límites. Registra la igualdad exacta del payload para la planificación y los cinco paneles para las aproximaciones. Conserva la referencia de sensibilidad completa.
- **Evidence** Ordered reductions and independent expert scheduling preserved tiny payload bytes. The real saved sensitivity matched the current input. The optional four-bit anchor estimates some widths from measured points and still needs an end-to-end real comparison. [Sensitivity and packed widths](../../src/analysis/moe.c) · [Calibrator](../../src/quant/calibrate.c) · [Expert tests](../../tests/test_moe_small.c)

<a id="cmp-audit"></a>

## CMP-AUDIT · Exact compiler kernels and tiled factor option

**Priority** P2b · **Models** dense and MoE · **Area** kernels · **Stage** implemented · **Tiny** verified · **Real** optional tiled factorization impact pending · **Depends on** [CMP-COST](#cmp-cost)

- **EN** Preserve exact packed bytes in the audited repair, GPTQ, cache and reference optimizations. Compare optional `MODELC_TILED_CHOLESKY=1` against LAPACK on a model build and require the native gate before making it the default.
- **IT** Preserva i byte dei pesi nelle ottimizzazioni verificate di repair, GPTQ, cache e reference. Confronta l’opzione `MODELC_TILED_CHOLESKY=1` con LAPACK su una build e richiedi il gate nativo prima di cambiare il default.
- **ES-VE** Conserva exactamente los bytes empaquetados en las optimizaciones de reparación, GPTQ, caché y referencia. Compara `MODELC_TILED_CHOLESKY=1` con LAPACK en una compilación y exige el gate nativo antes de cambiar el valor por defecto.
- **Evidence** Transposed repair, parallel products, concurrent experts, calibrated-layer reuse and exact reference exponentials are implemented. At width 4,864 tiled factor preparation took 0.262 s versus 0.374 s with LAPACK. Repeated tiled factors and packed weights matched exactly. [Quantizer](../../src/quant/quant.c) · [Factorization test](../../tests/test_quant.c#L506)
