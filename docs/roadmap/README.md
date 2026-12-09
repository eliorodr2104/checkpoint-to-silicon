# Roadmap records

[English index](../en/roadmap/README.md) · [Indice italiano](../it/roadmap/README.md) · [Español VE](../es-VE/roadmap/README.md) · [Browse by status](status.md)

Each item has one stable ID and one metadata line. Update that line and its evidence in the owning file. The language indexes link to the same records, and each record carries acceptance criteria in English, Italian and Venezuelan Spanish.

| File | Scope |
| --- | --- |
| [inkling.md](inkling.md) | Inkling build, quality, decode, prefill and drafting |
| [compiler.md](compiler.md) | Compile memory, cost, cache, quantization and gate strategy |
| [runtime.md](runtime.md) | Reliability, tools, Metal, SME and future hardware paths |
| [models.md](models.md) | Long context, Qwen3/Qwen4, future options and comparison |

`P0` establishes native quality and comparable prefill, decode, memory and energy baselines. `P1` addresses build time, numeric allocation and profiled hot paths. `P2` introduces transformations and hardware policies only after a controlled comparison demonstrates a benefit. `P3` covers long context, further model families and conditional backends. Stages describe the work (`active`, `validation`, `implemented`, `complete`, `planned`, `deferred`, `experimental`, `conditional`). A `validation` record has an executable comparison path and names the outstanding evidence. An `experimental` record can still have open implementation or correctness work. The `Tiny` and `Real` fields tell you which evidence exists. A `complete` artifact or component still has its own scope, such as a verified download.

For new work, add one record to the domain file and link it from each language index. Keep IDs if titles change. Link source, tests and [measurement evidence](../measurements/evidence.md) in the evidence. Run `python3 tools/roadmap.py` from the repository root after changing records and `python3 tools/roadmap.py --check` to verify the view. Record build time with its workload, coverage and memory. Estimates and earlier timings are comparison points.

<span id="architectural-review"></span>

## Architectural review · Corrispondenza con il documento · Mapa de la revisión

The IDs and priorities below follow sections 11 and 12 of *C2Si – Analisi architetturale, ottimizzazione multi-obiettivo e proposta di roadmap*. The title column preserves the original Italian wording. Each linked record carries its current implementation and evidence.

Gli ID e le priorità sono quelli del documento originale. I prototipi di generazione, riuso, buffer e decode sono iniziati insieme alla raccolta della baseline. Apri la scheda per distinguere il codice disponibile dalla qualifica sul checkpoint reale.

Los IDs y las prioridades conservan los del documento original. Los prototipos de generación, reutilización, memoria y decode avanzan junto con la referencia inicial. Cada ficha distingue el código disponible de la validación con el modelo real.

### §12 · Dieci nuove schede · Ten new records · Diez fichas nuevas

| ID | Obiettivo originale | § | Priorità |
| --- | --- | --- | --- |
| [CMP-DOMAIN-ALLOC](compiler.md#cmp-domain-alloc) | Allocazione dei bit con vincoli per singolo dominio | §6.2–6.3 | P1 |
| [CMP-COST-MODEL](compiler.md#cmp-cost-model) | Precisione scelta anche per costo computazionale e I/O | §7–8.1 | P1 |
| [CMP-PARETO](compiler.md#cmp-pareto) | Ricerca congiunta di qualità, memoria, energia e latenza | §5 | P1 |
| [CMP-KERNEL-IR](compiler.md#cmp-kernel-ir) | Specializzazione e generazione di varianti dei kernel | §3.1 | P2 |
| [CMP-MEMORY-PLAN](compiler.md#cmp-memory-plan) | Analisi statica della vita dei buffer | §4.3 | P2 |
| [CMP-PASS-PIPELINE](compiler.md#cmp-pass-pipeline) | Fusioni generalizzabili a livello IR | §4.1–4.2 | P2 |
| [RUN-EXPERT-LOCALITY](runtime.md#run-expert-locality) | Cache e prefetch basati sulle transizioni di routing | §8.1–8.3 | P1 |
| [RUN-PERSISTENT-SCHED](runtime.md#run-persistent-sched) | Riduzione delle barriere tra fasi worker | §10.1–10.3 | P1 |
| [RUN-ADAPTIVE-PLAN](runtime.md#run-adaptive-plan) | Selezione dinamica tra schedule precompilati | §5.3, §9 | P2 |
| [MODEL-ABLATION](models.md#model-ablation) | Isolare il beneficio di ciascuna trasformazione | §2, §12.2 | P0/P1 |

### §11 · P0–P3

| Priorità | Lavoro indicato nel documento | Schede |
| --- | --- | --- |
| P0 | Build riproducibile e controllo nativo sui cinque domini | [INK-BUILD](inkling.md#ink-build) · [INK-GATE](inkling.md#ink-gate) |
| P0 | Baseline esterna anticipata e confronto dopo la qualifica | [MODEL-COMPARE](models.md#model-compare) |
| P0 | Decode, prefetch e memoria reale a 6/8 GiB | [INK-DECODE](inkling.md#ink-decode) · [INK-PREFETCH](inkling.md#ink-prefetch) · [RUN-MEMORY](runtime.md#run-memory) |
| P0/P1 | Isolamento delle trasformazioni a parità di pesi o budget (§12.2) | [MODEL-ABLATION](models.md#model-ablation) |
| P1 | Allocazione e ricerca multi-obiettivo | [CMP-DOMAIN-ALLOC](compiler.md#cmp-domain-alloc) · [CMP-COST-MODEL](compiler.md#cmp-cost-model) · [CMP-PARETO](compiler.md#cmp-pareto) |
| P1 | Passaggi del loop e validazione del drafting DSpark | [INK-LOOP](inkling.md#ink-loop) · [INK-MTP](inkling.md#ink-mtp) |
| P1 | Località degli esperti e scheduling inter-fase | [RUN-EXPERT-LOCALITY](runtime.md#run-expert-locality) · [RUN-PERSISTENT-SCHED](runtime.md#run-persistent-sched) |
| P1 | Costo di build, cache, riferimento e sensibilità | [CMP-COST](compiler.md#cmp-cost) · [CMP-CACHE](compiler.md#cmp-cache) · [CMP-REFERENCE](compiler.md#cmp-reference) · [CMP-SENS](compiler.md#cmp-sens) |
| P2 | Microkernel generati, trasformazioni del grafo e vite dei buffer | [CMP-KERNEL-IR](compiler.md#cmp-kernel-ir) · [CMP-PASS-PIPELINE](compiler.md#cmp-pass-pipeline) · [CMP-MEMORY-PLAN](compiler.md#cmp-memory-plan) |
| P2 | Scelta fra piani precompilati sotto pressione | [RUN-ADAPTIVE-PLAN](runtime.md#run-adaptive-plan) |
| P2 | Estensioni dei backend misurate sul modello; baseline di prefill già in P0 | [RUN-SME](runtime.md#run-sme) · [RUN-GPU-KERNELS](runtime.md#run-gpu-kernels) · [INK-PREFILL](inkling.md#ink-prefill) |
| P3 | Selezione delle pagine, qualità, tracce e prefetch | [CTX-SELECT](models.md#ctx-select) · [CTX-TRACE](models.md#ctx-trace) · [CTX-PREFETCH](models.md#ctx-prefetch) · [CTX-QUALIFY](models.md#ctx-qualify) |
| P3 | Generalizzazione Qwen3, Qwen4 e funzionalità opzionali | [MODEL-QWEN3](models.md#model-qwen3) · [MODEL-QWEN4](models.md#model-qwen4) · [MODEL-OPTIONS](models.md#model-options) |
| P3 | LUTI4 e fattibilità ANE | [RUN-FORMAT](runtime.md#run-format) |

**Current P0.** Test overlapping KV and routed-expert reads on the same SSD at a bounded memory budget. [CTX-SPILL](models.md#ctx-spill)

### Next P0 implementation and model build

[CMP-PROJECTION-PRECISION](compiler.md#cmp-projection-precision) → [CMP-TERNARY-FIT](compiler.md#cmp-ternary-fit) → [CMP-TERNARY-KERNELS](compiler.md#cmp-ternary-kernels) → [RUN-COMPACT-EXPERTS](runtime.md#run-compact-experts) → [MODEL-QWEN4-MIXED](models.md#model-qwen4-mixed)

The final record runs after the compiler and resident-cache work. Its acceptance criteria compare the new build with the retained Q4 executable and independent BF16 scores.

### Follow-up from the Inkling memory measurements

[RUN-PREFETCH-BUDGET](runtime.md#run-prefetch-budget) tracks how to select expert read-ahead when the inference budget falls outside the range measured during compilation. This P1 entry comes from the fixed-weight 4, 6 and 8 GiB comparisons and extends §8.2. [Measurements](../measurements/inkling-runtime.md)

The P1 follow-up uses the generated visit order and runtime read timing to decide which experts to fetch or retain. Its acceptance metric is exposed wait per decode step. [RUN-EXPERT-SCHEDULER](runtime.md#run-expert-scheduler)

### §§12.2–16 · Scope of the experiments

Use the same checkpoint, calibration panels and byte budget to compare numerical plans. For generated code, compare a generic driver and a specialized driver with the same arithmetic, payload and kernels. Vary one kernel, fusion, schedule, residency policy or tuning configuration at a time. External engines require matched tokenizer, workload and quality. The global cost model in §13 combines these measurements. The 30B memory scenario in §15 remains a deployment hypothesis.
