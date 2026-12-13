# Roadmap di Checkpoint to Silicon (C2Si)

[English](../../en/roadmap/README.md) · **Italiano** · [Español VE](../../es-VE/roadmap/README.md)

[CMP-CERTIFY](../../roadmap/compiler.md#cmp-certify) · Certificare un modello compilato

[Sfoglia per stato](../../roadmap/status.md) · [Risultati delle misure](../measurements/results.md) · [Tutti gli ID del documento originale, da P0 a P3](../../roadmap/README.md#architectural-review)

C2Si ha compilato per stadi l’eseguibile testuale di Qwen4-35B-A3B e ha verificato una risposta nella TUI. Le misure native brevi coprono prompt da 64 e 256 token. Resta da eseguire il gate indipendente rispetto al riferimento BF16. [Verifica funzionale del 35B](../../measurements/qwen4-standalone.json) · [Misure native](../../measurements/qwen4-native-3g.json)

Misurare di nuovo Qwen3-30B-A3B richiederebbe ripristinare il checkpoint e ricostruire l’eseguibile.

Ogni scheda riporta priorità, dipendenze, criteri di accettazione in italiano e prove. `Tiny` indica le verifiche sui modelli di prova. `Real` indica quelle sul checkpoint alla scala prevista. `Implemented` segnala che il codice c’è. `Complete` chiude il lavoro descritto nella scheda. `Deferred` rimanda le verifiche a una fase successiva. Tempi di build e stime di velocità servono per il confronto.

La vista per stato raggruppa sotto **In attesa delle misure** i ticket per cui è già disponibile il percorso di confronto. Ogni scheda collega il codice alla prova che serve per qualificarlo.

## Prossimi P0 sulla precisione mista

Le prime quattro schede implementano e verificano i formati su modelli piccoli. La quinta compila un candidato Qwen4 da confrontare con l’eseguibile Q4 conservato.

[CMP-PROJECTION-PRECISION](../../roadmap/compiler.md#cmp-projection-precision) → [CMP-TERNARY-FIT](../../roadmap/compiler.md#cmp-ternary-fit) → [CMP-TERNARY-KERNELS](../../roadmap/compiler.md#cmp-ternary-kernels) → [RUN-COMPACT-EXPERTS](../../roadmap/runtime.md#run-compact-experts) → [MODEL-QWEN4-MIXED](../../roadmap/models.md#model-qwen4-mixed)

## Come la revisione cambia l’ordine dei lavori

Il primo esperimento parte da un solo checkpoint già collegato. Separa il prefill su prompt nuovo dal decode greedy, conserva il payload e ripeti gli stessi input a 6 e 8 GiB di memoria del runtime. Il limite di 4 GiB della compilazione riguarda un processo diverso. Una baseline esterna iniziale dà un termine di confronto. La qualità per il rilascio si verifica sui cinque domini riservati.

- **P0 · Attribuire i guadagni** · [MODEL-ABLATION · Confronti a pesi fissi](../../roadmap/models.md#model-ablation)
- **P1 · Assegnare la precisione numerica** · [CMP-DOMAIN-ALLOC · Ripartire i bit per dominio](../../roadmap/compiler.md#cmp-domain-alloc) · [CMP-COST-MODEL · Misurare il costo dei formati](../../roadmap/compiler.md#cmp-cost-model) · [CMP-PARETO · Confrontare i candidati](../../roadmap/compiler.md#cmp-pareto)
- **P1 · Ridurre le attese del decode** · [RUN-EXPERT-LOCALITY · Tracciare le transizioni del router](../../roadmap/runtime.md#run-expert-locality) · [RUN-PERSISTENT-SCHED · Provare worker persistenti](../../roadmap/runtime.md#run-persistent-sched)
- [RUN-PREFETCH-BUDGET · Profondità di prefetch fuori dall’intervallo di memoria tarato](../../roadmap/runtime.md#run-prefetch-budget)
- [RUN-EXPERT-SCHEDULER · Stimare l’attesa evitabile per ogni lettura degli esperti](../../roadmap/runtime.md#run-expert-scheduler)
- **P2 · Intervenire sul calcolo generato** · [CMP-KERNEL-IR · Specializzare i kernel costosi](../../roadmap/compiler.md#cmp-kernel-ir) · [CMP-PASS-PIPELINE · Verificare le fusioni riusabili](../../roadmap/compiler.md#cmp-pass-pipeline) · [CMP-MEMORY-PLAN · Riutilizzare i buffer temporanei](../../roadmap/compiler.md#cmp-memory-plan)
- **P2 · Scegliere lo schedule sotto pressione** · [RUN-ADAPTIVE-PLAN · Scegliere fra schedule precompilati](../../roadmap/runtime.md#run-adaptive-plan)

Il compilatore specializza il driver del forward, le costanti e il layout. Le matrici compresse restano dati nell’eseguibile e nel file degli esperti. Nel confronto storico del modello denso, i 296 MB contro 397 MB riflettono anche formati e configurazioni diversi. Per isolare il vantaggio della generazione del codice servono gli stessi pesi e kernel. A qualità equivalente, dividendo il tempo di build per i secondi risparmiati a richiesta si ottiene il numero di richieste per ammortizzare la compilazione, purché il risparmio sia positivo. [Qwen2.5 / Ollama](../measurements/results.md)

Mantieni fissi split e ID dei token per ogni confronto. Un risultato tiny può motivare un prototipo. Per promuoverlo servono qualità su dati riservati e tempi end-to-end al budget dichiarato. Seguono il contesto lungo, dalla selezione delle pagine alla traccia e poi all’SSD, e le ulteriori composizioni Qwen.

## Inkling 2 Mini

- [Build a 4 GiB](../../roadmap/inkling.md#ink-build) · [Gate nativo](../../roadmap/inkling.md#ink-gate) · [Refit del router](../../roadmap/inkling.md#ink-refit)
- [Kernel di decode e sincronizzazione](../../roadmap/inkling.md#ink-decode) · [Prefetch e slot degli esperti](../../roadmap/inkling.md#ink-prefetch)
- [Pesi DSpark](../../roadmap/inkling.md#ink-mtp-data) · [Validazione DSpark](../../roadmap/inkling.md#ink-mtp)
- [Passaggi del loop e bit degli esperti](../../roadmap/inkling.md#ink-loop) · [Readout inglese e italiano](../../roadmap/inkling.md#ink-vocab)
- [Prefill a freddo, riuso del prefisso e Metal ibrido](../../roadmap/inkling.md#ink-prefill)

## Lavori successivi su esperti e compilazione

- Letture anticipate e permanenza in RAM · [RUN-IO-DEADLINE](../../roadmap/runtime.md#run-io-deadline) · [RUN-LOOP-RETENTION](../../roadmap/runtime.md#run-loop-retention)
- Allocazione dei bit e interazioni degli errori · [CMP-ROBUST-ALLOC](../../roadmap/compiler.md#cmp-robust-alloc) · [CMP-ERROR-PROPAGATION](../../roadmap/compiler.md#cmp-error-propagation)
- Riuso delle build e costi misurati · [CMP-INCREMENTAL-SEARCH](../../roadmap/compiler.md#cmp-incremental-search) · [CMP-CLOSED-LOOP](../../roadmap/compiler.md#cmp-closed-loop)
- Draft e funzionamento prolungato · [CMP-DRAFT](../../roadmap/compiler.md#cmp-draft) · [RUN-IO-ENERGY](../../roadmap/runtime.md#run-io-energy) · [MODEL-SUSTAINED](../../roadmap/models.md#model-sustained)

## Compilatore e validazione

- [Costo della build](../../roadmap/compiler.md#cmp-cost) · [Memoria del compilatore](../../roadmap/compiler.md#cmp-memory)
- [Gate a campione e completo](../../roadmap/compiler.md#cmp-sample) · [Reference a freddo](../../roadmap/compiler.md#cmp-reference)
- [Tuning di KV, SME e bozze](../../roadmap/compiler.md#cmp-tune) · [Cache e file riutilizzabili](../../roadmap/compiler.md#cmp-cache)
- [Sensibilità MoE e calibrazione del loop](../../roadmap/compiler.md#cmp-sens) · [Kernel del compilatore e fattorizzazione a blocchi](../../roadmap/compiler.md#cmp-audit)

## Affidabilità e hardware

- [Attenzione SME con KV circolare](../../roadmap/runtime.md#run-ring) · [Memoria totale del runtime](../../roadmap/runtime.md#run-memory)
- [Fixture e valori di riferimento](../../roadmap/runtime.md#run-tests) · [Avvio silenzioso di serve](../../roadmap/runtime.md#run-log) · [Compatibilità degli strumenti](../../roadmap/runtime.md#run-tools)
- [Pipeline Metal offline](../../roadmap/runtime.md#run-metal) · [Interventi residui su SME](../../roadmap/runtime.md#run-sme) · [Kernel Metal](../../roadmap/runtime.md#run-gpu-kernels) · [Esperto condiviso e letture hyper](../../roadmap/runtime.md#run-metal-branches) · [Pesi per LUTI4 e ANE](../../roadmap/runtime.md#run-format)

## Contesto lungo e modelli successivi

- [Basi di KV e YaRN](../../roadmap/models.md#ctx-base) · [Attenzione selettiva](../../roadmap/models.md#ctx-select) · [Traccia di località](../../roadmap/models.md#ctx-trace) · [P0 · Streaming da SSD](../../roadmap/models.md#ctx-spill)
- [Prefetch KV](../../roadmap/models.md#ctx-prefetch) · [Opzioni per il contesto](../../roadmap/models.md#ctx-options) · [Qualifica del contesto lungo](../../roadmap/models.md#ctx-qualify)
- [Qwen3-30B-A3B](../../roadmap/models.md#model-qwen3) · [Qwen4-35B-A3B generico](../../roadmap/models.md#model-qwen4) · [Funzionalità opzionali MoE e Qwen4](../../roadmap/models.md#model-options) · [Energia e confronto esterno](../../roadmap/models.md#model-compare)
- [MODEL-LOOP-ADAPTER · Adattatori di profondità ricorrente dopo Qwen4 base](../../roadmap/models.md#model-loop-adapter)

Stato e prove si aggiornano nelle [schede condivise](../../roadmap/README.md).

## Leggere una scheda come una domanda verificabile

Prendi la [verifica nativa di Inkling](../../roadmap/inkling.md#ink-gate). La ricerca in C ha dato +5,531% di perplessità sul codice per un preciso candidato. La [tabella dei formati emessi](../../measurements/evidence.md#expert-widths-in-the-linked-inkling-build) identifica che cosa è finito nel file.

Resta da stabilire che cosa predice il binario su testi riservati in prefill e in decode. La risposta va nella scheda della verifica, con checkpoint, impostazioni, righe valutate e scarti misurati. Un kernel più veloce, un file più piccolo e un test tiny che concorda con il riferimento rispondono ciascuno a una domanda diversa. [Come valutare il binario](../measurements/protocol.md)

---

[Indice](../README.md) · [Prima · CLI e chat](../interfaces/cli-and-chat.md)
