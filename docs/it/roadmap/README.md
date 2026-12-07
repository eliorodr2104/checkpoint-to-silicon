# Roadmap di Checkpoint to Silicon (C2Si)

[English](../../en/roadmap/README.md) · **Italiano** · [Español VE](../../es-VE/roadmap/README.md)

[Sfoglia per stato](../../roadmap/status.md) · [Risultati delle misure](../measurements/results.md)

Si parte dalla build reale di Inkling 2 Mini e dalle verifiche native. Decode e prefill a freddo vanno misurati separatamente, a memoria e qualità uguali. Per le modifiche al solo runtime si riusano i file di build. Il lavoro successivo riguarda il contesto lungo, Qwen3-30B-A3B e la composizione generica di Qwen4.

Ogni scheda riporta priorità, dipendenze, criteri di accettazione in italiano e prove. `Tiny` indica le verifiche sui modelli di prova. `Real` indica quelle sul checkpoint alla scala prevista. `Implemented` segnala che il codice c’è. `Complete` chiude il lavoro descritto nella scheda. `Deferred` rimanda le verifiche a una fase successiva. Tempi di build e stime di velocità servono per il confronto.

## Inkling 2 Mini

- [Build a 4 GiB](../../roadmap/inkling.md#ink-build) · [Gate nativo](../../roadmap/inkling.md#ink-gate) · [Refit del router](../../roadmap/inkling.md#ink-refit)
- [Kernel di decode e sincronizzazione](../../roadmap/inkling.md#ink-decode) · [Prefetch e slot degli esperti](../../roadmap/inkling.md#ink-prefetch)
- [Pesi DSpark](../../roadmap/inkling.md#ink-mtp-data) · [Validazione DSpark](../../roadmap/inkling.md#ink-mtp)
- [Passaggi del loop e bit degli esperti](../../roadmap/inkling.md#ink-loop) · [Readout inglese e italiano](../../roadmap/inkling.md#ink-vocab)
- [Prefill a freddo, riuso del prefisso e Metal ibrido](../../roadmap/inkling.md#ink-prefill)

## Compilatore e validazione

- [Costo della build](../../roadmap/compiler.md#cmp-cost) · [Memoria del compilatore](../../roadmap/compiler.md#cmp-memory)
- [Gate a campione e completo](../../roadmap/compiler.md#cmp-sample) · [Reference a freddo](../../roadmap/compiler.md#cmp-reference)
- [Tuning di KV, SME e bozze](../../roadmap/compiler.md#cmp-tune) · [Cache e file riutilizzabili](../../roadmap/compiler.md#cmp-cache)
- [Sensibilità MoE e calibrazione del loop](../../roadmap/compiler.md#cmp-sens) · [Kernel del compilatore e fattorizzazione a blocchi](../../roadmap/compiler.md#cmp-audit)

## Affidabilità e hardware

- [Attenzione SME con KV circolare](../../roadmap/runtime.md#run-ring) · [Memoria totale del runtime](../../roadmap/runtime.md#run-memory)
- [Fixture e valori di riferimento](../../roadmap/runtime.md#run-tests) · [Avvio silenzioso di serve](../../roadmap/runtime.md#run-log) · [Compatibilità degli strumenti](../../roadmap/runtime.md#run-tools)
- [Pipeline Metal offline](../../roadmap/runtime.md#run-metal) · [Interventi residui su SME](../../roadmap/runtime.md#run-sme) · [Kernel Metal](../../roadmap/runtime.md#run-gpu-kernels) · [Pesi per LUTI4 e ANE](../../roadmap/runtime.md#run-format)

## Contesto lungo e modelli successivi

- [Basi di KV e YaRN](../../roadmap/models.md#ctx-base) · [Attenzione selettiva](../../roadmap/models.md#ctx-select) · [Traccia di località](../../roadmap/models.md#ctx-trace) · [Livello su SSD](../../roadmap/models.md#ctx-spill)
- [Prefetch KV](../../roadmap/models.md#ctx-prefetch) · [Opzioni per il contesto](../../roadmap/models.md#ctx-options) · [Qualifica del contesto lungo](../../roadmap/models.md#ctx-qualify)
- [Qwen3-30B-A3B](../../roadmap/models.md#model-qwen3) · [Qwen4-35B-A3B generico](../../roadmap/models.md#model-qwen4) · [Funzionalità opzionali MoE e Qwen4](../../roadmap/models.md#model-options) · [Energia e confronto esterno](../../roadmap/models.md#model-compare)

Stato e prove si aggiornano nelle [schede condivise](../../roadmap/README.md).

## Leggere una scheda come una domanda verificabile

Prendi la [verifica nativa di Inkling](../../roadmap/inkling.md#ink-gate). La ricerca in C ha dato +5,531% di perplessità sul codice per un preciso candidato. La [tabella dei formati emessi](../../measurements/evidence.md#expert-widths-in-the-linked-inkling-build) identifica che cosa è finito nel file.

Resta da stabilire che cosa predice il binario su testi riservati in prefill e in decode. La risposta va nella scheda della verifica, con checkpoint, impostazioni, righe valutate e scarti misurati. Un kernel più veloce, un file più piccolo e un test tiny che concorda con il riferimento rispondono ciascuno a una domanda diversa. [Come valutare il binario](../measurements/protocol.md)

---

[Indice](../README.md) · [Prima · CLI e chat](../interfaces/cli-and-chat.md)
