# Contesto e cache

[English](../../en/runtime/context-and-cache.md) · **Italiano** · [Español VE](../../es-VE/runtime/context-and-cache.md)

Ogni applicazione di attenzione conserva le chiavi e i valori (KV) necessari ai token successivi. La KV posizionale riserva spazio di indirizzamento e rende residenti le pagine man mano che la sequenza cresce. Inkling ha anche buffer circolari FP16 a finestra scorrevole e uno storico separato per le convoluzioni. Le visite successive allo stesso layer condividono i pesi e tengono stato distinto per applicazione. [Crescita della KV](../../../runtime/native.c#L618), [driver Inkling](../../../src/lower/general.c)

## Formati KV

| `MODEL_KV` | Chiavi e valori posizionali |
| --- | --- |
| `0` | Chiavi e valori FP16 |
| `1` / `2` | Righe int8 o E4M3, rispettivamente |
| `3` | Chiavi int8 e valori FP16 |
| `4` | KIVI conserva FP16 e aggiunge chiavi int8 per gruppi per le letture compatibili da `MODEL_KIVI_FROM` |
| `5` | Il formato compatto usa codici delle chiavi per gruppi, valori int8 e spazio di lavoro FP16 per le chiavi recenti |

Il binario elenca i formati supportati nella maschera `kv_formats` di `info`. Per esempio, il bit 5 indica il formato 5. La scelta si applica alla cache posizionale. I buffer di attenzione locale di Inkling usano FP16. Chiudere o riaprire un gruppo quantizzato cambia le posizioni da cui si può ripartire. [Formati e ripristino](../../../runtime/native.c), [cache dell’attenzione](../../../runtime/tech/attention.c)

## Riuso e residenza degli esperti

`serve` può riusare un prefisso comune finché conserva lo stato da cui ripartire. Tiene conto di quali righe sono state sovrascritte e dei confini dei gruppi KV. Le richieste greedy identiche e compatibili possono riusare il confine del prompt già confermato. `MODEL_REUSE=0` permette il confronto con un prefill da zero. [Riuso del prefisso](../../../runtime/native.c), [riavvolgimento della KV](../../../runtime/native.c#L606)

Il MoE ha anche una cache dei pesi degli esperti. Il file laterale mette gli esperti più usati in un prefisso mappato e carica gli altri in slot riutilizzabili. `MODEL_MEMORY` include core, aree di lavoro, KV ed esperti nel budget del processo.

`MODEL_BUDGET` pone un limite al livello degli esperti, tenendo conto degli slot minimi per un token. `METRICS` riporta il riuso, la memoria residente e compressa, gli hit della cache degli esperti e i byte letti. [Livelli di residenza](../../../runtime/native.c#L2419), [stato residente e metriche](../../../runtime/native.c)

Questo esempio invia due richieste greedy identiche allo stesso server con KV FP16. `reused_tokens` indica quanto ha riusato la seconda richiesta.

```sh
printf 'generate 2 4 11 12 13 14\ngenerate 2 4 11 12 13 14\n' |
  MODEL_KV=0 MODEL_PREFILL=neon MODEL_DRAFT=0 "$BIN" serve
```

## Seguire due turni di chat dentro `run_tokens`

Al primo turno il processo riceve una sequenza di ID. `run_tokens` passa a `prefill` l’intero prompt se la storia riutilizzabile è vuota. La KV conserva il risultato delle proiezioni di chiavi e valori per posizione e applicazione. I pesi delle proiezioni rimangono nel modello e possono servire anche ad altri prompt.

Al secondo turno il client ricostruisce la conversazione completa. Il runtime confronta uno per uno gli ID con la storia conservata. Il punto in cui gli ID cominciano a differire dà solo un **limite superiore** al riuso. Per ripartire da quel punto devono essere ancora disponibili le righe della finestra, lo stato della convoluzione e un confine compatibile con il formato KV.

`restart_position` determina una posizione valida e `kv_rewind` aggiorna lo stato della cache. Il runtime chiama infine `prefill(model, ids + reused, prompt - reused, reused)` per elaborare solo il suffisso necessario. La replica esatta di un prompt ha controlli ulteriori. [Confronto degli ID e chiamata a prefill](../../../runtime/native.c#L4030) · [Gestione della KV](../../../runtime/native.c#L606)

Se il secondo turno è molto più rapido, controlla `reused_tokens` prima di attribuire il guadagno a SME o alla quantizzazione dei pesi. Per misurare un prompt nuovo occorrono il conteggio dei token effettivamente elaborati e lo stesso stato di residenza degli esperti. La cache KV può essere vuota mentre gli esperti sono ancora in memoria. [Due richieste dal client](../interfaces/cli-and-chat.md) · [Protocollo sperimentale](../measurements/protocol.md)

---

[Indice](../README.md) · [Prima · Prefill e decode](decode-and-prefill.md) · [Dopo · Unità di esecuzione](../hardware/execution-units.md)
