# Memoria ed energia

[English](../../en/hardware/memory-and-energy.md) · **Italiano** · [Español VE](../../es-VE/hardware/memory-and-energy.md)

Su Apple Silicon, CPU, GPU e acceleratori condividono il sistema di memoria. Pesi salvati, byte letti per passo, pagine residenti e budget configurato misurano costi diversi. KV e memoria di lavoro crescono con la richiesta. I pesi degli esperti generano anche letture esplicite da file. [Fasi del runtime](../runtime/decode-and-prefill.md) · [Contesto e cache](../runtime/context-and-cache.md)

## Quattro budget in punti diversi della pipeline

| Impostazione | Cosa comprende |
|---|---|
| `--budget` del compilatore | Payload dei pesi in byte. Nei modelli con esperti include pesi principali e file esperti. Il compilatore lo controlla dopo il lowering. Registra a parte i byte dell’eseguibile dopo il link. |
| `--memory` del compilatore | Budget di lavoro in GiB. Calibrazione e valutazione del riferimento possono usare file temporanei mappati. Prima di lanciare i figli nativi, il compilatore sottrae il proprio footprint e riserva spazio per i buffer delle richieste. Il tuning può dividere il resto tra i candidati attivi. |
| `MODEL_MEMORY` del runtime | Budget congiunto per immagine del modello, stato fisso, memoria di lavoro, KV ed esperti. Un numero senza suffisso indica GiB. Con un limite esplicito, il runtime contabilizza le allocazioni attive e può ridurre la residenza degli esperti man mano che cresce la KV. |
| `MODEL_BUDGET` del runtime | Budget degli esperti. Un numero senza suffisso indica byte. Regola il prefisso mappato e gli slot entro la parte disponibile del budget congiunto, se attivo. Il routing richiede comunque un minimo di slot utilizzabili. |

[Controllo del budget dei pesi](../../../src/compile.c) · [Limite dei figli nativi](../../../src/eval/bench.c) · [Contabilità del runtime](../../../runtime/native.c)

## Osservare residenza e letture

`METRICS` restituisce RSS corrente, byte compressi e footprint fisico, picco RSS del processo, capacità KV e valore configurato. La RSS include le pagine di file residenti. Il footprint segue la contabilità dei task di macOS. La run Inkling da 4 GiB ha usato un guard del gruppo su entrambe le misure, perché la politica di memoria del compilatore e le pagine residenti dei processi possono divergere. Riporta metrica, intervallo di campionamento ed eventuale arresto del guard. [Compilazione misurata](../../measurements/evidence.md#compilation-with-constrained-memory) · [Metriche del runtime](../../../runtime/native.c)

Il file degli esperti inizia con un prefisso caldo mappato. Il runtime legge il resto a richiesta con `pread` e `F_NOCACHE` in slot allineati. Registra hit nel prefisso e negli slot, miss, round, byte delle letture esplicite e tempo di lettura separatamente per prefill e decode.

La cache di sistema può ancora soddisfare le richieste. Il contatore di byte misura l’I/O esplicito. Page-in e fault minori hanno contatori separati. `MODEL_PROFILE=1` aggiunge tempi per fase e dati VM del processo. [Archiviazione degli esperti](../compiler/weights/experts.md) · [Tier e profilo](../../../runtime/native.c)

## Confrontare l’energia a parità di lavoro

Il benchmark campiona `ri_energy_nj` del PID d’inferenza ai confini della richiesta. La misura del processo copre attività CPU e SME. Quando richiesto e disponibile, IOReport dà la variazione del contatore dell’intera GPU, con una pausa di assestamento. Riporta i due canali separatamente.

`tools/energy.c` può anche leggere canali di sistema per CPU, GPU, ANE e DRAM. Il lavoro concorrente altera le misure di sistema e alcuni contatori possono aggiornarsi in ritardo. Lo strumento indica la disponibilità e l’aggiornamento dei contatori interessati. [Contabilità del benchmark](../../../src/eval/bench.c) · [Strumento di misura](../../../tools/energy.c)

Per confrontare due esecuzioni usa gli stessi token di input e output, lo stesso riuso e condizioni comparabili di riscaldamento e carico. Annota il backend. I watt medi sono joule divisi per i secondi trascorsi. Il consumo per token divide i joule per i token della fase. La prova decode del compilatore sottrae una richiesta di solo prefill con lo stesso prompt e divide per i passi di decode a continuazione imposta.

Il dato storico di **38,8 mJ/token** per il decode Metal viene dal contatore del processo lato CPU. Confrontalo come misura lato CPU. [Protocollo di misura](../measurements/protocol.md) · [Misure a modello residente](../../measurements/evidence.md#resident-prefill-and-ollama)

## Un confronto misurato

Questo confronto storico di Qwen2.5-0.5B su M4 base include i canali del processo e della GPU riportati. A 512 token il percorso di prefill più veloce ha consumato più energia per token. [Risultati misurati](../measurements/results.md)

| Carico | Percorso | Token/s | mJ/token |
|---|---|---:|---:|
| Decode | NEON | 235 | 56,7 |
| Decode | Metal | 128 | 64,9 |
| Prefill a 512 token | SME | 2.460 | 3,26 |
| Prefill a 512 token | Metal | 3.350 | 4,4–4,9 |

Per una prova di memoria locale, usa in `tokens.txt` una riga fissa in formato `COUNT ID ...` con token sufficienti per entrambe le fasi e controlla `METRICS`. I 2 GiB sono un esempio per binari che vi rientrano.

```sh
MODEL_MEMORY=2G MODEL_PROFILE=1 "$BIN" bench 32 < tokens.txt
```

[Tesi](../thesis/README.md) · [Unità di esecuzione](execution-units.md) · [Registro delle prove](../../measurements/evidence.md)

---

[Indice](../README.md) · [Prima · Assembly e C](assembly-and-c.md) · [Dopo · Protocollo di misura](../measurements/protocol.md)
