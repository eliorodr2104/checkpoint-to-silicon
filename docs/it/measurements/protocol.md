# Come misurare un modello compilato

[English](../../en/measurements/protocol.md) · **Italiano** · [Español VE](../../es-VE/measurements/protocol.md)

[Certificare un modello compilato](certification.md)

Il punteggio del binario peggiora rispetto al checkpoint. La causa sta nei coefficienti salvati, nell’implementazione nativa o nella scelta degli input di prova? I confronti seguenti tengono fissa una parte alla volta, così ogni differenza ha un’interpretazione precisa.

## Le tre esecuzioni a confronto

```mermaid
flowchart TD
    W["Checkpoint pubblicato"] --> R["Riferimento sugli ID fissati"]
    W --> C["Candidato numerico calibrato in C"]
    C --> B["Eseguibile nativo collegato"]
    C --> F["Stesse righe di ricerca: fedeltà nativo/C"]
    B --> F
    R --> Q["Prefill e decode riservati: scarto di qualità"]
    B --> Q
```

## Impostare il confronto

Dichiara l’ipotesi e il riferimento prima di misurare. Per confrontare quantizzazioni fissa il checkpoint, gli input di calibrazione e valutazione, il vocabolario effettivo e un obiettivo di dimensione o qualità. Per confrontare kernel fissa i pesi, le sequenze e il tipo di output.

Tra motori diversi registra anche il formato dei pesi di ciascuno e la qualità sugli stessi token. Annota revisione, macchina, toolchain, opzioni esatte, limite dei thread, carico in background e memoria disponibile. Indica la scala del checkpoint e gli input sintetici.

Usa prove accoppiate con gli stessi prompt, limiti di output e stato delle cache. Registra il riscaldamento a parte. Per tempi ed energia l’ordine A–B–B–A aiuta a compensare la deriva. Accompagna il riepilogo con numero di ripetizioni, unità e dispersione o intervallo. Conserva nel resoconto i tentativi falliti e i carichi che danno risultati sfavorevoli. [Tesi](../thesis/README.md) · [Benchmark del runtime](../../../src/eval/bench.c)

## Misurare qualità e fedeltà dell’implementazione

La log-verosimiglianza negativa media del token successivo (NLL) si misura in nat sugli stessi token obiettivo. La perplessità è `exp(NLL media)`. La variazione relativa è `100 × (exp(NLL_candidato − NLL_riferimento) − 1)`. Il limite ordinario di +5% equivale a circa +0,04879 nat/token.

Riporta ogni lingua e pannello di compito valutati. La KL riassume lo spostamento delle probabilità. Nei pannelli usa i token più probabili del riferimento e una sola categoria per la massa rimanente. L’accordo top-1 conta le posizioni in cui il token più probabile coincide.

| Fase | Riferimento ed esito da registrare |
|---|---|
| Sensibilità | Confronta una modifica locale con il checkpoint su input fissi. Indica matrice, layer o esperti modificati e l’errore osservato. |
| Ricerca in C | Valuta il candidato C quantizzato sui tre pannelli di ricerca. La ricerca MoE usa cinque gruppi (inglese, italiano, codice, matematica e ragionamento), ciascuno con sei righe da 512 token in ognuna delle tre suddivisioni, per 90 righe e 45.990 predizioni. La ricerca contribuisce alla scelta dei formati. |
| Accordo nativo/C | Valuta gli stessi token di ricerca con l’eseguibile dopo il link definitivo. Riporta il massimo scarto assoluto di NLL media fra i gruppi valutati, con soglia 0,025 nat/token. Conserva il risultato C anche in caso di disaccordo. |
| Gate nativo completo | Confronta direttamente l’eseguibile con il checkpoint su testi riservati. Il gate ordinario usa 64 righe per il prefill e 16 per il decode un passo alla volta, da 512 token per gruppo valutato. Riporta i due percorsi separatamente, con scarti appaiati per riga e incertezza. |
| Verifica breve | Indica quali righe sono state valutate, perché il gate completo è rimandato e quali criteri restano aperti. Con un input da 512 token per ciascuno dei cinque gruppi MoE si ottengono 2.555 predizioni per modalità. |

Il gate dipende dallo split dei testi, dalla maschera del vocabolario e dalle impostazioni di prefill e decode. Registra i quattro elementi e conserva il report integrale. Sensibilità e accordo tra C e nativo hanno soglie distinte da quella di qualità rispetto al checkpoint. [Codice della valutazione](../../../src/eval/eval.c) · [Regressione del gate](../../../tests/test_gate.c) · [Verifiche brevi](../../roadmap/compiler.md#cmp-sample)

Per conservare il riferimento del checkpoint originale esegui `c2si gate-teacher MODEL_DIR OUT --gate-rows DIR --memory 4`. Il file conserva gli ID in ordine, la somma delle perdite e il numero di predizioni per ogni riga e le log-probabilità dei 16 token più probabili per ogni dominio valutato. Registra lo SHA-256 insieme all’identità del checkpoint. Conserva il file con i dati di valutazione perché contiene gli ID dei testi riservati. Il comando misura il riferimento originale. Per un candidato compilato con i dati di provenienza del gate, usa `c2si gate --teacher TEACHER_SHA:/percorso/assoluto BINARY --candidate-report REPORT_SHA:/percorso/assoluto`. Sostituisci i due SHA-256 con quelli registrati alla creazione dei file. Il valutatore verifica eseguibile, file dei pesi e maschera dei logit rispetto al report. Poi, per ogni dominio, valuta 64 righe in prefill e le prime 16 in decode un token alla volta. Prepara cloni privati sullo stesso volume APFS del binario. Per i report precedenti serve il gate ordinario con il checkpoint originale.

## Misurare lavoro ed energia per fase

| Carico | Cosa registrare |
|---|---|
| Prefill a freddo | Token di prompt ricevuti, riusati e calcolati da zero, backend e tempo trascorso. Specifica se includi caricamento, mappatura o creazione della pipeline. Dividi i token calcolati da zero per il tempo di prefill. |
| Decode con continuazione imposta | Lunghezza del prompt, continuazione fornita, esecuzione per passo o in blocco e token previsti. `bench` usa una continuazione fornita. |
| Generazione libera | Token di output, tempo dopo il prompt, modalità greedy o parametri di campionamento, condizione di arresto, proposte e accettazione. Una continuazione diversa può cambiare il lavoro e l’instradamento agli esperti. |
| Servizio residente | Sequenza fissa delle richieste, stato del riuso, occupazione delle cache, budget degli slot e del prefisso esperti, byte e round di lettura, tempo di avvio a freddo dove pertinente. |

Misura l’energia nello stesso intervallo del tempo di esecuzione. Riporta joule e mJ/token con il denominatore della fase. Indica se erano disponibili energia del processo (`ri_energy_nj`), energia GPU da IOReport e misure separate di sistema. I canali GPU comprendono l’attività di altri processi sul dispositivo. Distingui le misure solo CPU da CPU più GPU e dalle misure di sistema. [Fasi del runtime](../runtime/decode-and-prefill.md) · [Contatori di memoria ed energia](../hardware/memory-and-energy.md)

## Registrare disco, memoria e tempo di compilazione

Annota i byte del checkpoint, dei pesi principali dopo il lowering, dell’eseguibile, del file esperti e della distribuzione completa. Usa MB/GB decimali per i file e MiB/GiB binari per la memoria.

Per la memoria, indica limite configurato, gruppo di processi, intervallo di campionamento, picchi osservati di RSS e footprint fisico, ed eventuale arresto del guard. Tieni separati KV, residenza degli esperti e memoria di lavoro, quando misurabili. Conta a parte i byte mappati e lo spazio temporaneo su disco. [Contesto e residenza](../runtime/context-and-cache.md)

Confronta compilazioni avviate dallo stesso punto e riporta i tempi disponibili per riferimento, sensibilità, calibrazione, ricerca C, lowering, link, tuning e verifica nativa. Elenca le cache riusate, inclusi i layer e l’eventuale riferimento del gate già presente.

Confronta gli hash dei pesi, i risultati nativi e l’hash dell’eseguibile quando le condizioni di link sono comparabili. Il tempo di una ripresa copre le fasi rimaste nelle condizioni di cache e memoria indicate. [Pipeline del compilatore](../compiler/pipeline.md) · [Protocollo delle cache](../../roadmap/compiler.md#cmp-cache) · [Risultati misurati](results.md)

---

[Indice](../README.md) · [Prima · Memoria ed energia](../hardware/memory-and-energy.md) · [Dopo · Risultati](results.md)
