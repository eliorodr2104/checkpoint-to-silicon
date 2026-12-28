# Contesto e cache

[English](../../en/runtime/context-and-cache.md) · **Italiano** · [Español VE](../../es-VE/runtime/context-and-cache.md)

Ogni applicazione di attenzione conserva le chiavi e i valori (KV) necessari ai token successivi. La KV posizionale riserva spazio di indirizzamento e rende residenti le pagine man mano che la sequenza cresce. Inkling ha anche buffer circolari FP16 a finestra scorrevole e uno storico separato per le convoluzioni. Le visite successive allo stesso layer condividono i pesi e tengono stato distinto per applicazione. [Crescita della KV](../../../runtime/native.c#L618), [driver Inkling](../../../src/lower/general.c)

Di norma Qwen4 conserva la KV posizionale in memoria anonima. L’indice sparso seleziona le posizioni passate che l’attenzione consulta. I decoder che lo dichiarano supportano anche la KV compatta su disco.

In Qwen4, l’ID di un token appena accettato e i due ID precedenti determinano 16 righe della tabella n-gram. Gli indirizzi sono disponibili prima del layer 0. Il percorso predefinito legge le righe al layer 1. Nei binari che supportano `MODEL_PLE_PREFETCH=1`, durante il decode di un token si può anticipare un lotto di righe autenticate mentre gira il layer 0. Al consumo il runtime verifica token, posizione, layer e indirizzi. Se necessario, legge le righe su richiesta. Per conoscere con certezza gli esperti serve invece il risultato del router. Per conoscere le pagine KV della cronologia serve il risultato dell’indice sparso sulla query corrente. Ognuna di queste letture ha quindi un margine diverso per nascondere la latenza. [Verifica degli indirizzi e misure delle letture urgenti su M4](../../measurements/evidence.md#which-qwen4-reads-can-start-before-demand)

Nella prova sul Qwen4 35B con 3 GiB, anticipare le righe ha dato 5,21 tok/s contro i 5,43 del percorso su richiesta. Nessuno dei 16 lotti era già pronto al consumo. Il runtime mantiene le letture su richiesta come scelta predefinita. [Confronto a pesi invariati](../../measurements/evidence.md#fixed-weight-qwen4-35b-comparisons-on-m4)

## Contesto su disco con KV compatta

I nuovi eseguibili indicizzati usano per impostazione predefinita l’attenzione causale completa e conservano tutta la cronologia KV. Imposta `MODEL_QSA=1` per attivare la selezione sparsa. In `info`, `qsa_available` indica il supporto del pacchetto, `qsa` la modalità attiva e `qsa_default` il valore predefinito. I vecchi eseguibili indicizzati richiedono un nuovo link per ottenere l’opzione. Fino ad allora l’indice resta attivo. Nei pacchetti DeltaNet indicizzati, entrambe le impostazioni usano per impostazione predefinita la scansione diretta in FP32.

La verifica durante la compilazione segue la modalità del riferimento C. Una build richiesta con `--qsa-context` verifica il decoder nativo con QSA attivo e registra la scelta in `native_qsa_scored`.

Quando un decoder supporta lo spill compatto su disco (`kv_spill_available` con formato 5 e `kv5` tra i formati), `c2si chat` parte con `disk5` se il decoder riprende una chat solo da un checkpoint su disco (`disk5_turn_reuse`), o se la KV5 dell’intero contesto non entra in `MODEL_MEMORY`. Negli altri casi tiene la KV5 in RAM. Per tenerla sempre in RAM avvia con `--no-kv-spill` o scegli un altro formato in KV cache dentro `/experiments`, oppure imposta `MODEL_KV` nella shell. La profondità di draft e il percorso dei pesi esterni non cambiano la scelta della cache. Il runtime apre il file temporaneo solo alla prima scrittura e lo scollega subito, quindi all’uscita non resta nessun file di spill. Per sceglierlo esplicitamente apri `/experiments` e scegli `disk5` nella voce KV cache, oppure avvia `c2si chat --kv-spill`. Puoi passare a `--kv-spill` una directory esistente per scegliere il volume del file temporaneo. Nel runtime `MODEL_KV_SPILL=/percorso/cache` seleziona il formato compatto KV5. Il compilatore identifica gli stati KV posizionali dalle operazioni di attenzione del modello. Ogni visita che possiede una cronologia ha i suoi gruppi, anche quando condivide i pesi con altre visite. Su Inkling vanno su disco i gruppi freddi delle cronologie globali. Le finestre locali FP16 hanno dimensione fissa e restano in RAM, conteggiate nel budget della cache calda. Un modello con sole finestre fisse o stato ricorrente non ha cronologia posizionale da spostare. Il campo `kv_spill_available` in `info` indica se il binario installato offre questa funzione.

Le **chiavi** recenti occupano un buffer circolare FP16 di due gruppi. Al completamento di 128 posizioni, il kernel compatto converte le chiavi del gruppo in INT8 con una scala per canale. I **valori** sono INT8 già all’inserimento, con una scala per riga e testa KV. Per ogni stato di attenzione il runtime salva l’intero gruppo codificato, incluse entrambe le serie di scale. Quando lo rilegge evita una seconda quantizzazione. La maschera sparsa determina quali gruppi deve consultare l’attenzione.

Il buffer e i gruppi caldi crescono fino a **1 GiB** nel budget complessivo impostato con `/ram`. `MODEL_KV_SPILL_RAM` imposta un altro limite, e `c2si chat` lo fa quando la KV dell’intero contesto può superare 1 GiB o il budget. Un prompt breve occupa le pagine necessarie e le strutture di gestione. Alla prima espulsione il runtime scrive il gruppo modificato in un file privato di sessione. Con l’attenzione completa legge i gruppi freddi dello stato successivo mentre calcolano i layer intermedi, ed espelle per primi quelli appena usati, che nel ciclo sugli stati servono per ultimi. Con le maschere sparse di QSA li legge su richiesta e trattiene quelli in uso. Il reset della sessione elimina il file. Anche indice QSA, buffer di lavoro, esperti e altri stati del modello richiedono RAM. Le metriche native `METRICS.kv_spill` riportano i byte caldi, i trasferimenti e il tempo in cui le scansioni di attenzione completa hanno atteso il read-ahead (`wait_ms`, escluse le letture sincrone su richiesta; [misure](../../measurements/qwen4-disk5-scan-m4.md)). `/context` imposta separatamente il limite di token della conversazione.

Nel decoder Qwen4 35B ogni gruppo occupa 134.144 byte (135.168 con l’allineamento alle pagine del disco) in ciascuno dei dieci stati di attenzione. I buffer FP16 dei dieci stati occupano in totale 2,5 MiB dello stesso budget. Con 1 GiB entrano 792 gruppi completi per tutti gli stati, cioè 101.376 posizioni. Il dato deriva dalle dimensioni compilate. Il contesto utilizzabile e la latenza dipendono anche dall’indice, dagli esperti e dalla memoria disponibile sul Mac. [Implementazione e verifiche](../../roadmap/models.md#ctx-spill)

Nell’Inkling a tre passate le otto cronologie globali e le quaranta finestre locali FP16 richiedono circa 697 MiB di dati KV5 a 32.768 posizioni. Con 1 GiB di cache calda la cronologia può quindi restare interamente in RAM fino al limite di contesto compilato. In queste condizioni è normale osservare zero letture dal disco. La prova tiny usa una quota più piccola per forzare l’espulsione.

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

Sui nuovi binari che dichiarano `disk5_aligned_replay`, la chat con disk5 e draft spenti usa `MODEL_REUSE=aligned`. Conserva un solo checkpoint privato su disco. Può riprendere da un blocco completo del prefill o riusare un prompt identico di un blocco al massimo. Se cambia un token prima del checkpoint, riparte da zero. Con `MODEL_REUSE=turn` può riprendere anche da un confine parziale. Questa modalità è sperimentale perché il diverso raggruppamento dei token può cambiare il risultato. I binari precedenti conservano le impostazioni originali.

Con `MODEL_REUSE=aligned` puoi impostare `MODEL_ALIGNED_PREFIX=N` per salvare un secondo checkpoint FP32 dopo N ID. Nel runtime diretto il secondo checkpoint è opzionale. La chat lo abilita con `auto` anche a draft spenti quando il binario dichiara `disk5_auto_prefix`. Richiede disk5, un prompt di un solo blocco, CPU NEON e scansione diretta di DeltaNet. Su una CPU con SME la chat usa il prefill SME, quindi questo checkpoint serve solo se la avvii con `MODEL_PREFILL=neon` e, su una build senza QSA, dove lo scan diretto è spento per default, `MODEL_DELTANET_DIRECT_TOKENS` pari alla dimensione del blocco, 1024 su un modello MoE e 256 sugli altri. Conviene solo se ogni turno aggiunge poche decine di ID. Servono almeno due ID per parte. Il prefisso deve contenere tutti i gruppi di chiavi che il prefill completo leggerebbe quantizzati fin dal primo token. Se cambia questo confine o un ID del prefisso, la copia precedente viene scartata. Il primo prefill può richiedere più tempo. Con `MODEL_DUMP_LOGITS` attivo il runtime ricalcola la coda anche se si ripete lo stesso input.

Con DFlash incorporato, la chat offre `/draft dflash2` sui binari con `disk5_dflash_replay`. Il percorso è sperimentale e richiede disk5. La chat usa `MODEL_REUSE=aligned MODEL_ALIGNED_PREFIX=auto` salvo impostazioni esplicite. Il runtime sceglie l'ultimo gruppo KV completo che lascia almeno due token da elaborare. Conserva il taglio precedente se è ancora compatibile. Puoi indicare un numero di token oppure disattivare il secondo checkpoint con `MODEL_ALIGNED_PREFIX=0`. Con `MODEL_REUSE=0` si disattiva tutto il riuso.

Con disk5 sui modelli a esperti compatibili, la chat avvia il calcolo sugli esperti già disponibili mentre attende le altre letture (`MODEL_EXPERT_READY=1`). Se scegli DFlash, abilita anche il percorso veloce, la KV del drafter a 16 bit, il recupero del prefisso accettato e il riuso degli esperti nella verifica. Sui modelli a esperti sceglie automaticamente il kernel di verifica. Sui binari con `compact_greedy_q4` la chat greedy calcola il massimo direttamente sulla testa Q4. DFlash può limitare la propria selezione a 16.384 righe quando il link dichiara `draft_shortlist`. Il modello principale verifica sempre l'intero vocabolario. Le impostazioni esplicite hanno la precedenza.

Il target ripristina lo stato ricorrente dal checkpoint. Il drafter riusa nella propria memoria le proiezioni confermate e le attivazioni ancora da proiettare, senza salvare un'altra copia su disco. Le due cache KV restano distinte. `dflash_reused_kv` conta le posizioni del drafter già proiettate. Può essere inferiore a `reused_tokens`. Se il buffer circolare ha superato la sua finestra, entrambi ripartono dal prefill completo. Il riuso parziale di `MODEL_REUSE=turn` rimane escluso con DFlash.

Con `MODEL_REUSE=turn`, `MODEL_TURN_PREFIX=N` salva anche un checkpoint dopo i primi N token quando il prompt è più lungo. Se cambia la richiesta dopo il prefisso comune, il runtime verifica gli ID e riparte dal checkpoint più recente ancora valido. Se il prompt termina esattamente a N e serve il checkpoint del prefisso, ricalcola il prompt perché mancano i logits finali. I due checkpoint condividono gli stessi record KV disk5. `MODEL_TURN_FP16=1` dimezza solo lo spazio occupato da DeltaNet nei checkpoint. Entrambe le opzioni sono spente per impostazione predefinita e possono cambiare gli ID generati. Il primo prompt può richiedere più tempo per il prefill diviso e il salvataggio aggiuntivo.

Il MoE ha anche una cache dei pesi degli esperti. Il file laterale è ordinato per uso nella calibrazione. Un budget inferiore al file va tutto agli slot riutilizzabili, che partono con gli esperti più usati fino a un quarto del budget. Un budget che copre il file lo mappa per intero. `MODEL_MEMORY` include core, aree di lavoro, KV ed esperti nel budget del processo.

`MODEL_BUDGET` pone un limite al livello degli esperti, tenendo conto degli slot minimi per un token. `METRICS` riporta il riuso, la memoria residente e compressa, gli hit della cache degli esperti e i byte letti. [Livelli di residenza](../../../runtime/native.c#L2419), [stato residente e metriche](../../../runtime/native.c)

Un numero di slot misurato in compilazione sul budget corrispondente ha precedenza. Con `MODEL_SLOTS=N` lo scegli a mano, e la parte di budget che resta fuori dagli slot diventa un prefisso mappato fisso ([misure](../../measurements/qwen4-expert-residency-m4.md)). `serve` blocca gli slot in memoria. Se il sistema rifiuta una parte del blocco, intorno a 9,8 GiB su un Mac da 16 GB, lo segnala e rinuncia agli slot non bloccati. Per ordinare un pacchetto già compilato per frequenza, `link-staged --expert-order SHA256:/percorso/assoluto` applica alla copia di lavoro il profilo generato da `tools/draft_routes.py --expert-order FILE`. Il runtime può unire due letture adiacenti con `MODEL_EXPERT_PAIR=1`.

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
