# Qwen4 su M4 · stima delle letture, scheduler e proiezioni del drafter

Esperimento del 17 dicembre 2026 con M4 e 16 GiB. Il [registro delle misure](qwen4-draft-pipeline-m4.json) conserva i tempi, le letture, le opzioni e le impronte delle sequenze. Il controllo usa il [drafter ternario integrato](qwen4-ternary-cache-m4.md), la cache FP16 e la testa Q4 condivisa. Gli hash del payload, degli esperti e di PLE coincidono con quelli del link precedente. Tutte le nuove opzioni sono disattivate per impostazione predefinita.

## Perché il profilo precedente sovrastimava le letture

Il livello 2 conosce già gli esperti residenti e li esclude dal conto. Rimane un errore nella probabilità assegnata agli altri. Se gli ultimi token di una richiesta hanno riutilizzato gli stessi esperti, buona parte del lavoro successivo può essere coperta dagli slot. Le frequenze medie dell'intero corpus non ricostruiscono questa dipendenza. Il precedente contatore saltava inoltre i sondaggi periodici e usava la profondità desiderata anche in caso di rinuncia alla verifica.

Il profilo v2 usa le stesse cinque catture di calibrazione. In ciascuna traccia di 144 token il calcolo usa 41 posizioni iniziali, da 96 a 136 inclusi. Per ogni strato misura la frequenza totale degli esperti coperti dai precedenti 0, 8, 32 o 96 token. Per ciascuna storia conta gli esperti distinti assenti da quell'insieme che compaiono nelle successive 1–8 righe, normalizzando per top-k. I quattro gruppi di nove float aggiungono 5.760 byte per 40 strati.

A runtime il livello 3 usa il prefisso mappato e gli slot reali per interpolare fra i quattro gruppi. Pesa la domanda prevista con la dimensione media di trasferimento degli esperti mancanti, ponderata per frequenza. Per ogni profondità corregge la previsione con il rapporto fra letture osservate e attese nei passi precedenti della stessa richiesta. Una pseudo-osservazione al costo della previsione corrente attenua la correzione iniziale. La stima del blocco non scende mai sotto quella di un blocco più corto. Il limite sceglie la profondità in funzione dei byte previsti per token emesso e delle accettazioni osservate. Restano i sondaggi periodici. La scelta degli esperti spetta sempre al router del target.

Il nuovo contatore confronta i byte sul passo effettivamente eseguito, inclusi i passi senza proposta e quelli di sondaggio. La stima precedente viene calcolata in parallelo sulle stesse decisioni. Questo confronto misura l'errore di previsione. Il confronto fra esecuzioni separate dei livelli 2 e 3 misura invece il cambiamento della politica. Tutti i byte sono logici e riguardano il decode. Il prefetch è spento. Un miss può essere servito dalla cache del sistema.

## Cosa cambia nel calcolo

- Il kernel ternario specializza il prodotto a 2, 3, 4 e 8 righe. Le proiezioni gate e up riusano anche la stessa quantizzazione delle attivazioni. Il percorso a 8 righe specializza Q8 per la preparazione degli stati.
- La preparazione progressiva esegue le proiezioni della porzione utile del prompt dopo l'ultimo stato intermedio richiesto da DFlash2 in ciascun blocco. Le richieste lunghe conservano solo la finestra finale del drafter.
- La preparazione durante I/O prenota la memoria prima che il layer impegni gli slot. Sul thread principale usa il pool libero per al massimo un blocco di otto righe quando una lettura è ancora pendente. In verifica anticipa al massimo fino al token di partenza già confermato, escludendo le proposte. Completa il resto alla chiamata successiva. Il contatore di tempo include anche il lavoro che termina dopo la lettura.
- Il nuovo scheduler CPU ricontrolla quali esperti sono pronti dopo ogni gruppo. Esegue i nuovi arrivi mentre le letture rimanenti proseguono. L'addizione finale dei contributi conserva l'ordine degli ID. Questo percorso si applica anche alla verifica di più righe ed è indipendente dallo [scheduler delle letture anticipate](../roadmap/runtime.md#run-expert-scheduler).

## Protocollo

Ho rigenerato le cinque tracce della [procedura precedente](qwen4-ternary-cache-m4.md#riproduzione) con il pacchetto di base. Tutte coincidono byte per byte. Il comando senza `--residency` riproduce il profilo v1. Per il nuovo link ho usato il seguente comando e passato il digest del risultato a `--draft-routes SHA256:/percorso/assoluto/v2.json`.

```sh
python3 -B tools/draft_routes.py --residency "$STG/lowered" "$W"/cal{1,33,65,97,129}.{ids,bin} > "$W/v2.json"
export MODEL_THREADS=10 MODEL_QSA=1 MODEL_PREFETCH=0 MODEL_DRAFT_REPAIR=1
export MODEL_DELTANET_DIRECT_TOKENS=8 MODEL_PREFILL=cpu MODEL_PLE_PREFETCH=0
export MODEL_SME_TOKENS=16 MODEL_SME_DECODE=0 MODEL_REUSE=0 MODEL_LOCK=0
export MODEL_GENERATED_Q4=0 MODEL_DECODE=cpu MODEL_SKIP=0 MODEL_KV=0 MODEL_DFLASH_KV16=1
```

Per ciascun budget, prima 6 e poi 8 GiB, un processo `serve` per configurazione. Il riscaldamento sul prompt 20 con quattro uscite è escluso dai tempi. Seguono i prompt 0, 10 e 20 di `tools/route_study/prompts.py` con 24 uscite ciascuno, 401 token in ingresso complessivi e 69 token di decode dopo i primi token. La colonna tempo totale misura il tempo client dall'invio delle richieste alle metriche finali. I picchi RSS comprendono il riscaldamento. La tabella indica l'ordine delle prove. Le colonne corrispondono a `MODEL_DRAFT`, `MODEL_DFLASH_FAST`, `MODEL_DFLASH_PIPELINE`, `MODEL_EXPERT_READY` e `MODEL_DRAFT_RESIDENCY`. Impostare `MODEL_DFLASH=1` solo se la profondità è positiva.

| Braccio | Profondità | Kernel | Preparazione | Pronti prima | Stima |
|---|---:|---:|---:|---:|---:|
| cpu | 0 | 0 | 0 | 0 | 0 |
| base | 2 | 0 | 0 | 0 | 0 |
| fast | 2 | 1 | 0 | 0 | 0 |
| io | 2 | 1 | 2 | 0 | 0 |
| stage | 2 | 1 | 1 | 0 | 0 |
| combo | 2 | 1 | 2 | 1 | 0 |
| ready | 0 | 0 | 0 | 1 | 0 |
| old | 2 | 1 | 0 | 0 | 2 |
| live | 2 | 1 | 0 | 0 | 3 |
| all | 2 | 1 | 2 | 1 | 3 |

## Errore di previsione

Confronto sugli stessi passi del braccio live. L'errore medio è la somma degli scarti assoluti per passo divisa per i passi eseguiti. La stima v1 in questa tabella è quella calcolata in parallelo sulle profondità scelte da v2. Il braccio old prende decisioni proprie e ha letture diverse.

| GiB | Passi | Stima v1 GiB | Stima v2 GiB | Letti GiB | Errore v1 MiB | Errore v2 MiB | Riduzione |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 | 59 | 18,15 | 4,43 | 5,12 | 226,17 | 31,70 | 86,0% |
| 8 | 59 | 12,99 | 1,89 | 1,98 | 190,99 | 15,67 | 91,8% |

L'errore residuo include il cambio di argomento, gli esperti che entrano ed escono dagli slot e i token ipotetici che divergono dalle tracce. A 6 GiB sul solo ragionamento il profilo prevede circa 1.578 MiB su 2.166 MiB effettivi. Il profilo resta sperimentale.

## Misure sul modello completo

La colonna attesa riporta il tempo del thread principale per token di decode. I tempi totali includono il prefill. Gli ID coincidono per prompt fra tutti i bracci e i due budget.

| GiB | Braccio | Accettati / proposti | Letture GiB | Attesa ms/token | Prefill tok/s | Decode tok/s | Primo token mediano ms | Totale s |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 6 | cpu | – | 4,62 | 24,65 | 53,75 | 14,15 | 2554 | 12,34 |
| 6 | ready | – | 4,62 | 26,67 | 58,83 | 16,11 | 2299 | 11,10 |
| 6 | base | 36 / 69 | 6,95 | 31,98 | 57,59 | 14,82 | 2346 | 11,62 |
| 6 | fast | 36 / 69 | 6,95 | 29,48 | 58,08 | 14,71 | 2312 | 11,60 |
| 6 | io | 36 / 69 | 6,97 | 31,83 | 57,74 | 15,03 | 2344 | 11,54 |
| 6 | stage | 36 / 69 | 6,97 | 31,54 | 57,29 | 15,11 | 2341 | 11,57 |
| 6 | combo | 36 / 69 | 6,97 | 28,19 | 58,31 | 15,36 | 2357 | 11,37 |
| 6 | old | 11 / 20 | 5,34 | 26,31 | 54,56 | 14,26 | 2384 | 12,19 |
| 6 | live | 11 / 17 | 5,12 | 23,01 | 52,38 | 12,96 | 2530 | 12,98 |
| 6 | all | 11 / 17 | 5,12 | 23,35 | 56,27 | 16,19 | 2387 | 11,39 |
| 8 | cpu | – | 1,67 | 5,83 | 35,17 | 7,02 | 3897 | 21,23 |
| 8 | ready | – | 1,67 | 9,54 | 53,24 | 8,21 | 2398 | 15,94 |
| 8 | base | 36 / 69 | 2,80 | 7,98 | 47,04 | 15,11 | 2799 | 13,10 |
| 8 | fast | 36 / 69 | 2,80 | 4,23 | 38,47 | 3,54 | 3363 | 29,93 |
| 8 | io | 36 / 69 | 2,80 | 4,17 | 36,08 | 6,38 | 3584 | 21,94 |
| 8 | stage | 36 / 69 | 2,80 | 4,14 | 28,99 | 6,13 | 4583 | 25,10 |
| 8 | combo | 36 / 69 | 2,80 | 6,07 | 29,70 | 8,66 | 4305 | 21,47 |
| 8 | old | 11 / 20 | 2,04 | 5,70 | 30,00 | 6,60 | 4477 | 23,82 |
| 8 | live | 10 / 17 | 1,98 | 6,61 | 40,14 | 12,25 | 3454 | 15,63 |
| 8 | all | 10 / 17 | 1,98 | 4,04 | 25,81 | 4,47 | 6057 | 31,00 |

Rispetto alla profondità fissa con kernel specializzati, il profilo v2 riduce le letture del 26% a 6 GiB e del 29% a 8 GiB. La maggior parte del risparmio viene dalla riduzione delle proposte da 69 a 17. Rispetto al livello 2, i byte aggiuntivi risparmiati sono circa il 4% e il 3%. La CPU senza speculazione legge meno di tutte le varianti con drafter.

## Dove si spende il tempo del drafter

Somme in millisecondi, stesse proposte e accettazioni per questi bracci. Le prime tre colonne temporali sono sottoinsiemi del tempo di proposta. La prima include la preparazione residua della cache. La testa include anche il selettore. Il lavoro anticipato è misurato separatamente. La somma dell'ultima colonna comprende anche le porzioni che possono essere state nascoste dalle letture.

| GiB | Braccio | KV in proposta | FFN | Testa | Proposta | Anticipo | Righe prompt anticipate | Lavoro totale |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 6 | base | 62,9 | 98,1 | 102,2 | 311,9 | 0,0 | 0 | 311,9 |
| 6 | fast | 49,2 | 71,1 | 103,3 | 271,3 | 0,0 | 0 | 271,3 |
| 6 | stage | 13,5 | 70,6 | 102,0 | 234,1 | 36,4 | 401 | 270,5 |
| 6 | io | 7,1 | 69,2 | 101,9 | 226,5 | 51,1 | 401 | 277,6 |
| 6 | combo | 7,3 | 70,6 | 103,2 | 230,0 | 50,6 | 401 | 280,6 |
| 8 | base | 67,3 | 124,8 | 179,6 | 428,1 | 0,0 | 0 | 428,1 |
| 8 | fast | 191,7 | 352,3 | 277,7 | 1085,1 | 0,0 | 0 | 1085,1 |
| 8 | stage | 25,7 | 278,7 | 313,8 | 833,1 | 76,0 | 401 | 909,1 |
| 8 | io | 79,7 | 180,0 | 228,3 | 622,8 | 82,4 | 56 | 705,2 |
| 8 | combo | 53,6 | 223,8 | 198,4 | 630,5 | 212,3 | 145 | 842,8 |

A 6 GiB il braccio io lancia 87 gruppi di lavoro mentre la lettura controllata è in corso. In 42 casi questa risulta ancora pendente alla fine del gruppo. A 8 GiB accade in 8 casi su 23. La metrica misura una sovrapposizione possibile, senza attribuire l'intera durata al tempo risparmiato.

La macchina era in uso. Il campione principale confronta una sola esecuzione per configurazione. A 8 GiB i bracci base e fast leggono entrambi circa 2,80 GiB, mentre il decode va da 15,11 a 3,54 tok/s. Cambiano anche la velocità di prefill e il costo della testa di uscita. I tempi isolati non bastano per promuovere un'impostazione di default. Non sono stati misurati consumi energetici o byte fisici sul dispositivo.

## Prompt lungo e prima proposta

A 8 GiB ho riutilizzato i 2.054 token della [prova di superamento della finestra](qwen4-ternary-cache-m4.md#superamento-della-finestra). Un processo nuovo e lo stesso riscaldamento breve per braccio, poi 12 token di uscita. Le tre varianti con DFlash2 hanno accettato 6 proposte su 10 e prodotto gli stessi 12 ID del controllo. La cache si è fermata a 10 MiB. I tempi di preparazione sotto riportati sommano tutte le chiamate della richiesta.

| Braccio | Righe prompt anticipate | Preparazione anticipata ms | KV in proposta ms | Proposte ms | Totale richiesta s |
|---|---:|---:|---:|---:|---:|
| cpu | – | – | – | – | 21,57 |
| fast | 0 | 0 | 312,68 | 740,74 | 30,08 |
| io | 152 | 192,98 | 181,16 | 332,79 | 20,90 |
| stage | 2.048 | 200,19 | 21,95 | 203,20 | 23,12 |

Dopo l'ultimo stato richiesto dal drafter rimangono pochi layer in cui sfruttare le letture. Su questo prompt il lavoro durante le attese anticipa il 7,4% della finestra. La preparazione progressiva ne anticipa il 100%, con il costo che entra nel prefill. Anche il tempo delle FFN varia molto fra i processi. Il minimo di 20,90 s va verificato su altri contesti.

## Scheduler con ordine invertito

Per isolare `MODEL_EXPERT_READY` ho ripetuto il prompt di codice 10 a 24 token senza drafter e senza prefetch. Per ciascun budget l'ordine è cpu, ready, ready, cpu con il riscaldamento precedente. La velocità aggregata divide i 46 token di decode delle due prove per il loro tempo di decode. I tempi totali in tabella sono medie per richiesta.

| GiB | Variante | Decode ms nei due giri | Tok/s | Attesa ms/token | Totale s |
|---:|---|---|---:|---:|---:|
| 6 | cpu | 1377, 1383 | 16,66 | 22,77 | 3,870 |
| 6 | ready | 1311, 1323 | 17,46 | 20,40 | 3,820 |
| 8 | cpu | 1155, 1248 | 19,14 | 6,87 | 3,721 |
| 8 | ready | 1229, 1021 | 20,45 | 7,46 | 3,687 |

Le due modalità leggono entrambe 2,463 GiB complessivi a 6 GiB e 0,913 GiB a 8 GiB. A 6 GiB il decode migliora in entrambe le coppie, con circa il 4,8% di token al secondo in più e il 10,4% di attesa in meno. A 8 GiB la media di velocità sale del 6,8%, ma un giro perde e l'attesa media peggiora. Il tempo completo medio cambia di circa 50 e 34 ms rispettivamente. Il confronto copre un solo prompt e un solo blocco ABBA per budget.

## Kernel isolati

Per separare il calcolo locale dalla variabilità del processo ho caricato i tensori BF16 `layers.0.mlp.gate_proj.weight`, `layers.0.mlp.down_proj.weight` e `fc.weight` dello stesso checkpoint. Ho usato `draft_quantize` prima del cronometro e `g32_product` su un thread con l'ingresso deterministico `((j * 13) % 251 - 125) * 0.01f`. Compilazione Clang con `-O3 -mcpu=apple-m4 -ffp-contract=off`. Dopo due chiamate di riscaldamento per forma, otto cicli specializzato, generico, generico, specializzato. Ogni uscita è stata confrontata byte per byte con quella generica. Le mediane includono la preparazione delle attivazioni ed escludono l'allocazione dei pesi, l'I/O e la verifica del target. I tempi individuali in nanosecondi sono nel registro.

| Matrice | Righe del blocco | Generico ms | Specializzato ms | Riduzione tempo |
|---|---:|---:|---:|---:|
| Gate ternario | 2 | 0,631 | 0,515 | 18,5% |
| Gate ternario | 3 | 0,816 | 0,688 | 15,7% |
| Gate ternario | 4 | 1,008 | 0,864 | 14,2% |
| Gate ternario | 8 | 1,861 | 1,557 | 16,3% |
| Down ternario | 2 | 0,596 | 0,515 | 13,6% |
| Down ternario | 3 | 1,145 | 0,688 | 39,9% |
| Down ternario | 4 | 1,033 | 0,864 | 16,3% |
| Down ternario | 8 | 1,886 | 1,558 | 17,4% |
| Proiezione iniziale Q8 | 8 | 3,177 | 2,358 | 25,8% |

Il dato del down a tre righe è anomalo anche rispetto alle quattro righe generiche. Non lo userei come stima del guadagno medio. Il benchmark isolato non misura il risparmio di preparare una sola volta gli ingressi di gate e up.

## Scelta operativa

Terrei il livello 3 per gli esperimenti sul costo, il kernel specializzato per le prove ternarie e lo scheduler CPU come candidato a 6 GiB. Il vantaggio sulla stima è più consistente di quello sul tempo totale. La prossima verifica utile è condizionare la profondità anche al costo misurato del drafter e della verifica, perché una sola lettura evitata può valere meno di una nuova proiezione della testa. Nei tre prompt a 6 GiB, con kernel specializzati, la testa e il selettore costano 103 ms sui 271 ms del drafter.
