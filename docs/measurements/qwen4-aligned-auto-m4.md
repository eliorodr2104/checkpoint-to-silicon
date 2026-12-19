# Qwen4 su M4 · Parità del prefisso e verifica adattiva

18 dicembre 2026. Seguito del [confronto fra checkpoint e verifiche](qwen4-prefix-live-m4.md).
Il [registro](qwen4-aligned-auto-m4.json) conserva i digest, le metriche e i parametri identificativi
del link. Le prove usano un pacchetto separato, disk5, CPU NEON e generazione greedy. Le tre opzioni
sono sperimentali e disattivate per impostazione predefinita.

## P0 · Prefisso con lo stesso confine di quantizzazione del prefill completo

Il buffer delle chiavi FP16 di disk5 conserva due gruppi da 128 posizioni. Le chiavi più vecchie
vengono lette come codici int8 con scale per canale. Nel prefill completo di 799 ID la soglia
iniziale è 640. Tagliando l'input a 768 ID il primo passaggio usa invece 512. Questa differenza
riguarda le chiavi usate nel calcolo dell'attenzione prima del checkpoint. Salvare lo stato
ricorrente in FP32 da solo non la corregge.

Con `MODEL_REUSE=aligned MODEL_ALIGNED_PREFIX=768` il primo passaggio applica la soglia del prompt
intero. Prima di salvarlo, il runtime verifica che il prefisso contenga già tutte le chiavi dei
gruppi da quantizzare. Dopo il prefisso, ciascun passaggio riprende la normale scelta della soglia.
Al cambio di richiesta il checkpoint è valido solo se coincidono gli ID del prefisso e la soglia.
Si conserva il checkpoint dell'ultimo prompt e si condividono i record KV. Gli stati DeltaNet
restano FP32. Il ritaglio è limitato a un blocco, con almeno due ID per parte e scansione diretta di
DeltaNet. SME, prefill ibrido e tagli incompatibili ricadono sul comportamento precedente.

### Risultati sui prompt con strumenti

Le quattro richieste della prova precedente condividono 782 ID. Il controllo esegue tutto il prefill.
Il primo avvio della variante salva il checkpoint a 768 e le tre richieste seguenti lo riusano.
Sono i tempi osservati in un processo nuovo per configurazione. Il carico del Mac è variato fra le
prove, con attività di compressione e swap. Le percentuali non stimano la velocità su una macchina
a riposo.

| RAM | Primo token iniziale, s | Primo token sui tre riusi, s | Riduzione | Letture degli esperti nei tre prefill, GB | Tempo totale medio sui quattro casi, s |
|---|---:|---:|---:|---:|---:|
| 6 GiB | 10,31 → 13,00 | 10,142 → 1,333 | 86,86% | 33,131 → 9,358 | 11,078 → 4,979 |
| 8 GiB | 13,81 → 19,83 | 15,664 → 1,885 | 87,97% | 29,533 → 5,823 | 18,827 → 8,038 |

A ogni budget i due file prodotti da `MODEL_DUMP_LOGITS` coincidono byte per byte. Ogni file
contiene quattro intestazioni e quattro vettori FP32 da 248.320 valori. Su otto confronti
**1.986.560 logits del prefill e 64 ID di uscita coincidono**. È compreso il caso di codice
che divergeva usando il solo `MODEL_TURN_PREFIX`. I confronti riguardano il vettore all'ultima
posizione di ciascun prompt e gli ID generati. Non coprono i logits di ogni passo del decode
né ogni lunghezza possibile. L'opzione di dump ha un costo comune alle due modalità.


### Replica e media delle due serie

Per la replica (`repeat`) ho eseguito prima 8 GiB e poi 6 GiB invertendo l'ordine di
controllo e variante a entrambi i budget. Nella replica il carico a un minuto è rimasto
fra 5,26 e 8,48. Il primo token con riuso è passato da 9,711 a 1,369 s a 6 GiB e da
12,802 a 0,989 s a 8 GiB. La parità byte per byte si ripete, anche rispetto ai logits
del primo giro. In totale sono stati confrontati 3.973.120 valori FP32 e 128 ID in uscita
su quattro prompt distinti, ripetuti due volte per budget.

| Media dei due giri | TTFT prima richiesta, s | TTFT con riuso, s | Riduzione con riuso | Tempo medio per risposta incluse le prime, s | Riduzione totale | Picco RSS, MiB |
|---|---:|---:|---:|---:|---:|---:|
| 6 GiB | 10,43 → 11,79 | 9,93 → 1,35 | 86,39% | 10,95 → 4,69 | 57,14% | 6.060 → 6.058 |
| 8 GiB | 13,76 → 16,18 | 14,23 → 1,44 | 89,90% | 16,74 → 6,27 | 62,51% | 7.146 → 7.612 |

Il costo medio aggiuntivo della prima richiesta è 1,36 e 2,42 s. In queste sequenze basta
un riuso per recuperarlo. Il percorso ha senso se il chiamante conosce il prefisso stabile e
prevede altre richieste compatibili nella stessa sessione. Il taglio a 768 è un parametro
della prova. Il runtime non lo impone ad altri input. La modalità richiede che il drafter
sia spento. Le riduzioni del prefill e del decode dei due esperimenti non sono cumulabili.

### Controlli del checkpoint

A 3 GiB con 3 MiB riservati allo spill, `check_aligned_prefix` in
[`check_turn_cache.py`](../../tests/check_turn_cache.py) ha confrontato i file dei logits e gli ID
con QSA sia spenta sia accesa. Per 270, 272, 385 e 514 ID e taglio a 256, il riuso è stato
0, 256, 0 e 0. A 385 la soglia è cambiata ed è stato necessario ricalcolare il prefisso.
A 514 la soglia supera il taglio. Con scansione a blocchi di DeltaNet il checkpoint aggiuntivo
è stato escluso. Una sequenza separata con taglio a 62 ha riusato 0, 122, 62, 0 e 0 ID su
un prompt iniziale, una ripetizione, un'estensione, un testo accorciato e una modifica iniziale.
Gli ID di uscita coincidono con il controllo. I test verificano il riuso con le impostazioni
QSA indicate, senza misurare la sparsità su contesti lunghi.

## P1 · Scelta del kernel e P2 · Costo delle proposte

`MODEL_VERIFY_FIXED=auto` confronta lo spazio effettivo del prefisso residente e degli slot
attivi con la dimensione del file degli esperti. Fino a un terzo usa la specializzazione Q4
(`fixed`). Oltre tale soglia comincia con le specializzazioni aggiuntive per intervalli corti
Q2, Q3 e Q4 (`short`). Se l'attesa degli esperti arriva a un terzo del tempo di verifica torna
a `fixed`. Al 25% o meno torna a `short`. I tempi precedenti pesano il 75% a ogni aggiornamento.
I contatori riportano il percorso selezionato per verifica, indipendentemente da quante
matrici abbiano le dimensioni adatte.

`MODEL_DFLASH_AUTO=2` inizia ogni richiesta con due passi CPU. Stima quanto dura un tentativo,
drafter incluso, e quanti token aggiuntivi produce. La misura più recente pesa il 50%.
Per proseguire deve valere `tempo_tentativo / (1 + accettati) <= 0,97 × tempo_CPU`.
Se la stima è sfavorevole può fermarsi dopo due tentativi a vuoto per 16 passi CPU.
Con qualche accettazione attende almeno tre prove e sospende per otto passi.
Alla ripresa azzera la storia delle proposte. La verifica greedy resta invariata.

### Controlli e interferenze

- I test C di `test_draft_policy` e `test_draft_residency` sono passati, compresi il cambio del
  kernel con isteresi e il ritorno alle proposte dopo una pausa. Sono passati `runtime-check`,
  i cinque test di `tests/test_draft_routes.py` e i 42 test di `tests/test_chat_session.py`.
- `python3 -B tests/check_verify_batch.py "$BIN" "$CODE_IDS" --memory 3G --disk-only` è passato
  con il caso 10 da 180 ID. I due scheduler hanno riprodotto gli ID del controllo e azzerato i
  contatori alla nuova richiesta. Il test richiede letture e scritture di disk5.
- Ho interrotto una prima serie a 8 GiB durante una compilazione Swift concorrente.
  Le 23 richieste complete sono nel gruppo `under_load`, separate dai tempi del confronto.
  Le 17 risposte speculative coincidono con la CPU. Per il caso 21 la scelta automatica
  del kernel ha richiesto oltre 66 secondi di decode. Il carico medio a un minuto ha superato
  20 durante la serie, con compressione e swap. L'attesa esplicita per gli esperti non misura
  il costo complessivo della contesa. La sola quota di attesa non permette di riconoscere
  condizioni simili.

### Primo giro dopo la sospensione

Le colonne delle verifiche contano rispettivamente `fixed` e `short` in modalità automatica.
Il carico a un minuto è sceso da circa 8,6 a 5,1. Le letture sono la somma sulle sei risposte.
Ogni risposta ha 24 ID in uscita, di cui 23 nel decode.

| RAM | Percorso | ms/token | Totale medio, ms | Letture decode, GB | Accettati/proposti | Verifiche per kernel | Pause |
|---|---|---:|---:|---:|---:|---:|---:|
| 6 GiB | CPU | 71,52 | 3.293 | 9,966 | — | — | — |
| 6 GiB | fixed | 78,17 | 3.573 | 15,212 | 67/144 | — | — |
| 6 GiB | short | 73,49 | 3.326 | 15,212 | 67/144 | — | — |
| 6 GiB | kernel | 71,80 | 3.313 | 15,212 | 67/144 | 73/0 | — |
| 6 GiB | window | 69,32 | 3.306 | 12,494 | 43/80 | 41/0 | 4 |
| 6 GiB | expected | 69,40 | 3.254 | 12,069 | 30/61 | 31/0 | 7 |
| 8 GiB | CPU | 69,03 | 3.296 | 4,581 | — | — | — |
| 8 GiB | fixed | 69,25 | 3.158 | 7,173 | 67/144 | — | — |
| 8 GiB | short | 65,81 | 3.030 | 7,173 | 67/144 | — | — |
| 8 GiB | kernel | 63,80 | 2.956 | 7,173 | 67/144 | 0/73 | — |
| 8 GiB | window | 63,95 | 2.923 | 6,140 | 48/94 | 5/43 | 3 |
| 8 GiB | expected | 61,86 | 2.936 | 6,005 | 38/72 | 7/30 | 6 |

Le tre varianti senza pause leggono gli stessi byte a parità di budget.
Il selettore ha eseguito lo stesso percorso di `fixed` a 6 GiB e di `short` a 8 GiB.
Attribuire le differenze di tempo fra percorsi identici alla scelta automatica sarebbe
fuorviante. A 8 GiB con le pause attive entrano in gioco entrambi i kernel.

### Replica a ordine inverso e decisione

Ho ripetuto i quattro percorsi principali partendo da 6 GiB, senza cambiare l'ordine dei prompt.
La tabella riporta la replica e la media delle due serie. I byte sono la media delle somme
sui sei prompt. Le accettazioni sommano le due serie. Le durate del primo token e della risposta
sono misurate dal client. Il picco RSS è il massimo delle dodici richieste per riga.

| RAM | Percorso | Replica, ms/token | Media, ms/token | Primo token, ms | Totale medio, ms | Letture decode, GB | Accettati/proposti | RSS, MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 6 GiB | CPU | 72,50 | 72,01 | 1.658 | 3.314 | 9,966 | — | 5.993 |
| 6 GiB | kernel | 72,47 | 72,14 | 1.640 | 3.299 | 15,212 | 134/288 | 5.991 |
| 6 GiB | window | 69,38 | 69,35 | 1.665 | 3.260 | 12,420 | 84/156 | 5.991 |
| 6 GiB | expected | 70,17 | 69,78 | 1.645 | 3.250 | 12,069 | 60/122 | 5.992 |
| 8 GiB | CPU | 65,12 | 67,07 | 1.585 | 3.128 | 4,581 | — | 7.962 |
| 8 GiB | kernel | 127,48 | 95,64 | 1.833 | 4.032 | 7,173 | 134/288 | 7.992 |
| 8 GiB | window | 62,09 | 63,02 | 1.446 | 2.895 | 6,006 | 98/186 | 8.022 |
| 8 GiB | expected | 58,68 | 60,27 | 1.473 | 2.859 | 5,941 | 72/141 | 8.039 |

Le 96 risposte speculative delle serie principali coincidono con la relativa CPU su tutti
i 2.304 ID. I conteggi per kernel in modalità automatica coincidono con il numero di verifiche.
Il picco anomalo di `kernel` a 8 GiB nella replica rimane nella media. I primi quattro casi
misurano 118, 193, 215 e 110 ms/token benché vengano usati gli stessi kernel e letti gli stessi
byte del primo giro. L'attesa esplicita complessiva per gli esperti scende da 1.305 a 1.069 ms.
La causa del rallentamento rimane incerta.

- A 6 GiB `expected` riduce il tempo di decode del 3,09% rispetto alla CPU, con un vantaggio in
  4 casi su 12. Rispetto a `window` usa il 2,83% di byte in meno e impiega lo 0,62% in più
  in decode. Il tempo totale cambia dello 0,30%. Per la sola velocità di decode la finestra
  precedente resta preferibile fra i due scheduler su questa serie.
- A 8 GiB `expected` riduce il tempo di decode del 10,14% rispetto alla CPU e dell'8,59% il
  tempo totale. In decode batte la CPU 7 volte su 12 e `window` 5 volte su 12. Rispetto a
  `window` il risparmio medio è del 4,37% in decode e dell'1,25% sul totale.
- Rispetto alla verifica continua, `expected` riduce le letture del 20,67% a 6 GiB e del
  17,18% a 8 GiB. Rispetto alla CPU resta un costo aggiuntivo del 21,09% e del 29,68%.
  L'attivazione dello scheduler avviene dopo il prefill. Le differenze di tempo al primo
  token tra i due scheduler non dimostrano un effetto sul prefill.

Con sei prompt brevi ripetuti due volte, la dipendenza dal testo e le oscillazioni osservate
non giustificano una modifica dei default. Il prossimo controllo utile è verificare il costo
delle pause su risposte lunghe e il comportamento nei casi in cui il costo medio nasconde
una regressione. Nessuna misura di energia o di letture fisiche dell'SSD.

## Protocollo di riproduzione

Ripartire dal [protocollo del link precedente](qwen4-prefix-live-m4.md#protocollo-di-riproduzione).
Il link per M4 usa Metal ibrido spento, addendum QSA, DFlash2 ternario incorporato da 202.019.840 byte
e testa Q4 condivisa. La calibrazione ha prodotto lo stesso digest per il profilo di residenza e
vocabolario. Anche i digest di payload, esperti e PLE sono identici a quelli della prova precedente.
Il controllo CPU usa lo stesso pacchetto con il drafter spento. Il modello installato è rimasto al
suo posto. Il budget configurato è distinto dall'RSS e dalla dimensione dei file.

Aprire un processo `model serve` per coppia di modalità e budget tramite
`tools.measurement.transport.Session`. Usare `MODEL_MEMORY=6G` oppure `8G`, `MODEL_KV=5`,
`MODEL_KV_SPILL` nella directory di prova e le opzioni comuni seguenti.

```sh
export MODEL_PREFILL=neon MODEL_DECODE=cpu MODEL_QSA=0 MODEL_PREFETCH=0 MODEL_PLE_PREFETCH=0
export MODEL_SKIP=0 MODEL_SME_DECODE=0 MODEL_LOCK=0 MODEL_REUSE=0 MODEL_DRAFT=0
```

- Per P0 usare sei thread, un file nuovo per `MODEL_DUMP_LOGITS`, le stesse quattro richieste
  con strumenti del protocollo precedente e otto uscite. A 6 GiB eseguire prima `aligned`
  con taglio a 768 e poi `cold` con riuso disattivato. A 8 GiB invertire l'ordine. Misurare
  dall'invio alla ricezione del primo ID. Nessun riscaldamento. Il controllo ricalcola il prompt
  a ogni richiesta, senza svuotare la cache dei file del sistema operativo.
- Per P1 e P2 usare `MODEL_THREADS=4 MODEL_SPIN_US=0 MODEL_DELTANET_DIRECT_TOKENS=8 MODEL_EXPERT_READY=1 MODEL_HEAD_GREEDY=1`.
  Usare gli indici a base zero 10, 20, 0, 1, 21, 11 prodotti da `tools/route_study/prompts.py`
  con il tokenizer installato. Sono due casi per categoria. Riscaldare con otto ID del testo 0
  e due uscite. Per ciascun caso inviare 48 ID e chiedere 24 uscite. A 8 GiB eseguire nell'ordine
  `cpu`, `fixed`, `short`, `kernel`, `window` ed `expected`. A 6 GiB invertire l'ordine delle modalità.
  Prima di avviare ciascuna modalità delle due serie di decode attendere un carico a un minuto
  al massimo pari a 9. Il gruppo `draft` contiene la prima serie completa. Per la replica
  `reverse` partire da 6 GiB nell'ordine `cpu`, `kernel`, `window`, `expected`, poi eseguire
  lo stesso confronto in ordine inverso a 8 GiB. La serie parziale `under_load` precede
  l'introduzione del controllo sul carico. Per tutte le varianti speculative aggiungere le
  opzioni seguenti.

```sh
export MODEL_DRAFT=2 MODEL_DFLASH=1 MODEL_DFLASH_KV16=1 MODEL_DRAFT_REPAIR=1
export MODEL_DFLASH_FAST=1 MODEL_DFLASH_FUSED=1 MODEL_DFLASH_ROWS=16384 MODEL_VERIFY_SHARE=1
```

| Modalità | MODEL_VERIFY_FIXED | MODEL_DFLASH_AUTO |
|---|---:|---:|
| fixed | 1 | 0 |
| short | 2 | 0 |
| kernel | auto | 0 |
| window | auto | 1 |
| expected | auto | 2 |

Il tempo di decode è il totale dei sei tempi del runtime diviso per i 138 ID dopo il primo
di ciascuna risposta. La durata totale media include il prefill. Le letture indicano byte
logici richiesti per gli esperti. Il registro conserva SHA-256 degli ID serializzati con
`json.dumps` e, per P0, dei byte FP32. Il campo `load` è il carico medio a un minuto rilevato
a fine richiesta. Il campo `memory_pressure` è quello del runtime.
