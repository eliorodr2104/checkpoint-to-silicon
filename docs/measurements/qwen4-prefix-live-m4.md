# Qwen4 su M4 · Prefisso degli strumenti e costo della verifica

18 dicembre 2026. [Registro delle richieste](qwen4-prefix-live-m4.json). Prova su un link separato
con QSA, DFlash2 ternario integrato e testa Q4 condivisa. Tutte le misure usano disk5 e CPU NEON.
Le modalità nuove sono sperimentali. Restano invariati il modello installato, disk5, il riuso
`aligned` sui binari compatibili e la generazione diretta.

## P0 · Un prefisso comune a richieste diverse

Il modello dispone già del checkpoint dell'ultimo prompt. Con `MODEL_REUSE=turn MODEL_TURN_PREFIX=768`
ne conserva uno in più dopo 768 token. Un cambio di domanda può invalidare solo il checkpoint più
recente. Il runtime confronta gli ID, ripristina lo stato ricorrente e mantiene i gruppi KV validi
nel medesimo archivio disk5. L'ultimo gruppo incompleto è incluso nel checkpoint. Quando il prompt
finisce proprio al confine del prefisso, senza logits disponibili si riparte da zero.

Quattro richieste autonome con il medesimo sistema e strumenti condividono 782 ID iniziali.
La prima riempie la cache. La tabella riporta il tempo al primo token sulla prima richiesta,
la media sulle tre successive e il tempo totale medio per richiesta includendo tutte e quattro.
Ogni risposta è limitata a otto ID. Il controllo usa `turn` senza prefisso e non riusa nessun ID.
Le due varianti riusano 768 ID su ciascuna delle tre richieste successive.

| Budget | Modalità | Primo avvio, s | Primo token successivo, s | Totale medio, s | Risposte successive identiche al controllo |
|---|---|---:|---:|---:|---:|
| 6 GiB | Controllo | 17,56 | 15,36 | 19,94 | 3/3 |
| 6 GiB | Prefisso FP32 | 20,92 | 1,85 | 8,52 | 2/3 |
| 6 GiB | Prefisso FP16 | 20,49 | 2,77 | 10,53 | 1/3 |
| 8 GiB | Controllo | 15,16 | 13,14 | 15,39 | 3/3 |
| 8 GiB | Prefisso FP32 | 24,31 | 4,17 | 13,39 | 2/3 |
| 8 GiB | Prefisso FP16 | 26,36 | 3,94 | 19,26 | 1/3 |

Il tempo al primo token per i tre riusi FP32 scende dell'87,93% a 6 GiB e del 68,26% a 8 GiB.
Sul solo prefill delle tre richieste gli esperti richiedono 33,10 → 9,37 GB e 29,47 → 5,81 GB.
Il primo avvio paga il prefill in due parti e il secondo salvataggio. La prima richiesta da 8 GiB
in FP16 ha impiegato 28,04 s per i soli sette passi successivi al primo token durante forte attività
di compressione e swap. Il registro conserva anche quel campione. Questi tempi sono sensibili al
carico della macchina e i gruppi sono piccoli.

`MODEL_TURN_FP16=1` converte gli stati e gli anelli DeltaNet in FP16 solo per la copia dei
checkpoint. PLE, QSA e il gruppo KV mantengono il proprio formato. La dimensione di un checkpoint
passa da 68.812.892 a 35.881.052 byte. I due insieme occupano 137.625.784 o 71.762.104 byte
su file privati senza nome. La memoria temporanea è addebitata per un checkpoint alla volta.
Il ripristino medio richiede 28,57 → 17,46 ms a 6 GiB e 30,88 → 23,85 ms a 8 GiB.

Le sequenze di ID si ripetono per modalità nei due budget. In FP32 cambia la risposta alla domanda
di codice. A 6 GiB una prova aggiuntiva a freddo sullo stesso input con identico taglio a 768 e zero
ID riusati riproduce gli otto ID della variante FP32. Questo isola un effetto del taglio in quel caso.
In FP16 cambiano invece le risposte sulla capitale e sui numeri primi rispetto al controllo. Tutte e
tre le risposte riusate differiscono tra FP16 e FP32. Il confronto riguarda sequenze greedy e non
misura la qualità semantica.

A 3 GiB con 3 MiB di cache KV calda, il controllo `check_prefix` in
[`check_turn_cache.py`](../../tests/check_turn_cache.py) ha superato i casi con QSA spenta e accesa.
Il checkpoint è a 126 ID dentro un gruppo da 128. Dopo 134 ID si cambia la coda, si ripete la
richiesta, si torna a 126 ID e si cambia il prefisso. Il riuso osservato è 0, 126, 134, 0 e 0.
La prova con FP16 controlla dimensioni e posizioni. Con FP32 controlla anche gli ID a parità di
taglio. Un controllo separato in modalità `aligned` con entrambe le opzioni sperimentali impostate
riproduce il riuso atteso di 0, 126 e 0 ID senza creare il secondo checkpoint.

### Replica del prefisso a 6 GiB

Dopo la prima campagna di decode ho ripetuto i quattro casi prima con il prefisso FP32 e poi con il
controllo. Il carico medio di sistema su un minuto osservato al termine delle richieste è compreso
tra 5,22 e 6,49. Il primo avvio richiede 10,07 s con il prefisso e 9,15 s con il controllo. Sulle
tre richieste successive il tempo medio al primo token scende da 9,155 a 1,287 s (−85,94%).
Il tempo totale per richiesta, includendo il primo avvio, scende da 9,978 a 4,168 s. Tutte le
sequenze di ID coincidono con la prima serie della rispettiva modalità. Resta la differenza fra
modalità sul codice. La replica è nel gruppo `repeat` del registro.

## P1 · Verifica con DFlash2

`MODEL_VERIFY_FIXED=2` sposta la scelta del kernel fuori dal ciclo sulle tessere per due righe Q4
e due o tre righe Q2/Q3. Si applica durante le verifiche senza residui, se il formato è compilato.
I prodotti usano le stesse operazioni e lo stesso ordine di accumulo.

`MODEL_VERIFY_MARGINAL=2` con `MODEL_DRAFT_RESIDENCY=3` confronta il tempo per token emesso
del passo diretto e delle profondità disponibili. Usa l'unione stimata dei byte da leggere
in base agli slot correnti, alla curva di calibrazione e agli errori già osservati.
Misura la parte di attesa che resta esposta, il costo del drafter e le accettazioni per posizione.
Il limite separato basato sui soli byte è escluso per evitare di penalizzare due volte le letture.
La CPU resta disponibile a ogni decisione. Le sonde periodiche restano attive.

La tabella confronta le medie di tre prompt nella prima serie di decode. Le letture sono la somma
dei byte logici degli esperti nel decode e le attese sono la parte esposta misurata dal runtime.
`fixed` è il precedente percorso con `MODEL_VERIFY_FIXED=1`. Ogni altra variante DFlash cambia
un solo criterio rispetto a `fixed`. `short` attiva i nuovi kernel. `marginal` usa il precedente
scheduler con `MODEL_VERIFY_MARGINAL=1`. `live` usa il nuovo scheduler con la curva di residenza.

| Budget | Modalità | Decode ms/token | Prefill ms | Totale ms/richiesta | Letture GB | Attesa ms |
|---|---|---:|---:|---:|---:|---:|
| 6 GiB | CPU | 63,19 | 1.561 | 3.015 | 4,409 | 1.263 |
| 6 GiB | fixed | 60,28 | 1.596 | 2.983 | 6,245 | 1.519 |
| 6 GiB | short | 64,36 | 1.604 | 3.085 | 6,245 | 1.473 |
| 6 GiB | marginal | 75,77 | 1.782 | 3.524 | 5,373 | 1.315 |
| 6 GiB | live | 69,46 | 1.642 | 3.240 | 5,411 | 1.322 |
| 8 GiB | CPU | 64,19 | 1.540 | 3.017 | 2,018 | 678 |
| 8 GiB | fixed | 58,76 | 1.654 | 3.006 | 2,936 | 591 |
| 8 GiB | short | 49,12 | 1.283 | 2.414 | 2,936 | 614 |
| 8 GiB | marginal | 69,30 | 1.534 | 3.129 | 2,522 | 659 |
| 8 GiB | live | 57,65 | 1.435 | 2.761 | 2,481 | 593 |

A ogni budget le due varianti a profondità fissa accettano 37 proposte su 64. Il nuovo scheduler
limita la profondità 33 volte su 41 decisioni e accetta 15 proposte su 34. A 6 GiB stima 4,922 GB
di letture a fronte di 5,411 GB effettivi. A 8 GiB stima 2,282 GB contro 2,481 GB. Le stime grezze
senza correzione di residenza erano 20,360 GB e 14,676 GB sugli stessi passi. La somma degli errori
assoluti per passo resta di 2,080 e 1,095 GB. L'errore sul totale nasconde compensazioni.
La curva di calibrazione esisteva già. La novità è il suo impiego nella scelta della profondità in
base al tempo atteso, con un solo confronto fra il costo dei prefissi.

### Replica a ordine inverso

La variante `short` interviene solo nelle verifiche di decode. Nella prima serie a 8 GiB è
migliorato anche il prefill. Per controllare la variabilità ho ripetuto i cinque percorsi a 8 e 6 GiB
invertendo sia l'ordine delle modalità per budget sia quello dei testi. Il gruppo `pair` del registro
riporta la replica. Ogni media di decode combina 69 ID successivi al primo per modalità e per serie.

A 8 GiB il tempo di decode di `short` scende del 23,47% nel primo giro e del 7,32% nella replica
rispetto alla CPU. Nella replica servono 52,13 ms/token contro 56,25 per la CPU e 57,32 per `fixed`.
Nell'insieme dei due giri il tempo medio passa da 60,22 a 50,62 ms/token (−15,93%).
Il tempo totale per richiesta scende da 2,961 a 2,520 s. I byte logici degli esperti in decode
aumentano del 45,25% rispetto alla CPU. `short` e `fixed` leggono gli stessi byte a parità di serie.

Il risultato cambia per testo. A 8 GiB sul ragionamento `short` rallenta in entrambi i giri (+8,15%
nel complesso). Sul codice il primo giro migliora del 46,90% ma la replica peggiora dell'8,59%.
In inglese il miglioramento è del 15,12% e del 32,82%. Ci sono solo tre testi distinti.
Lo scheduler `live` nella replica a 8 GiB misura 62,38 ms/token contro 58,99 per `marginal`.
Il suo beneficio rispetto allo scheduler precedente non si ripete in questo budget.

A 6 GiB `short` peggiora dell'1,87% rispetto alla CPU nel primo giro e migliora del 7,91% nel
secondo. Con due serie e tre testi la variante migliore in media è quella già esistente, `fixed`.
Il nuovo scheduler `live` perde il vantaggio su `marginal` anche nella replica a 6 GiB,
con 63,97 contro 61,30 ms/token.

| Media delle due serie, ms/token | CPU | fixed | short | marginal | live |
|---|---:|---:|---:|---:|---:|
| 6 GiB | 62,95 | **59,05** | 61,06 | 68,54 | 66,72 |
| 8 GiB | 60,22 | 58,04 | **50,62** | 64,14 | 60,02 |

Le 48 risposte speculative riproducono i 24 ID del rispettivo controllo CPU per tutti i casi
(1.152 ID confrontati). Nessuna verifica è stata rifiutata. I digest sono calcolati sulle sequenze
complete. Le sei richieste di ogni combinazione modalità/budget ripetono tre testi. La prova
confronta il runtime sullo stesso pacchetto, senza dimostrare un vantaggio sul modello installato
privo del drafter. Non è stato misurato il consumo energetico. Il carico variabile e il traffico
di lettura aggiuntivo suggeriscono di lasciare tutte le opzioni sperimentali spente di default.

## Protocollo di riproduzione

Usare la [procedura B](qwen4-draft-head-m4.md#riproduzione) sullo staging `qwen4-mixed/staged-16p0`
con il compilatore e il runtime aggiornati. Il profilo di residenza e vocabolario proviene da
cinque catture delle righe 1, 33, 65, 97 e 129 di calibrazione. Ogni cattura usa 144 ID, `bench 128`,
sei thread, 8 GiB, disk5, NEON, QSA spenta, decadimento zero e nessuna anticipazione. Il registro
contiene gli hash del link e del profilo. L'artefatto usa l'ordine originale degli esperti, il
drafter ternario da 202.019.840 byte incorporato nel modello, la testa Q4 condivisa e il supporto
QSA. Il link è stato verificato in modalità `artifact-binding`. Il controllo CPU usa lo stesso
pacchetto con il drafter spento, quindi include il peso del drafter nella memoria del modello.

- Per entrambe le campagne avviare un nuovo `model serve` per ogni coppia di budget e modalità.
  Usare `MODEL_KV=5`, `MODEL_KV_SPILL` nella directory di prova, `MODEL_MEMORY=6G` oppure `8G`,
  `MODEL_PREFILL=neon MODEL_DECODE=cpu MODEL_QSA=0 MODEL_PREFETCH=0 MODEL_PLE_PREFETCH=0 MODEL_SKIP=0 MODEL_SME_DECODE=0 MODEL_LOCK=0`.
  La richiesta passa da `tools.measurement.transport.Session`. Il tempo al primo token va dall'invio
  alla ricezione del primo ID, senza un avvio di riscaldamento per la prova dei checkpoint.
- Per P0 usare sei thread, `MODEL_DRAFT=0 MODEL_REUSE=turn`. Codificare separatamente i quattro messaggi
  utente con `frontend.chat.session.open_chat` sul modello installato, usando la radice del progetto
  come workspace. Le domande sono «Quanto fa 43 più 51?», «Scrivi una funzione Python che inverta una
  stringa.», «Qual è la capitale della Finlandia?» e «Tell me the next three primes after 23.».
  Gli input misurano 799, 800, 796 e 799 ID. Il percorso del workspace può modificare la codifica.
  A 6 GiB eseguire il controllo, il prefisso FP32 e il prefisso FP16. A 8 GiB usare l'ordine inverso.
  La prova a freddo usa solo il secondo messaggio in un processo nuovo a 6 GiB.
- Per P1 usare `MODEL_THREADS=4 MODEL_SPIN_US=0 MODEL_REUSE=0 MODEL_DELTANET_DIRECT_TOKENS=8 MODEL_EXPERT_READY=1 MODEL_HEAD_GREEDY=1`.
  Per il controllo CPU usare `MODEL_DRAFT=0`. Per DFlash usare `MODEL_DRAFT=2 MODEL_DFLASH=1 MODEL_DFLASH_KV16=1 MODEL_DRAFT_REPAIR=1 MODEL_DFLASH_FAST=1 MODEL_DFLASH_FUSED=1 MODEL_DFLASH_ROWS=16384 MODEL_VERIFY_FIXED=1 MODEL_VERIFY_SHARE=1`.
  Da `tools/route_study/prompts.py` prendere gli indici a base zero 10, 20 e 0 per codice, ragionamento
  e inglese. Dopo un riscaldamento di otto ID e due uscite sul testo 0, inviare 48 ID e chiedere 24 uscite
  per ciascun testo. Per il decode dividere il tempo del runtime per i 23 ID dopo il primo, inclusi
  quelli accettati. A 6 GiB usare nell'ordine `live`, `marginal`, `short`, `fixed` e `cpu`. A 8 GiB
  invertire l'ordine delle modalità. Il registro non contiene le domande tokenizzate o le risposte,
  ma i digest SHA-256 delle liste di ID serializzate con `json.dumps` di Python.
