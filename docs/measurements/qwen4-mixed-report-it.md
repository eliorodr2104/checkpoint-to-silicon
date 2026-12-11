# Qwen4-35B-A3B a precisione mista: report finale

Data: 2026-12-11. Macchina: Apple M4, 16 GB, SSD interno. Compilatore: commit `92daac4`. Build finale: `modelc/data/builds/Qwen4-Mixed-16G`. Numeri e corse grezze: [qwen4-mixed-16g-m4.json](qwen4-mixed-16g-m4.json).

## 1. Esito in una pagina

- Il compilatore ha costruito Qwen4 da BF16 con un piano misto da 16,0 GB per gli esperti. Pacchetto totale 26,3 GB contro circa 30,2 GB del vecchio (-13%).
- Qualità: il gate a cinque domini (en, it, code, math, reasoning; 64 righe di prefill e 16 di decode per dominio) è passato. Il limite è +5% di perplessità per dominio, misurato con il limite superiore statistico (z = 1,645).
- Velocità: guadagno piccolo. Decode +4,6% a 8 GiB, +2,9% a 6 GiB, +2,1% a 3 GiB; prefill +6% a 8 e 6 GiB. Il vantaggio principale è la dimensione, non la velocità.
- Il nuovo prefetch adattivo non aiuta su SSD reale: è più lento di `MODEL_PREFETCH=0` su entrambe le build. Resta spento.
- Il vecchio Qwen (`Qwen4-QSA-KV`, 28 GiB) è stato cancellato dopo la qualifica.

## 2. Cosa c'è nel pacchetto

| | vecchio | nuovo |
|---|---|---|
| pesi (`model`) | 2,30 GB | 2,30 GB |
| esperti (`model.experts`) | 17,27 GB | 14,78 GB (-14,4%) |
| tabella PLE (`model.ple`) | 10,59 GB (INT4) | 9,23 GB (misto, -12,8%) |
| totale | ~30,2 GB | ~26,3 GB |

Piano esperti (10.240 esperti, 256 per 40 layer): 1.040 ternari, 5.859 INT4, 482 INT3, il resto con larghezze miste per proiezione (gate/up/down scelte separatamente). Matrici dense tutte a 4 bit. PLE: `mixed:3.6:4096:3` (INT3 consentito, ternario no, perché non c'era evidenza di qualità su dati reali).

Budget: il budget di `bits` include la parte fissa (con la PLE alla dimensione BF16, circa 42,07 GB) più lo spazio per gli esperti. Piani calcolati: 14,5 / 16,0 / 17,3 GB. KL previsto 0,1359 / 0,1228 / 0,1192; il minimo teorico a 4 bit uniforme è 0,1187. Il piano 16,0 costa circa +0,004 nat sul minimo, il 14,5 circa +0,017. Il KL previsto non è la metrica del gate.

## 3. Qualità contro BF16

Perplessità rispetto a BF16, stima puntuale e limite superiore (limite del gate: 5%).

| dominio | prefill Δ / limite | decode Δ / limite |
|---|---|---|
| en | +1,04% / 1,63% | +1,03% / 2,09% |
| it | +0,27% / 0,81% | +0,41% / 1,59% |
| code | +2,89% / 4,22% | +2,73% / 4,76% |
| math | +1,59% / 2,29% | +2,43% / 3,85% |
| reasoning | -0,19% / 0,15% | +0,33% / 1,08% |

Il margine è sottile su `code` (4,76% su 5%). Per questo non ho scelto il piano da 14,5 GB: il suo costo previsto è circa quattro volte maggiore e potrebbe sforare. Il vecchio Qwen non aveva mai avuto un verdetto contro BF16; questo è il primo per entrambi, quindi non so dire se il vecchio avrebbe passato.

Rapporto con il teacher: BF16 locale, 320 righe, 3.153 s, picco 7,4 GB. Gate sul candidato: 4.172 s, picco 8,3 GB.

## 4. Velocità: vecchio contro nuovo

`serve`, 128 token generati per richiesta, quattro richieste (fredda, stesso prompt a caldo, altri due prompt) più un prompt da 693 token per il prefill. Ordine ABBA, due corse per etichetta, macchina libera, `MODEL_DRAFT=0`. Medie delle richieste 1-3 (a caldo):

| memoria | prefetch | vecchio tok/s | nuovo tok/s | delta |
|---|---|---|---|---|
| 8 GiB | spento | 18,74 | 19,61 | +4,6% |
| 8 GiB | adattivo | 17,56 | 18,79 | +7,0% |
| 6 GiB | spento | 14,14 | 14,55 | +2,9% |
| 3 GiB | spento | 6,62 | 6,76 | +2,1% |

Prefill (693 token): 8 GiB circa 98 contro 105 tok/s; 6 GiB 96 contro 102; 3 GiB 91 contro 91.

Lettura: i pesi sono il 7% più piccoli nel totale esperti, le letture dal disco scendono del 10-18%, ma le miss scendono solo del 6%: la cache tiene più o meno lo stesso numero di esperti. Il decode resta dominato dall'attesa degli esperti (29-44% del tempo a 8 GiB). Con `MODEL_PROFILE=detail` le fasi sono quasi identiche tra le due build (attesa esperti circa 27 ms per token in entrambe).

Il prefetch adattivo con la nuova regola di costo/guadagno legge meno del vecchio (18,7 contro 22,4 GB sulla prima richiesta) ma sfrutta solo il 23% delle letture speculative e resta più lento del prefetch spento. Ipotesi, non verificata: il modello di costo non conta il lavoro che il prefetch aggiunge sul percorso critico.

## 5. Cosa è stato fatto in questa catena

Ticket P0 della catena (dettagli nelle schede di `docs/roadmap/`):

- **CMP-PROJECTION-PRECISION**: l'allocatore sceglie la precisione di gate/up e down per esperto dalle attivazioni instradate (commit `0295298`, `62888e6`); nel piano reale 2.858 esperti hanno larghezze diverse tra le proiezioni (2.351 nella forma v1 e 507 nella v2 del piano).
- **CMP-TERNARY-FIT**: ricerca di sedici quote di scala ternarie (`f248102`).
- **CMP-TERNARY-KERNELS**: misura dei kernel ternari su M4 (NEON, SME, Metal): `a7f6175`, scelta registrata in `ed6789c`. Il ternario a 2 bit residente in DRAM decodifica circa 1,4 volte più veloce del Q4.
- **RUN-COMPACT-EXPERTS**: prefill SME per esperti con larghezze per proiezione e ternari (`3989c83`); la verifica a residenza uguale resta aperta.
- **PLE mista**: precisione per gruppo di righe da errore e tocchi di calibrazione (`1482cae`, `eca027c`); la build reale è con INT3 consentito e ternario non consentito (la distribuzione effettiva per larghezza non è riportata qui).
- **Velocità del compilatore** (necessaria perché la calibrazione completa di `bits` era troppo lenta): scansione DeltaNet parallela e vettorizzata, gather PLE parallelo, righe MoE a batch, cicli n-gram e hyper in parallelo (`e006f2b`, `bae3bc1`, `92daac4`), e ripresa di una misura interrotta da record per layer (`0174ccf`). Il risultato dei test di parità: digest identico a 1, 3 e 10 thread.
- **Runtime**: prefetch adattivo con soglia gain = p - (1-p)c - q (`c46395c`), misurato e risultato non vantaggioso su SSD reale (vedi sezione 4).
- **Misure del modello fatte prima della build** (registrate in `docs/measurements`): disk5 e KV5, prompt lookup e draft 2 (draft 2 spento di default, più lento su prompt reali), thread e QoS, prefill SME (solo 1-6% in runtime perché legato alla lettura), banda SSD (2,38 GB/s a profondità 1, 3,4-3,5 GB/s da profondità 2), picchi LUTI4 in registri.

## 6. Tempi della build

`bits` (calibrazione e sensibilità): 8.567 s con `--memory 12`, picco 7,9 GB. Fit a stadi (embed, 40 layer, head): circa 1,6 h. Export PLE BF16: 4 min. Lowering misto: 478 s. Link: 64 s con contesto QSA 1.048.576, target m4, lingue en,it,code,math,reasoning.

## 7. Cosa non ho verificato

- Un turno nella TUI interattiva sul nuovo build: ho provato solo lo smoke di chat standalone (`frontend/chat/run.py`), che usa lo stesso `session.py`, e `model info` (contesto 1.048.576, 40 layer).
- `tests/check_bits_resume.py`: l'ho fermato dopo 6 minuti, non è un esito. La ripresa non è stata esercitata sul modello reale (la corsa reale è finita senza interruzioni).
- `tests/check_qsa_upgrade.py`, `tests/link.sh`, `check_layer_quant.py` (link, search, compact-ple): non eseguiti. Lo stato della suite `make test` completa è nel messaggio finale in chat.
- Consumo energetico NEON contro SME, `spec_*` oltre i conteggi di prefetch, thread e QoS sotto carico per il nuovo build: non misurati.
- Nessun confronto di qualità per il vecchio build, quindi niente delta di qualità vecchio/nuovo.
- Il gate usa 64+16 righe per dominio: i limiti superiori sono statistici, non garantiscono la qualità su altri testi.

## 8. Dati lasciati sul disco

- `modelc/data/builds/Qwen4-Mixed-16G` (25 GB): la build finale.
- `modelc/data/builds/qwen4-mixed/staged-16p0` (circa 25 GB): `lowered/` (necessario per ricollegare esattamente con un runtime nuovo senza rifare il fit di 1,6 h), piani, `teacher.bin`, `gate.json`, `cohorts`, `layout`, `c2si` congelato. Si può cancellare se non servono ricollegamenti.
- `Inkling-2-Mini-AOT-Scalar-3` (10 GB): non toccato.
- Cancellati: vecchio Qwen4 (28 GiB), PLE BF16 (41 GB), `fit/`, `bf16/`, `frag/`, cartelle scratch.

## 9. Aggiornamento: studio offline su cache e lookahead (2026-12-11)

Dati: 3.802 token di decode greedy su 24 prompt (en, it, codice, matematica, ragionamento), catturati con `MODEL_ROUTE_DUMP`. Strumenti in `tools/route_study`, numeri in [qwen4-expert-lookahead-m4.json](qwen4-expert-lookahead-m4.json).

- Il costo del decode è nelle visite di layer con almeno un esperto freddo: circa 20 a token, ognuna costa almeno 0,83 ms (lettura singola da 1,44 MB, non accorciabile spezzandola in più richieste).
- LRU è già quasi il meglio tra le politiche semplici (LFU con decadimento 0,95 pari, LRU-2 e LRU-3 peggio). Il limite teorico di Belady è circa la metà delle miss, ma richiede di conoscere il futuro.
- Predire gli esperti freddi del layer successivo dal router "stantio": con 2 candidati per layer si copre il 39% degli esperti freddi con precisione 32%; il ridge appreso non fa meglio. Eliminare tutto lo stallo di una visita riesce nel 30% dei casi con 2 letture speculative per layer, che costano circa 110 MB a token di lettura in più. Il prefetch non può quindi dare molto su questa macchina.
- Blocchi di verifica: i token vicini non condividono esperti freddi (miss per token costanti), ma le visite con stallo crescono molto meno di k (20,1 con 1 token, 28,7 con 2, 35,6 con 4). La decodifica speculativa ammortizza quindi la latenza. Stima, non misura: con una testa MTP che accetta il 70% dei token, circa +25-35% di tok/s. Il checkpoint di Qwen4 contiene `mtp.*` (31 tensori, un layer MoE), non ancora usato dal compilatore e dal runtime.
