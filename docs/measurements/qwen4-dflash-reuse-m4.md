# Qwen4 su M4 · Riuso del prefisso con DFlash2

18 dicembre 2026. Seguito della [prova del prefill allineato e del decode adattivo](qwen4-aligned-auto-m4.md).
Il [registro delle misure](qwen4-dflash-reuse-m4.json) distingue i controlli dalle prove con riuso.

## Risultati e decisione

Su 56 richieste, i 28 casi con DFlash coincidono con la CPU per tutti i **672 ID**
generati. Sono quattro prompt distinti. In ciascuno dei dodici riusi con DFlash il runtime
ha recuperato 768 ID del target e 768 proiezioni del drafter. I contatori per kernel
coincidono con il numero di verifiche. La modalità combinata resta sperimentale.

Le colonne 2–4 indicano la media delle tre richieste dopo il primo salvataggio, oppure
delle stesse tre richieste nei controlli. TTFT è il tempo fino al primo token. La colonna
1–4 include anche l'avvio. Il picco RSS è il massimo osservato, in MiB.

| RAM | Percorso | Giri | TTFT 1, s | TTFT 2–4, s | Decode 2–4, ms/ID | Totale 2–4, s | Totale 1–4, s | Preparazione KV draft 2–4, ms | RSS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 GiB | cold | 2 | 10,94 | 11,00 | 131,94 | 14,029 | 14,013 | — | 6058 |
| 6 GiB | draft | 2 | 11,63 | 11,40 | 136,85 | 14,545 | 14,412 | 124,29 | 6058 |
| 6 GiB | prefix | 2 | 12,45 | 1,37 | 92,60 | 3,495 | 6,448 | — | 6057 |
| 6 GiB | joint | 2 | 15,76 | 1,57 | 95,56 | 3,766 | 7,494 | 10,00 | 6054 |
| 8 GiB | cold | 1 | 13,10 | 12,69 | 162,13 | 16,422 | 16,390 | — | 6799 |
| 8 GiB | draft | 1 | 11,27 | 12,57 | 166,28 | 16,395 | 15,608 | 124,92 | 7620 |
| 8 GiB | prefix | 2 | 15,88 | 1,15 | 77,45 | 2,934 | 6,764 | — | 7751 |
| 8 GiB | joint | 2 | 15,34 | 1,24 | 91,79 | 3,354 | 6,870 | 17,87 | 8016 |

Con il riuso attivo la preparazione delle proiezioni di DFlash si riduce da 124,29 a
10,00 ms a 6 GiB. A 8 GiB, nell'unico giro con entrambi i percorsi DFlash, scende da
124,92 a 27,38 ms. Nella replica con riuso misura 8,36 ms. L'accelerazione del prefill
del target è la parte dominante del guadagno rispetto a un'esecuzione senza cache.

**Aggiungere DFlash al prefisso già attivo aumenta il tempo medio delle richieste 2–4
del 7,74% a 6 GiB e del 14,33% a 8 GiB.** La modalità combinata vince solo tre volte
su sei a ciascun budget. Il risultato cambia con l'ordine delle prove.

| RAM | Giro | Solo prefisso, s | Prefisso con DFlash, s |
|---|---|---:|---:|
| 6 GiB | first | 3,388 | 4,058 |
| 6 GiB | main | 3,603 | 3,474 |
| 8 GiB | main | 2,703 | 3,597 |
| 8 GiB | repeat | 3,165 | 3,111 |

Sommando le letture degli esperti in decode per le richieste 2–4 e mediando i giri,
si passa da 9,554 a 10,432 GB a 6 GiB e da 4,966 a 5,554 GB a 8 GiB aggiungendo DFlash
al prefisso. Il drafter ha ottenuto 46 accettazioni su 66 proposte a 6 GiB e 41 su 60
a 8 GiB. Il risparmio sulla preparazione KV lascia aperto il costo delle verifiche.
Per queste richieste brevi conviene tenere il riuso senza proposte. La prossima prova
utile è confrontare il costo della verifica con quello della CPU dopo il ripristino,
su risposte più lunghe e con più prompt. La prova non misura energia né letture fisiche
e non verifica sul modello reale il superamento della finestra di 2.048 posizioni.

## Cosa viene riusato

Il target salva il checkpoint ricorrente FP32 e conserva i record KV di disk5.
DFlash2 proietta chiavi e valori propri dalle attivazioni confermate del target.
Quando il checkpoint è valido, il drafter conserva in RAM le righe fino alla posizione
ripristinata e ignora tutta la coda successiva. Le attivazioni compresse non ancora proiettate
restano disponibili, anche se la prima richiesta ha prodotto un solo token. La verifica
greedy, le statistiche dello scheduler e i rami speculativi ripartono per ogni richiesta.

Il campo `dflash_reused_kv` misura quante posizioni sono già proiettate. Può essere inferiore
a `reused_tokens`. La modalità non copia la KV del target nel drafter e non salva un altro
file di stato per il drafter. I buffer di lavoro restano contabilizzati nel budget di memoria.
Se un passaggio ha superato la finestra del drafter, anche durante una verifica poi rifiutata,
il runtime rinuncia al riuso per la richiesta successiva. La finestra del drafter provato
è di 2.048 posizioni. Le condizioni del prefill allineato restano in vigore.

La chat espone `/draft dflash2` sui binari con `disk5_dflash_replay` e supporto al percorso
di verifica su disk5. La voce attiva il drafter con profondità due e seleziona
`MODEL_ALIGNED_PREFIX=auto` se non c'è una scelta esplicita. Il taglio coincide con l'ultimo
gruppo completo che lascia almeno due token di coda. Si conserva un taglio precedente se
rimane valido. Per input brevi o senza un prefisso stabile, il salvataggio aggiuntivo può
non ripagarsi. Con `/draft off` il decoder torna alla CPU. Cambiare impostazione riavvia
il processo e perde la cache della sessione precedente.

## Protocollo

Usare un link sperimentale separato con la [stessa calibrazione](qwen4-prefix-live-m4.md#protocollo-di-riproduzione),
DFlash2 ternario incorporato, embedding e testa Q4 condivisi, QSA disponibile e Metal ibrido spento.
Lo SHA-256 del profilo, del payload, degli esperti e di PLE deve coincidere con quello della
prova precedente. Tutti i controlli usano lo stesso pacchetto della rispettiva serie, anche
con il drafter disattivato. La dimensione logica del pacchetto è distinta dall'RSS.

Con `frontend.chat.session.open_chat` e il progetto come workspace, codificare separatamente i
quattro messaggi con strumenti della prova precedente. Verificare i digest degli input da 799,
800, 796 e 799 ID. Il prefisso condiviso è di 782 ID. Avviare un nuovo `model serve` per ogni
coppia di budget e modalità e inviare le quattro richieste nello stesso ordine tramite
`tools.measurement.transport.Session`, senza riscaldamento. Chiedere 24 ID per risposta.

```sh
export MODEL_KV=5 MODEL_KV_SPILL="$WORK" MODEL_MEMORY=6G
export MODEL_PREFILL=neon MODEL_DECODE=cpu MODEL_QSA=0 MODEL_THREADS=4 MODEL_SPIN_US=0
export MODEL_PREFETCH=0 MODEL_PLE_PREFETCH=0 MODEL_SKIP=0 MODEL_SME_DECODE=0
export MODEL_LOCK=0 MODEL_EXPERT_READY=1 MODEL_GENERATED_Q4=0 MODEL_HEAD_GREEDY=1
```

Ripetere anche con `MODEL_MEMORY=8G`. Lasciare la scansione diretta di DeltaNet predefinita
per il link indicizzato. L'impostazione a otto token delle precedenti prove di solo decode
esclude il taglio del prefisso lungo.

| Modalità | Riuso | Draft |
|---|---|---|
| cold | `MODEL_REUSE=0` | `MODEL_DRAFT=0` |
| prefix | `MODEL_REUSE=aligned` con taglio | `MODEL_DRAFT=0` |
| draft | `MODEL_REUSE=0` | DFlash2 |
| joint | `MODEL_REUSE=aligned` con taglio | DFlash2 |

Per entrambe le modalità DFlash2 aggiungere le opzioni seguenti. La misura include queste
ottimizzazioni esplicite. La scelta nella chat da sola non imposta il profilo di quantizzazione,
la lista ridotta di candidati o lo scheduler predittivo.

```sh
export MODEL_DRAFT=2 MODEL_DFLASH=1 MODEL_DFLASH_KV16=1 MODEL_DRAFT_REPAIR=1
export MODEL_DFLASH_FAST=1 MODEL_DFLASH_FUSED=1 MODEL_DFLASH_ROWS=16384
export MODEL_VERIFY_FIXED=auto MODEL_VERIFY_SHARE=1 MODEL_DFLASH_AUTO=2
```

## Controlli funzionali

- `runtime-check`, `test_dflash_cache`, `test_draft_policy`, `test_draft_residency`,
  `python3 -B tests/test_draft_routes.py` (5 test) e `python3 -B tests/test_chat_session.py`
  (43 test) sono passati. La build release della TUI è riuscita. Il test C della cache
  copre la perdita delle righe, la proiezione parziale e il ritorno al prefill completo
  dopo il superamento della finestra.
- `python3 -B tests/check_verify_batch.py "$BIN" "$CODE_IDS" --memory 3G --disk-only` è
  passato usando gli ID del caso 10 di `tools/route_study/prompts.py` e 3 MiB di cache
  calda disk5. A QSA spenta, su cinque richieste il target ha riusato 0, 126, 126, 96 e 0
  posizioni. Le proiezioni riusate dal drafter sono state 0, 0, 126, 96 e 0. Dopo una sola
  uscita erano disponibili le attivazioni, ma la prima proiezione doveva ancora avvenire.
  Gli ID coincidono con la CPU. Per le quattro risposte da otto ID coincidono anche i
  conteggi di proposte, verifiche, rifiuti e accettazioni rispetto a DFlash senza riuso.
- Con QSA attiva, `MODEL_DFLASH_KV16=0 MODEL_DFLASH_PIPELINE=1` e quattro input da 144,
  146, 270 e 272 ID, i tagli automatici sono 128, 128, 256 e 256. Entrambi i modelli
  riusano 0, 128, 0 e 256 posizioni. La terza richiesta riparte da zero perché è cambiata
  la soglia del prefill completo. Il numero di righe proiettate nel prefill corrisponde
  alla sola parte nuova. I file dei logits FP32 prodotti da `MODEL_DUMP_LOGITS` coincidono
  byte per byte con la CPU, così come i 16 ID in uscita.
- Sul link finale ho aperto la chat con `open_chat`, selezionato `draft dflash2` e usato
  l'ambiente risultante con `model serve` a 3 GiB. Su input da 142 e 149 ID il secondo
  turno ha riusato 128 ID del target e 128 proiezioni del drafter. Tornando a `draft off`
  il backend ha rimosso l'opzione DFlash e mantenuto disk5. Questa prova copre il backend
  e la configurazione della chat. L'interazione manuale con il menu non è stata provata.

## Ordine e interpretazione

- `first` usa il primo link con `MODEL_ALIGNED_PREFIX=768` a 6 GiB nell'ordine
  `cold`, `prefix`, `draft`, `joint`. Durante il percorso combinato il carico medio a un minuto
  ha raggiunto 9,58 con una compilazione Swift concorrente. Ho sospeso il passaggio a 8 GiB
  prima del primo prompt di quel budget.
- Ho rimosso quel pacchetto e rifatto il link nella stessa cartella con il supporto per
  `MODEL_ALIGNED_PREFIX=auto`. La serie `main` usa questo valore con il riuso attivo.
  A 6 GiB segue l'ordine inverso rispetto a `first`. A 8 GiB segue l'ordine di `first`.
  La replica `repeat` confronta `joint` e `prefix` a 8 GiB in quest'ordine. Prima di
  avviare ogni modalità ho atteso un carico a un minuto non superiore a 9.
- I confronti fra `prefix` e `joint` hanno due giri per budget. A 6 GiB il primo usa il
  taglio esplicito, il secondo quello automatico. I controlli senza riuso a 8 GiB hanno un
  solo giro. Le differenze di tempo fra due processi includono il carico del sistema, la
  cache del sistema operativo e il posizionamento degli esperti. Il confronto non isola
  il costo di una singola istruzione.
- Il tempo al primo token va dall'invio alla ricezione del primo ID. La latenza del decode
  è `decode_ms / 23`. La durata totale include il prefill. Per stimare il beneficio del
  riuso confronto le richieste dalla seconda alla quarta con le stesse domande nei
  controlli. Riporto a parte il costo iniziale. I byte di lettura degli esperti sono logici.
  La preparazione KV del drafter è `dflash_timing.inject_ms` con pipeline anticipata spenta.
  Il registro conserva SHA-256 delle liste di ID serializzate con `json.dumps`.
