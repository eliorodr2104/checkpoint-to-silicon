# Qwen4 su M4 · verifica per blocchi e costo degli esperti

17 dicembre 2026. [Registro completo delle generazioni](qwen4-verify-batch-m4.json) · [Opzioni](../spec.md) · [Esperimento precedente](qwen4-draft-head-m4.md).

**Scelta operativa**. Per le prove a 6 GiB terrei DFlash a profondità 2, con i cicli specializzati e il riuso diretto delle attivazioni, lasciando scheduler marginale e albero spenti. Le opzioni restano sperimentali. Gli esperimenti non stabiliscono un vantaggio generalizzato sul decode CPU.

## Confronto principale

Ciascuna riga aggrega sei richieste con tre testi in due ordini di esecuzione. La CPU usa lo stesso pacchetto con DFlash disattivato. base2 è il percorso DFlash precedente. share2 aggiunge specializzazione e riuso. cost2 aggiunge lo scheduler marginale e all2 attiva anche l'albero. Il primo token è la mediana, il totale è la media per richiesta. Letture e attesa degli esperti sono somme sul decode, RSS è il picco di processo.

| GiB | Variante | Decode tok/s | Δ CPU | Due giri tok/s | Prefill tok/s | Primo token s | Totale s | Letture GiB | Attesa s | RSS GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 | cpu | 14,15 | — | 13,77 / 14,56 | 28,29 | 1,62 | 3,32 | 8,40 | 2,86 | 5,86 |
| 6 | base2 | 14,37 | +1,5% | 13,37 / 15,54 | 30,55 | 1,54 | 3,17 | 11,75 | 3,41 | 5,86 |
| 6 | share2 | 15,38 | +8,7% | 15,10 / 15,68 | 30,77 | 1,58 | 3,06 | 11,75 | 2,93 | 5,86 |
| 6 | cost2 | 11,73 | -17,1% | 10,92 / 12,68 | 28,22 | 1,61 | 3,66 | 11,02 | 2,59 | 5,86 |
| 6 | all2 | 11,95 | -15,6% | 10,84 / 13,32 | 27,97 | 1,64 | 3,64 | 11,12 | 2,84 | 5,86 |
| 8 | cpu | 10,86 | — | 7,83 / 17,73 | 21,52 | 1,99 | 4,35 | 3,89 | 1,24 | 7,86 |
| 8 | base2 | 10,32 | -5,0% | 7,24 / 17,91 | 22,97 | 1,82 | 4,32 | 5,68 | 1,02 | 7,85 |
| 8 | share2 | 10,84 | -0,2% | 8,40 / 15,28 | 24,10 | 1,97 | 4,11 | 5,68 | 0,91 | 7,63 |
| 8 | cost2 | 12,17 | +12,0% | 10,28 / 14,89 | 28,15 | 1,61 | 3,60 | 5,20 | 0,86 | 7,68 |
| 8 | all2 | 4,91 | -54,8% | 3,09 / 11,97 | 17,20 | 1,97 | 7,47 | 5,59 | 0,83 | 7,69 |

A 6 GiB share2 migliora il decode dell'8,7% rispetto alla CPU e del 7,0% rispetto a base2. Guadagna in entrambi gli ordini. Rispetto a base2 l'attesa misurata scende di 0,48 s a parità di letture, quindi questa prova non permette di assegnare tutto il guadagno al calcolo. Rispetto alla CPU le letture aumentano del 40%. Con cost2 scendono del 6,2% rispetto a share2, ma si perdono 20 accettazioni e il numero di passi sale da 68 a 89.

A 8 GiB cost2 ottiene un +12,0% aggregato sulla CPU. L'ordine conta. La CPU passa da 7,83 a 17,73 tok/s mentre cost2 passa da 10,28 a 14,89. Il prefill usa il medesimo percorso in tutte le varianti e subisce oscillazioni ampie. Il tempo totale è quello osservato, senza attribuire la differenza di prefill alla speculazione. Con tutte le opzioni attive nessun ramo alternativo vince sui tre testi del confronto principale, in entrambi i budget.

## Replica a 8 GiB

| Variante | Decode tok/s | Due giri tok/s | Prefill tok/s | Primo token s | Totale s | Letture GiB |
|---|---:|---:|---:|---:|---:|---:|
| cpu | 12,97 | 12,61 / 13,34 | 29,03 | 1,64 | 3,43 | 3,89 |
| share2 | 5,38 | 11,90 / 3,47 | 20,32 | 1,98 | 6,64 | 5,68 |
| cost2 | 10,39 | 10,51 / 10,28 | 27,71 | 1,67 | 3,95 | 5,60 |

La replica cambia il segno del confronto fra cost2 e CPU, da +12,0% a −19,9%. share2 subisce un forte rallentamento nel secondo giro. A parità di pesi e di ID emessi, le letture logiche di share2 sono le stesse del confronto precedente. Il collo di bottiglia effettivo durante il rallentamento non è isolato. Con questi dati a 8 GiB manterrei la CPU.

Tutte le 128 generazioni misurate hanno prodotto gli stessi ID del rispettivo controllo greedy, senza rinunce alla verifica. I tre testi della conferma hanno profili diversi. Due soli ordini di esecuzione e risposte brevi non bastano per stimare il guadagno su carichi lunghi.

## Lavoro eseguito

| GiB | Variante | Passi | Accettati / verificati | Esperti distinti / assegnazioni | Righe dirette | Riduzioni / decisioni | Alternative scelte / biforcazioni parallele |
|---|---|---:|---:|---:|---:|---:|---:|
| 6 | base2 | 68 | 70 / 132 | 44470 / 64000 | 0,0% | — | — |
| 6 | share2 | 68 | 70 / 132 | 44470 / 64000 | 94,6% | — | — |
| 6 | cost2 | 89 | 50 / 94 | 45405 / 58560 | 97,4% | 47 / 68 | — |
| 6 | all2 | 114 | 25 / 84 | 49522 / 67840 | 76,5% | 87 / 88 | 0 / 14 |
| 8 | base2 | 68 | 70 / 132 | 44470 / 64000 | 0,0% | — | — |
| 8 | share2 | 68 | 70 / 132 | 44470 / 64000 | 94,6% | — | — |
| 8 | cost2 | 80 | 58 / 106 | 43674 / 59520 | 95,1% | 18 / 59 | — |
| 8 | all2 | 98 | 40 / 131 | 49241 / 81920 | 61,5% | 51 / 74 | 0 / 27 |

Gli esperti distinti sono sommati per visita allo strato. Le righe dirette sono la quota delle assegnazioni che riusano l'ingresso già preparato. Con lo scheduler attivo questi due contatori includono anche i passi ordinari osservati, con la loro singola riga. I replay per ripristinare il ramo alternativo sono inclusi nei tempi e nelle letture effettive.

## Cosa cambia nel runtime

Il percorso di verifica CPU ora dispone di cicli Q4 a dimensione costante per 3, 4 e 5 righe, compresa l'ancora. La scelta avviene prima del ciclo sulle righe dei pesi. Quando l'ingresso è comune, Q/K/V e il gate di attenzione condividono la preparazione. Il compilatore produce questi kernel nello stesso eseguibile del modello. Le altre precisioni mantengono i kernel esistenti.

Il router di C2Si già raggruppava le posizioni per esperto e strato. La modifica evita di ricopiare le attivazioni quantizzate di gate e up quando gli ID di posizione sono consecutivi, anche per un solo token. Per posizioni separate si conserva la raccolta precedente. L'ordine di accumulo resta quello degli ID degli esperti. Nel primo test breve le righe lette direttamente sono 12.328 su 13.120. La quantità di pesi letti è identica al controllo DFlash della stessa profondità.

Il nuovo scheduler assegna a ciascuna posizione il costo degli esperti assenti che compaiono per la prima volta in quel blocco. Prima della proposta successiva confronta il tempo stimato per token emesso a ogni profondità, inclusa la CPU. Usa le misure correnti della richiesta per stimare il lavoro di verifica al netto delle attese, il costo del drafter, i byte aggiuntivi e le attese per byte. I primi due blocchi speculativi sondano la profondità disponibile. Si tratta di una previsione basata sui blocchi passati. Il router conosce gli esperti effettivi del nuovo blocco solo durante la verifica. Un campione iniziale lento può condizionare gran parte di una generazione breve.

L'albero a profondità due presenta al target due terne, ciascuna con ancora, candidato e figlio. Valuta insieme le proiezioni Hyper, gli esperti e la testa. PLE, DeltaNet e attenzione elaborano separatamente i due percorsi, ripristinando lo stato iniziale prima del ramo principale. In questo modo nessun fratello diventa contesto dell'altro. Se vince il ramo alternativo, il runtime riesegue solo il prefisso confermato per ricostruire KV e stato. Questa versione duplica il calcolo dell'ancora. Fuori dalle condizioni supportate mantiene la verifica differita. I dettagli dei limiti e dei contatori sono nella [specifica](../spec.md).

## Prova dedicata all'albero

| Variante a 6 GiB | Decode tok/s | Token accettati / verificati | Letture GiB | Attesa s |
|---|---:|---:|---:|---:|
| share2 | 11,02 | 29 / 81 | 7,03 | 1,66 |
| lazy2 | 10,79 | 28 / 78 | 7,10 | 1,59 |
| tree2 | 7,47 | 33 / 133 | 9,09 | 3,38 |

Il target sceglie 5 alternative su 30 e accetta un figlio. I cinque ripristini completi corrispondono alle cinque vittorie del ramo alternativo. Rispetto alla verifica lineare si risparmiano quattro passi di generazione, al costo di circa 2,06 GiB in più di letture logiche. Confronto in un solo ordine. I 133 token verificati includono entrambi i percorsi ed escludono le due ancore.

## Sensibilità alla profondità

Nel primo giro a 6 GiB il carico medio a un minuto varia da 15,6 a 22,3. Per ogni profondità, il controllo e il percorso specializzato producono gli stessi token, lo stesso numero di accettazioni e gli stessi byte letti. Con due proposte vengono accettati 18 token su 27, con tre 18 su 39 e con quattro 19 su 47. Le letture crescono da 2,47 a 3,00 e 3,25 GiB. La velocità aggregata del controllo a profondità 3 scende a 0,47 tok/s mentre quella del controllo a profondità 4 è 8,16 tok/s. Questi tempi sono troppo variabili per attribuire il divario ai kernel.

Una seconda prova sul solo testo di codice, con carico inferiore e ordine invertito, misura il guadagno dei soli cicli specializzati.

| Profondità | DFlash precedente tok/s | Specializzato tok/s |
|---|---:|---:|
| 2 | 18,17 | 18,30 |
| 3 | 15,12 | 14,79 |
| 4 | 15,34 | 15,11 |

La CPU dà 15,98 tok/s. A profondità 2 il guadagno della sola specializzazione rispetto a DFlash è sotto l'1%. Attivando anche il riuso diretto si arriva a 16,25 tok/s, sotto i 18,17 di base2. Il vantaggio del riuso sulle sei richieste di conferma non si replica su questo caso. Il numero di copie evitate è una misura del lavoro risparmiato, senza garanzia sul tempo totale.

## Controllo dello stato

Il test di integrazione usa due richieste da 8 e 3 token dopo lo stesso prefisso di 126 token. Genera i riferimenti indipendenti in KV0 e KV5. In KV0 osserva quattro biforcazioni parallele. In KV5 osserva zero biforcazioni parallele e due attraversamenti del confine dei 128 token. Gli ID coincidono con il controllo del formato corrispondente. Queste otto richieste aggiuntive sono separate dal registro prestazionale.

```sh
sed -n '22p' "$W/prompts.in" > "$W/code.ids"
python3 -B tests/check_verify_batch.py "$W/candidate/model" "$W/code.ids"
```

## Protocollo

M4 con 16 GiB. Un solo link di prova, separato dal modello installato. Le impronte del payload, degli esperti, del profilo di residenza e della ricevuta di lowering coincidono con quelle del [link B](qwen4-draft-head-m4.md). Il link include il drafter ternario e la testa Q4 condivisa ordinata per frequenza. Tutti i percorsi usano lo stesso eseguibile. Ogni variante avvia un nuovo processo con `serve`. Prima delle misure vengono generati due token sui primi otto ID del testo 0. Le richieste misurate usano i primi 48 ID di ciascun testo. Gli indici partono da zero.

Per riprodurre le prove, seguire il protocollo del link B, incluso l'ambiente di esecuzione. Impostare quattro thread, spin a zero, `MODEL_QSA=1 MODEL_DFLASH_KV16=1 MODEL_DRAFT_REPAIR=1 MODEL_EXPERT_READY=1 MODEL_DFLASH_FAST=1 MODEL_PREFILL=cpu MODEL_DECODE=cpu MODEL_DELTANET_DIRECT_TOKENS=8 MODEL_SME_TOKENS=16 MODEL_SME_DECODE=0 MODEL_GENERATED_Q4=0 MODEL_PREFETCH=0 MODEL_PLE_PREFETCH=0 MODEL_SKIP=0 MODEL_REUSE=0 MODEL_LOCK=0 MODEL_KV=0`. La pipeline del drafter è spenta. I valori 6G e 8G di MODEL_MEMORY sono limiti del runtime, distinti dal picco RSS.

| Nome nel registro | Impostazioni |
|---|---|
| cpu | Generazione greedy, MODEL_DRAFT=0, senza riduzione compatta |
| baseN | MODEL_DRAFT=N, MODEL_DFLASH=1, MODEL_HEAD_GREEDY=1, MODEL_DFLASH_FUSED=1, MODEL_DFLASH_ROWS=16384 |
| fixedN | baseN con MODEL_VERIFY_FIXED=1 |
| share2 | fixed2 con MODEL_VERIFY_SHARE=1 |
| cost2 | share2 con MODEL_VERIFY_MARGINAL=1 |
| lazy2 | share2 con MODEL_DFLASH_TREE=1 |
| tree2 | share2 con MODEL_DFLASH_TREE=2 |
| all2 | cost2 con MODEL_DFLASH_TREE=2 |

1. `sweep` a 6 GiB su codice e inglese (10, 0), 16 token di output per testo. Ordine cpu, base2, fixed2, base3, fixed3, base4, fixed4, share2, cost2, lazy2, tree2.
2. `branch` a 6 GiB su italiano, matematica e ragionamento (5, 15, 20), 24 token di output. Ordine cpu, share2, lazy2, tree2.
3. `confirm` a 6 e 8 GiB su codice, inglese e ragionamento (10, 0, 20), 24 token di output. Ordine cpu, base2, share2, cost2, all2 e poi ordine inverso per ciascun budget.
4. `pairs` a 6 GiB su codice (10), 16 token di output. Ordine cpu, base2, fixed2, share2, base3, fixed3, base4, fixed4 e poi ordine inverso.
5. `repeat` a 8 GiB sugli stessi input e output di confirm. Ordine cpu, share2, cost2 e poi ordine inverso.

La velocità di decode è il rapporto fra tutti i token dopo il primo e la somma dei tempi di decode. Il prefill usa tutti i token in ingresso. Il client misura il primo token e il tempo fino alla ricezione delle metriche. I byte letti sono richieste logiche degli esperti, incluse quelle servite dalla cache del sistema. Le attese sono quelle esposte dal contatore del runtime. Il registro conserva l'ordine, le opzioni, il carico medio a un minuto a fine richiesta e le impronte delle sequenze. Gli SHA-256 usano la rappresentazione Python delle liste degli ID.

Gli otto test nativi mirati coprono policy, residenza, group32, cache del drafter, I/O degli esperti, DeltaNet, Hyper e QSA. Sono passati anche i quattro test Python dei profili, runtime-check, il controllo di sintassi con gli header del modello reale, roadmap.py --check e git diff --check. Non sono state misurate energia o prestazioni GPU. La suite completa e i contesti lunghi rimangono da verificare.
