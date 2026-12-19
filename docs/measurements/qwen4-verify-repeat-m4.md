# Qwen4 su M4 · replica con misure di CPU e memoria

17 dicembre 2026. Tutte le 108 richieste misurate hanno prodotto i 2.592 token attesi. Gli ID coincidono con il controllo CPU per ogni testo. Nessuna verifica è stata rifiutata dal runtime. Le prove usano lo stesso eseguibile della [campagna precedente](qwen4-verify-batch-m4.md). Il [registro JSON](qwen4-verify-repeat-m4.json) conserva opzioni, impronte, tempi, carico e contatori di memoria.

**Conclusione.** Terrei la CPU come impostazione predefinita. Il riuso diretto con verifica specializzata guadagna lo 0,3% a 6 GiB e il 4,0% a 8 GiB sul decode. Nel tempo totale per richiesta il divario è di circa un centesimo di secondo in entrambi i budget. Lo scheduler marginale riduce le letture rispetto al riuso a profondità fissa, ma perde velocità. L'albero, provato solo nella serie A, perde il 6,2% e il 29,8% rispetto alla CPU nei due budget.

A 6 GiB il risultato aggregato nasconde una differenza importante. A profondità due, DFlash senza le nuove ottimizzazioni guadagna il 17,7% sul testo di codice e il 20,2% su quello inglese. Perde il 24,7% sul testo di ragionamento. Il segno resta lo stesso nei due ordini dei testi. A 8 GiB il vantaggio aggregato del riuso si concentra sul testo inglese.

**Indicazione per lo scheduler.** Con DFlash a profondità fissa, per ogni budget il target accetta 52 proposte su 80 nel codice, 52 su 76 in inglese e 36 su 108 nel ragionamento. A 6 GiB lo scheduler marginale finisce per proporre solo 24 posizioni sul ragionamento, tutte scartate. Il campione che usa per imparare dipende dalle sue decisioni precedenti. Valuterei sonde distanziate in funzione dei token emessi e una misura del costo verificato per token utile su sequenze più lunghe. I dati non giustificano una regola basata sulla categoria del prompt.

## Risultati aggregati delle due serie

Dodici richieste per ogni riga. Ogni richiesta contiene 48 token di ingresso e 24 di uscita. Le letture logiche e le attese degli esperti sono somme, il tempo totale è la media per richiesta.

| GiB | Variante | Decode tok/s | Δ CPU | Prefill tok/s | Primo token s | Totale s | Letture GiB | Attesa s | RSS GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 | CPU | 15,05 | — | 31,72 | 1,54 | 3,04 | 16,79 | 5,45 | 5,86 |
| 6 | DFlash | 15,10 | +0,3% | 31,48 | 1,55 | 3,05 | 23,45 | 5,75 | 5,86 |
| 6 | Riuso | 15,10 | +0,3% | 31,37 | 1,52 | 3,05 | 23,45 | 5,71 | 5,86 |
| 6 | Scheduler | 14,80 | −1,7% | 31,43 | 1,51 | 3,08 | 20,63 | 5,50 | 5,86 |
| 8 | CPU | 13,09 | — | 27,05 | 1,83 | 3,53 | 7,76 | 2,46 | 7,42 |
| 8 | DFlash | 12,14 | −7,2% | 26,41 | 1,85 | 3,71 | 11,36 | 1,96 | 7,68 |
| 8 | Riuso | 13,62 | +4,0% | 26,24 | 1,78 | 3,52 | 11,36 | 1,99 | 7,66 |
| 8 | Scheduler | 11,85 | −9,5% | 26,42 | 1,58 | 3,76 | 10,73 | 2,08 | 7,42 |

## Variazione del decode rispetto alla CPU per testo

Quattro richieste per ciascuna cella di velocità, due per ogni ordine dei testi. Le tre colonne di destra sono somme sulle dodici richieste della riga. Ogni categoria è rappresentata da un solo testo.

| GiB | Variante | Codice | Inglese | Ragionamento | Accettati | Verificati | Passi |
|---|---|---:|---:|---:|---:|---:|---:|
| 6 | DFlash | +17,7% | +20,2% | −24,7% | 140 | 264 | 136 |
| 6 | Riuso | +8,4% | +21,0% | −21,1% | 140 | 264 | 136 |
| 6 | Scheduler | +6,8% | +1,4% | −11,5% | 73 | 144 | 205 |
| 8 | DFlash | −4,4% | +7,7% | −18,5% | 140 | 264 | 136 |
| 8 | Riuso | −0,6% | +14,9% | −0,2% | 140 | 264 | 136 |
| 8 | Scheduler | +8,4% | +20,6% | −32,4% | 102 | 210 | 175 |

## Velocità per giro in tok/s

| GiB | Variante | A1 | A2 | B1 | B2 |
|---|---|---:|---:|---:|---:|
| 6 | CPU | 14,98 | 14,99 | 15,20 | 15,05 |
| 6 | DFlash | 13,65 | 14,80 | 15,96 | 16,26 |
| 6 | Riuso | 16,47 | 14,96 | 14,38 | 14,75 |
| 6 | Scheduler | 14,91 | 15,32 | 15,08 | 13,95 |
| 8 | CPU | 12,01 | 14,34 | 15,37 | 11,42 |
| 8 | DFlash | 12,75 | 12,69 | 14,13 | 9,87 |
| 8 | Riuso | 11,16 | 15,80 | 13,46 | 15,03 |
| 8 | Scheduler | 8,59 | 13,51 | 13,61 | 13,56 |

## Serie A, ordine dei testi invariato

Sei richieste per riga. Solo questa serie include anche la variante con albero.

| GiB | Variante | Decode tok/s | Δ CPU | Prefill tok/s | Primo token s | Totale s | Letture GiB | Attesa s | RSS GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 | CPU | 14,98 | — | 31,53 | 1,56 | 3,06 | 8,40 | 2,72 | 5,86 |
| 6 | DFlash | 14,20 | −5,2% | 30,79 | 1,57 | 3,18 | 11,75 | 2,82 | 5,86 |
| 6 | Riuso | 15,67 | +4,6% | 31,00 | 1,52 | 3,02 | 11,75 | 2,88 | 5,86 |
| 6 | Scheduler | 15,11 | +0,8% | 31,19 | 1,54 | 3,06 | 10,37 | 2,79 | 5,86 |
| 6 | Albero | 14,05 | −6,2% | 31,60 | 1,54 | 3,16 | 11,37 | 3,04 | 5,86 |
| 8 | CPU | 13,07 | — | 25,08 | 1,97 | 3,67 | 3,89 | 1,29 | 7,27 |
| 8 | DFlash | 12,72 | −2,7% | 26,85 | 1,85 | 3,60 | 5,68 | 0,98 | 7,68 |
| 8 | Riuso | 13,08 | +0,1% | 27,30 | 1,75 | 3,52 | 5,68 | 0,99 | 7,66 |
| 8 | Scheduler | 10,51 | −19,6% | 23,54 | 1,70 | 4,23 | 5,15 | 1,03 | 7,34 |
| 8 | Albero | 9,17 | −29,8% | 22,77 | 2,13 | 4,62 | 5,87 | 0,83 | 7,32 |

## Serie B, ordine dei testi invertito

Sei richieste per riga.

| GiB | Variante | Decode tok/s | Δ CPU | Prefill tok/s | Primo token s | Totale s | Letture GiB | Attesa s | RSS GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 | CPU | 15,13 | — | 31,90 | 1,52 | 3,03 | 8,39 | 2,73 | 5,86 |
| 6 | DFlash | 16,11 | +6,5% | 32,19 | 1,49 | 2,92 | 11,71 | 2,93 | 5,86 |
| 6 | Riuso | 14,56 | −3,7% | 31,74 | 1,52 | 3,09 | 11,71 | 2,82 | 5,86 |
| 6 | Scheduler | 14,50 | −4,2% | 31,67 | 1,50 | 3,10 | 10,26 | 2,72 | 5,86 |
| 8 | CPU | 13,11 | — | 29,34 | 1,52 | 3,39 | 3,87 | 1,17 | 7,42 |
| 8 | DFlash | 11,62 | −11,4% | 25,98 | 1,78 | 3,83 | 5,67 | 0,97 | 7,51 |
| 8 | Riuso | 14,20 | +8,3% | 25,27 | 1,99 | 3,52 | 5,67 | 1,00 | 7,38 |
| 8 | Scheduler | 13,59 | +3,7% | 30,10 | 1,47 | 3,29 | 5,58 | 1,05 | 7,42 |

## Carico e memoria

Il carico a un minuto è arrivato a 20,78 all'inizio della preparazione. Prima dei processi misurati è rimasto fra 5,03 e 10,19. La CPU libera all'avvio ha raggiunto al massimo il 72,7%. La soglia auspicata dell'85% non è stata raggiunta negli ultimi campioni preavvio. La prova descrive una macchina in uso.

Sulle 48 richieste per budget delle varianti comuni, la mediana dei page-in di processo per decode è zero a 6 GiB e circa 9.786 a 8 GiB. La richiesta più lenta dello scheduler a 8 GiB registra 99.885 page-in e 4,40 tok/s sul testo di ragionamento. Nel secondo giro della stessa serie sullo stesso input si osservano 3.246 page-in e 14,12 tok/s. In entrambe le richieste il sistema non registra nuovi swap-out. La relazione è osservativa. Per isolare la causa servirebbe attribuire i page-in ai singoli file mappati.

Ogni riga raggruppa due processi da tre richieste. Le colonne con due valori seguono l’ordine temporale. CPU libera prima è l’ultimo campione prima di avviare ciascun processo. I page-in del processo riguardano il decode. I contatori di swap di sistema comprendono prefill e decode delle richieste misurate.

| GiB | Variante | Serie | Due giri tok/s | CPU libera prima % | Libera in decode % | Page-in processo | Swap-in | Swap-out |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 6 | CPU | confirm | 14,98 / 14,99 | 69,8 / 65,7 | 43,4 | 9 | 32 | 0 |
| 6 | DFlash | confirm | 13,65 / 14,80 | 70,0 / 65,3 | 40,6 | 12783 | 4709 | 2886 |
| 6 | Riuso | confirm | 16,47 / 14,96 | 70,0 / 69,3 | 46,9 | 2473 | 81 | 0 |
| 6 | Scheduler | confirm | 14,91 / 15,32 | 68,6 / 66,8 | 45,1 | 2613 | 143 | 0 |
| 6 | Albero | confirm | 14,17 / 13,94 | 70,7 / 53,2 | 46,0 | 0 | 55 | 0 |
| 8 | CPU | confirm | 12,01 / 14,34 | 55,5 / 65,7 | 30,8 | 43332 | 99 | 0 |
| 8 | DFlash | confirm | 12,75 / 12,69 | 60,3 / 72,7 | 38,5 | 82779 | 514 | 0 |
| 8 | Riuso | confirm | 11,16 / 15,80 | 66,6 / 69,2 | 35,6 | 59381 | 87 | 0 |
| 8 | Scheduler | confirm | 8,59 / 13,51 | 61,1 / 65,8 | 34,1 | 140860 | 5318 | 0 |
| 8 | Albero | confirm | 8,68 / 9,72 | 64,9 / 61,0 | 34,3 | 144197 | 1431 | 0 |
| 6 | CPU | repeat | 15,20 / 15,05 | 65,9 / 67,1 | 43,0 | 0 | 76 | 0 |
| 6 | DFlash | repeat | 15,96 / 16,26 | 72,6 / 66,3 | 47,3 | 0 | 80 | 0 |
| 6 | Riuso | repeat | 14,38 / 14,75 | 70,1 / 69,9 | 40,3 | 8692 | 52 | 0 |
| 6 | Scheduler | repeat | 15,08 / 13,95 | 69,8 / 65,9 | 42,9 | 4134 | 100 | 0 |
| 8 | CPU | repeat | 15,37 / 11,42 | 70,4 / 67,8 | 35,7 | 59868 | 28 | 0 |
| 8 | DFlash | repeat | 14,13 / 9,87 | 63,8 / 41,2 | 37,6 | 109659 | 84 | 0 |
| 8 | Riuso | repeat | 13,46 / 15,03 | 64,6 / 66,8 | 40,2 | 75620 | 28 | 0 |
| 8 | Scheduler | repeat | 13,61 / 13,56 | 71,9 / 57,7 | 38,6 | 54101 | 190 | 0 |

## Protocollo e limiti

M4, 10 core e 16 GiB. Eseguibile di prova separato con SHA-256 `0a3038b5ecc2a4a3…`. Eseguibile, payload, esperti, PLE, profilo delle rotte, QSA e tokenizer coincidono con il [benchmark precedente](qwen4-verify-batch-m4.md). Il riferimento CPU è il target greedy nello stesso pacchetto con DFlash disattivato. I valori 6 e 8 GiB limitano il runtime. La memoria fisica disponibile al sistema varia durante le richieste.

Ogni processo riceve una richiesta di riscaldamento con otto ID del primo testo e due token in uscita, esclusa dai risultati. Seguono tre richieste con i primi 48 ID di ciascun testo e 24 token in uscita. I testi di codice, inglese e ragionamento hanno indici 10, 0 e 20 nella sequenza di `tools/route_study/prompts.py`. Il protocollo usa quattro thread CPU, spin a zero, KV0, QSA, cache FP16 del drafter, testa Q4 e drafter ternario integrato. Le opzioni complete per ogni processo sono in `settings` e `generations[].flags` del [registro](qwen4-verify-repeat-m4.json), con prefisso MODEL_.

| Variante | Configurazione |
|---|---|
| CPU | Nessuna proposta e riduzione convenzionale della testa |
| DFlash | base2, due proposte, testa greedy e top-16 fuse, 16.384 righe per il drafter |
| Riuso | share2, aggiunge verifica specializzata e riuso diretto delle attivazioni |
| Scheduler | cost2, aggiunge la selezione della profondità in base al costo marginale |
| Albero | all2, aggiunge la verifica congiunta di due percorsi quando possibile |

- La serie A (`confirm`) ripete gli stessi ordini della prova precedente a 6 e poi 8 GiB. Per ogni budget esegue CPU, DFlash, Riuso, Scheduler, Albero e poi l'ordine inverso. L'ordine dei testi è codice, inglese, ragionamento.
- La serie B (`repeat`) parte da 8 GiB e passa a 6 GiB. Esegue CPU, Riuso, DFlash, Scheduler e poi l'ordine inverso. L'ordine dei testi è ragionamento, inglese, codice. Invertendo anche i testi si può valutare la sensibilità all'ordine. Cambiano anche il momento della prova e la pressione sulla memoria, quindi non si può isolare l'effetto dell'ordine da solo.
- La velocità di decode divide il totale dei token dopo il primo per la somma dei tempi di decode. Il prefill usa tutti i token in ingresso. Il tempo al primo token è la mediana delle richieste. Il totale è il tempo medio dal comando alle metriche finali, escluso l'avvio del processo. Le letture logiche degli esperti e le attese sono somme in decode. Il picco RSS è il massimo di processo. I valori aggregati delle due serie includono tutte le richieste delle quattro varianti comuni.
- Prima di ogni avvio si campiona la CPU libera con i contatori Mach. All'inizio di ciascun budget si cercano fino a 20 secondi di condizioni favorevoli, con soglia iniziale dell'85% e senza nuovi swap-out. Per gli altri processi la finestra massima è di 3 secondi in A e 5 in B, con soglie del 65% e 75%. Alla scadenza si misura comunque e si conserva il campione. La CPU libera durante il decode include il carico dell'inferenza, ponderato per durata. I contatori di swap sono di sistema, misurati dal comando alla ricezione delle metriche.
- Il profilo `MODEL_PROFILE=score-attention` in modalità `serve` abilita i contatori di processo per prefill e decode senza i timer per kernel. I page-in sono eventi restituiti da getrusage sul processo, distinti dai byte delle richieste esplicite degli esperti. Non identificano il file di origine. Neppure lo swap aggregato sul sistema si può attribuire interamente al modello.
- Il carico variabile e le sole tre sequenze brevi limitano la generalizzabilità. Le prove non misurano il consumo energetico, l'esecuzione GPU o i contesti lunghi.

