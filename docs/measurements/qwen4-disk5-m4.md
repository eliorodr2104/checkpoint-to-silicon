# Qwen4 su M4 con disk5

17 dicembre 2026. Il [registro delle misure](qwen4-disk5-m4.json) conserva configurazioni, hash delle sequenze, tempi e contatori. La [replica precedente](qwen4-verify-repeat-m4.md) usava KV0 e QSA attiva. In questa campagna ogni richiesta usa KV5 con spill su disco, QSA spenta, CPU NEON e riuso del prefisso disattivato. La cache calda standard è di 1 GiB. Su questi testi brevi il runtime può tenere tutti i gruppi in RAM. La prova di spill con 3 MiB è separata dai tempi.

## Metodo

Il controllo è Qwen4-Mixed-16G già installato. Il candidato usa lo stesso lower con il drafter DFlash2 integrato, FFN ternarie, proiezioni miste del drafter e testa Q4 condivisa riordinata. I due pacchetti occupano rispettivamente 26.316 e 26.521 MB decimali. Il confronto include il costo dei circa 196 MiB in più nel file eseguibile. A budget costante questo riduce lo spazio per gli esperti.

Ogni processo `serve` usa le impostazioni di `DecoderSettings`, scarta il primo riscaldamento di 8 ID e 2 uscite e riceve 48 ID per testo. I testi di codice, inglese e ragionamento hanno indici 10, 0 e 20 nella raccolta di `tools/route_study/prompts.py`. Il secondo giro inverte sia i testi sia le configurazioni. Decode e prefill sono rapporti tra token e tempo aggregati. Il decode esclude il primo token. I tempi totali sono medie per richiesta, incluse le comunicazioni del client, con processo già avviato. Le letture sono byte logici degli esperti durante il decode. Il picco RSS è del processo. La macchina era condivisa con altri lavori, fra cui una compilazione Swift. Il carico variava anche fra due giri consecutivi. I dati non misurano il consumo energetico.

## Candidato a 6 e 8 GiB

In `reversal` il confronto con le impostazioni di fabbrica dà 14,69 → 17,72 tok/s a 6 GiB e 20,54 → 21,91 a 8 GiB. Cambia anche il prefetch. Nella serie `extra` tutte le varianti hanno `MODEL_PREFETCH=0`. Ogni riga contiene sei risposte da 36 token.

| GiB | Variante | Decode tok/s | Prefill tok/s | Primo token s | Totale s | Letture GiB/risposta | RSS GiB |
|---:|---|---:|---:|---:|---:|---:|---:|
| 6 | Installato | 17,17 | 30,46 | 1,58 | 3,61 | 1,97 | 5,86 |
| 6 | Candidato CPU | 15,71 | 31,15 | 1,54 | 3,77 | 2,15 | 5,85 |
| 6 | Candidato adattivo | 17,62 | 31,88 | 1,51 | 3,49 | 2,56 | 5,85 |
| 8 | Installato | 18,39 | 33,76 | 1,42 | 3,33 | 0,91 | 7,84 |
| 8 | Candidato CPU | 18,48 | 34,35 | 1,40 | 3,29 | 0,97 | 7,84 |
| 8 | Candidato adattivo | 18,92 | 34,03 | 1,42 | 3,26 | 1,21 | 7,84 |

Il candidato CPU (`headio`) usa la riduzione greedy della testa e anticipa il calcolo sugli esperti pronti. Il candidato adattivo (`autoio`) aggiunge due proposte, selezione di 16.384 righe, verifica specializzata con riuso, riparazione dello stato e cache privata del drafter FP16. Le opzioni complete sono nel registro. Il confronto con il modello installato a parità di prefetch dà +2,6% e +2,9% nel decode, con circa il 30% in più di letture logiche. A 8 GiB il codice passa da 20,96 a 18,59 tok/s, l'inglese da 16,96 a 20,83 e il ragionamento da 17,71 a 17,61. Un testo per categoria è insufficiente per selezionare una politica per lingua o compito.

## Diagnostica

- In `diag` la testa intera e la selezione di 16.384 righe danno lo stesso conteggio su tre testi di ragionamento (20, 21, 22) da 28 token. Su 68 posizioni con prefisso valido, il primo candidato coincide 37 volte, il selettore 40 e i migliori 16 contengono l'ID del target 58 volte. Il margine maggiore è nella scelta tra candidati già disponibili. Questi conteggi riguardano il drafter, senza valutare la correttezza semantica delle risposte.
- Con il blocco della memoria standard, `mincore` non registra uscite dai pesi integrati o dal prefisso degli esperti nei campioni a 3 e 8 GiB. Gli slot degli esperti perdono circa 73 MiB di pagine residenti durante le richieste. Questo dato include i rilasci deliberati. Le misure precedenti con `MODEL_LOCK=0` restano un caso distinto.
- La prima esecuzione di `autoio` in `screen` forza `MODEL_DELTANET_DIRECT_TOKENS=8` come nelle vecchie prove. Il testo 20 diverge dal modello installato. Ripetendo con la soglia del modello, gli ID coincidono. Le tre richieste con la soglia forzata restano nel registro e sono escluse dal confronto. La stessa soglia è presente nella diagnostica, confrontata soltanto a parità di impostazioni.

## Profilo della chat a 3 GiB

La prima serie (`screen`) usa codice, inglese e ragionamento con 28 token di risposta. La conferma (`confirm`) cambia i testi con italiano, matematica e ragionamento (5, 15, 21), generando 40 token. Per ciascun controllo sono sei richieste per serie con il pacchetto installato prima della correzione degli slot. I tempi comprendono periodi con altre compilazioni attive, incluso il link di prova durante la conferma. Le letture logiche e gli ID sono gli indicatori più ripetibili.

| Serie | Letture anticipate | Decode tok/s | Prefill tok/s | Primo token s | Totale s | Letture GiB/risposta |
|---|---|---:|---:|---:|---:|---:|
| Prima | Automatiche | 5,75 | 21,42 | 2,24 | 6,94 | 11,50 |
| Prima | Spente | 7,17 | 24,93 | 1,93 | 5,69 | 7,31 |
| Prima | Scheduler, profondità 8 | 6,89 | 25,43 | 1,89 | 5,81 | 7,44 |
| Conferma | Automatiche | 6,14 | 25,52 | 1,88 | 8,23 | 16,66 |
| Conferma | Spente | 6,64 | 24,44 | 1,97 | 7,84 | 10,96 |
| Conferma | Scheduler, profondità 8 | 6,95 | 22,86 | 2,10 | 7,71 | 10,12 |

Su dodici risposte il controllo passa da 5,97 a 6,85 tok/s con prefetch spento. Il tempo medio passa da 7,59 a 6,77 s e le letture da 14,08 a 9,13 GiB. Nel secondo gruppo il prefill rallenta del 4,2%. Lo scheduler arriva a 6,93 tok/s e 6,76 s totali, con primo token più lento nella conferma. La scelta locale è disattivare il prefetch nella configurazione standard da 3 GiB. Il vantaggio medio sul tempo totale dello scheduler rispetto a questa scelta è di circa 8 ms. Le impostazioni esplicite dell'utente hanno priorità.

Con il candidato a 3 GiB, senza draft e senza prefetch, il decode si ferma a 6,89 tok/s sul primo gruppo. Con DFlash adattivo e la soglia del modello, un solo giro valido misura 5,70 tok/s e 9,28 GiB di letture per risposta. Non ci sono elementi per rendere DFlash predefinito.

## Correzione del runtime

Il vecchio eseguibile fallisce sul prompt da 799 ID costruito da `open_chat` con i tool e la domanda «Quanto fa 17 più 25?». L'errore è `expert batch has no unheld slot` sia con il prefetch originale sia tenendolo spento. Con gli slot compatti il numero di spazi liberi non basta a stabilire quanti esperti si possano caricare insieme. Se mancano slot della dimensione necessaria, il runtime chiude il lotto e riparte dal primo esperto rimasto. Se tutte le prenotazioni appartengono a richieste future, le rilascia per servire quella corrente.

Il test `tests/check_verify_batch.py --disk-only --memory 3G` sul candidato DFlash corretto confronta CPU e verifica adattiva su due richieste da 126 ID. Con la parte calda ridotta a 3 MiB il test esige scritture e riletture, parità esatta dei token, ripartenza del controllore e pulizia dei file. Tutti i controlli passano.

## Pacchetto attivato sul Mac

Il nuovo link CPU sostituisce `data/builds/Qwen4-Mixed-16G` nello stesso percorso. Contiene la correzione degli slot, senza drafter incorporato e senza riordinamento della testa. Il profilo `model.chat-no-prefetch` contiene `3G` e vale per la chat con disk5 ed esperimenti spenti. Un valore esplicito di `MODEL_PREFETCH` ha la precedenza. Cambiando budget da 3 a 6 e poi a 3 GiB la chat conserva disk5 e riapplica la scelta locale solo al ritorno a 3 GiB. Il binario avviato direttamente non legge questo profilo della chat.

Il payload ha lo stesso SHA-256 `cca88f0310b23735b385cedcee9eab9da80ebeeaad24315a89da60673ebeb575`. Nel rapporto di link cambiano il digest dell'eseguibile e quello della ricevuta QSA rigenerata. Gli hash degli altri artefatti coincidono. Le dimensioni del pacchetto sono 26,32 GB decimali. Il binario è cresciuto di 256 byte.

- I sei testi delle serie `smoke` e `held` riproducono tutti i 204 ID attesi. Il singolo giro con il pacchetto finale misura 7,30 e 7,17 tok/s nel decode e 26,26 e 26,75 nel prefill. Il carico era cambiato. Per stimare il guadagno del solo profilo valgono i confronti alternati sullo stesso eseguibile.
- La serie `spill` confronta il binario precedente e quello finale con 126 ID di ingresso, 18 di uscita e 3 MiB di cache calda. Il risultato coincide. Entrambi emettono 179 scritture (24.011.776 byte) e 310 letture (41.584.640 byte) sulla KV. Il test usa una directory dedicata.
- Dopo lo scambio atomico il modello compare una sola volta in `c2si chat --list`. Con lo stesso prompt da 799 ID della riproduzione, la chat completa 12 token. Il prefill impiega 9,05 s e il decode 2,00 s. È una verifica funzionale. Il binario precedente si interrompeva prima del primo token.
- I controlli comprendono i test della chat, la verifica di compilazione del runtime, i test nativi di I/O degli esperti, politica di draft, residenza, cache DFlash, group32, Hyper, DeltaNet e QSA, i test delle rotte, il controllo della roadmap e `git diff --check`. Restano da verificare conversazioni lunghe e consumo energetico.
