# Qwen4 su M4 · Attesa degli esperti e proiezione del prefisso

18 dicembre 2026. Seguito della [prova sul costo delle verifiche](qwen4-verify-traffic-m4.md).
Il [registro delle misure](qwen4-expert-any-m4.json) conserva i digest completi degli input
e degli output, le impostazioni del server e i contatori per richiesta.

## Come cambia il decode

Con `MODEL_EXPERT_READY=1` il gruppo può elaborare subito gli esperti pronti. Se nessuno
è pronto, il thread che coordina il calcolo aspetta il primo della lista. Una lettura
successiva può finire prima e lasciare inutilizzate alcune unità di calcolo.

Con `MODEL_EXPERT_READY=2`, quando rimangono almeno due letture, il thread ricontrolla
gli slot del gruppo sotto lo stesso mutex usato dai lettori per segnare il completamento.
Se nessuno è pronto, si sospende fino a una notifica. Una lettura estranea al gruppo
può svegliarlo, ma il predicato viene ricontrollato prima di usare i dati. Per una singola
lettura resta l'attesa sullo slot. Le somme finali restano in ordine di ID. Un sorpasso
indica che al controllo uno slot successivo era pronto e il primo ancora in attesa.
Include anche i completamenti fra la scansione iniziale e l'acquisizione del mutex.

## Metodo

Due serie con link CPU temporanei, stesso payload del Qwen4 installato, disk5 a 3 GiB,
prefetch spento, testa Q4 compatta, riuso allineato automatico, senza draft. Ciascun
processo `serve` usa le impostazioni di `open_chat` e riceve i quattro prompt con strumenti
della prova precedente, con limite di 24 uscite. Il primo prompt salva lo stato e i
tre successivi riusano 768 ID. L'ordine delle modalità è 1, 2, 2, 1 nella prima serie
e 2, 1, 1, 2 nella replica. Ogni confronto fra scheduler usa lo stesso eseguibile.

Nella replica il runtime salta la proiezione sul vocabolario quando salva il prefisso
allineato interno a un blocco. Il checkpoint contiene solo lo stato. I logits del prompt
arrivano dalla parte finale, che ha almeno due ID. Il percorso `MODEL_REUSE=turn` resta
invariato. Entrambi gli scheduler usano la stessa modifica nella replica. Il confronto
fra serie non isola il suo effetto sui tempi.

## Risultati

| Serie | Modalità | Decode ms/token | Attesa decode ms/token | Primo token iniziale s | Primo token sui riusi s | Risposta media s |
|---|---|---:|---:|---:|---:|---:|
| Prima | 1 | 176,58 | 130,08 | 11,85 | 1,639 | 8,253 |
| Prima | 2 | 173,48 | 125,93 | 10,80 | 1,626 | 7,908 |
| Replica | 1 | 175,50 | 125,96 | 12,10 | 1,625 | 8,281 |
| Replica | 2 | 173,46 | 123,97 | 12,33 | 1,612 | 8,279 |
| Entrambe | 1 | 176,04 | 128,02 | 11,98 | 1,632 | 8,267 |
| Entrambe | 2 | 173,47 | 124,95 | 11,56 | 1,619 | 8,094 |

Per modalità ci sono 16 richieste e 368 passi di decode, esclusi i primi token.
I tempi di risposta vanno dall'invio degli ID alla ricezione delle metriche.
In entrambe le serie gli hash delle uscite coincidono per ciascuno dei quattro input.
I 32 output contengono in totale 768 ID. Le letture logiche degli esperti in decode
ammontano a 149.466.972.160 byte per modalità. Il picco RSS passa da 2.985 a 3.019 MiB.

La modalità 2 ha trovato pronto un altro esperto in 32.980 controlli multipli su
77.535 in decode (42,5%) e in 26.730 su 46.772 in prefill (57,1%). L'attesa media
in decode scende del 2,40%, il tempo per token dell'1,46%. Il numero di gruppi avviati
mentre altre letture sono in corso sale da 68.126 a 142.207 fra prefill e decode.
Questo dato suggerisce di misurare il costo delle due fasi di calcolo per gruppo
prima di decidere se conviene accorpare i completamenti ravvicinati.

Il decode migliora in tre confronti appaiati su quattro e in dieci richieste su sedici.
Il tempo medio di risposta scende del 2,10% aggregato, ma nella replica la differenza
è di soli 1,64 ms su 8,28 s. Il primo token iniziale cambia segno fra le due serie.
Il carico a un minuto varia da 3,75 a 9,03. La modalità 2 resta sperimentale.
Il pacchetto della TUI rimane sulla modalità 1. I nuovi link saltano automaticamente
la proiezione intermedia sul percorso allineato. Alla prima richiesta le chiamate
alla testa passano da 25 a 24 in tutti e quattro i processi della replica, sui riusi
restano 24. Non attribuiamo un guadagno temporale alla sola proiezione evitata.

## Controlli

- `runtime-check`, `test_expert_io`, `test_expert_unpack`, `test_metal_groups` e
  43 test di `tests/test_chat_session.py` superati. Il test Metal usa un simulatore delle chiamate.
- `check_compact_head` di `tests/check_turn_cache.py` superato sul secondo link con
  `MODEL_EXPERT_READY=2` e QSA spenta e accesa. I primi 144 e 148 ID del prompt di codice,
  con sei uscite ciascuno, riusano zero e 128 posizioni. Con il dump attivo, confrontando
  il Qwen installato senza riuso e il candidato con riuso, coincidono gli ID e i file
  dei logits FP32 di fine prompt, 1.986.576 byte per configurazione QSA.
- Controllo separato della traccia con `MODEL_BENCH_DEMAND_TRACE`, che richiede
  `bench` diretto e KV FP16 senza spill. Sui primi 152 ID dello stesso prompt,
  144 di prefill e otto passi di decode, `tools/demand_trace.py` valida 320 visite
  e 1.602 intervalli di attesa. La somma è 755,900 ms contro 755,955 ms nel runtime.
  Questa prova è esclusa dai tempi disk5.
