# Qwen4 su M4 · Riuso dei turni, esperti e prefill

18 dicembre 2026. [Registro di 86 richieste](qwen4-turn-cache-m4.json) e [controllo precedente](qwen4-disk5-m4.md). Il pacchetto installato rimane invariato. Tutte le prove usano disk5, con KV5 e spill nella directory privata del test. I due link temporanei usano lo stesso lower del modello installato. Il link CPU con supporto Metal conserva il payload originale. Il secondo integra DFlash2 ternario e la testa Q4 riordinata. I confronti sono interni allo stesso pacchetto.

## P0 · Tempo al primo token con 3 GiB

| Seconda richiesta | ID riusati | Senza riuso | MODEL_REUSE=turn | Riduzione |
|---|---:|---:|---:|---:|
| Template della chat, 820 ID | 799 | 8,952 s | 1,182 s | 86,8% |
| Continuazione controllata, 827 ID, giro 1 | 806 | 9,405 s | 1,291 s | 86,3% |
| Stessa prova in ordine inverso | 806 | 9,287 s | 1,278 s | 86,2% |
| Richiesta identica, 827 ID | 827 | 9,032 s | 0,026 s | 99,7% |

Il template con gli strumenti viene da `open_chat`. La prima domanda è «Quanto fa 17 più 25?». Il secondo input inserisce come risposta di riferimento «42» e aggiunge «E se aggiungo 8?». Il primo giro genera solo 4 token, quindi il secondo riparte dal checkpoint del prompt. Il ripristino costa 25,7 ms, inclusi nel prefill. I 16 ID in uscita coincidono. La generazione dopo il primo token costa 186,4 contro 185,3 ms/token. Il primo prompt costa 8,56 contro 8,94 s in questa coppia. Il picco RSS del processo è 2,94 contro 2,92 GiB.

La continuazione controllata aggiunge ai 799 ID gli 8 ID effettivamente generati e i primi 20 ID del testo 5 della raccolta. Lo stato terminale copre 799 + 7 ID. Il giro inverso usa lo stesso input. Anche qui coincidono tutti gli ID. Queste prove misurano il processo `serve` dopo riscaldamento. La cache calda standard di 1 GiB basta per i record KV di questi esempi. Il test separato con 3 MiB forza letture e scritture.

### Comportamento e limiti

- `MODEL_REUSE=turn` riprende lo stato terminale se il prefisso coincide. In alternativa ripristina un solo checkpoint privato del prompt, con DeltaNet, PLE, somme QSA e anello delle chiavi. Il file senza nome pesa 68.812.892 byte in questa build. Lo spazio di lavoro temporaneo rientra nel budget. Le pagine KV restano nello store disk5. Una divergenza precedente al checkpoint richiede il ricalcolo.
- `MODEL_REUSE=aligned` conserva solo i blocchi completi prima dell'ultimo token. Il test con 1.024 ID condivisi riproduce gli ID del prefill completo. Per input brevi il beneficio è nullo. Con `turn` la diversa suddivisione in blocchi può cambiare arrotondamenti e quantizzazione delle chiavi. La parità osservata vale per i casi provati.
- La chat accetta le due modalità su binari che dichiarano `disk5_turn_reuse` e con i draft spenti. Il default resta `MODEL_REUSE=0`. La prova richiede un nuovo link, CPU greedy, memoria limitata e stato compatibile. Le richieste incompatibili ripartono dal calcolo completo.

## P0 · Località degli esperti

Il lower con `MODELC_EXPERT_ORDER=locality` raggruppa gli esperti dello stesso layer in fasce di otto ranghi di frequenza. Le fasce intere mantengono lo stesso insieme di esperti. Per dare priorità alle coattivazioni, generare il profilo con `python3 tools/draft_routes.py --expert-order order.bin LOWER IDS TRACE [IDS TRACE ...]` e impostare anche `MODELC_EXPERT_LOCALITY=order.bin` durante il lower. Il compilatore controlla dimensioni, frequenze, formati e appartenenza alla fascia. `MODEL_EXPERT_PAIR=1` raggruppa le letture adiacenti con preadv e separa il padding dalle matrici. Il secondo esperto deve essere utilizzabile senza espansione ternaria.

Quattro catture da 144 ID con 128 di prefill, righe 1, 33, 65 e 97 di calibration.ids, addestrano l'ordine. Sulla riga 129 esclusa, per ciascun token e layer si ordinano gli esperti per offset e si contano coppie disgiunte consecutive. Su 46.080 accessi si passa da 0 a 3.138 coppie per fascia e 4.055 con le coattivazioni. È una stima delle opportunità prima di residenza e cache. Il pacchetto già abbassato a pesi interlacciati ha registrato zero coppie. La gestione dei 10 KiB di padding è stata aggiunta dopo il primo link e verificata su fixture. Resta da cronometrare il nuovo layout fisico su un lower completo.

## P1 · Decode e letture degli esperti

| Budget | Installato, ms/token | Solo slot dinamici, ms/token | Variazione dei byte letti | Link con drafter inattivo, ms/token | Slot e recenza, ms/token | Variazione dei byte letti |
|---|---:|---:|---:|---:|---:|---:|
| 3 GiB | 134,65 | 130,30 | −5,2% | 147,28 | 140,29 | −7,3% |
| 6 GiB | 61,63 | 57,14 | −10,8% | 53,45 | 51,56 | −19,3% |
| 8 GiB | 45,70 | 50,43 | +0,9% | 46,52 | 44,30 | −6,8% |

Ogni coppia usa due testi di 48 ID e 24 uscite. Sul modello installato si usano italiano e matematica, sul secondo codice e ragionamento. `MODEL_SLOTS=10240` chiede il massimo per questa tabella. Il runtime limita gli slot al budget e lascia un prefisso residente minimo. `MODEL_EXPERT_RECENT=1` pesa i percorsi effettivi per età del token, con decadimento più rapido quando la cache contiene pochi giri. La sola recenza peggiora i tempi a tutti e tre i budget. Anche `MODEL_EXPERT_COST=1`, che pondera le classi di slot per costo di ricarica, cambia di poco le letture. Nessuna promozione generale. Il caso da 6 GiB merita repliche con ordine inverso.

### DFlash2 a 6 GiB

Con `MODEL_DFLASH_AUDIT=1` si misurano i candidati alle scale 0, 50, 100, 150 e 200 per cento per ogni profondità, solo fino al primo disaccordo col target. Sui testi 0, 5 e 15 le scelte corrette sono 38, 40, 44, 46 e 37 su 77. Il 150% è selezionato prima della verifica separata su 10 e 20.

| Configurazione | Draft accettati | Decode ms/token | Letture logiche GB |
|---|---:|---:|---:|
| Diretta sullo stesso link | 0 | 53,45 | 2,398 |
| Profondità 2 e scala 100 | 22 | 59,87 | 4,081 |
| Profondità 2 e scala 150 | 20 | 68,39 | 4,558 |
| Profondità per confidenza e scala 150 | 17 | 54,41 | 3,187 |

Tutti gli ID coincidono. Le proposte del drafter con confidenza costano in totale 138 ms per le due richieste. La verifica e le letture aggiuntive rimangono rilevanti. La calibrazione del selettore è una ricerca di scala sulle attivazioni, senza addestrare pesi nuovi.

## P2 · Prefill a 3 GiB

| Percorso | Codice, 180 ID | Chat, 799 ID |
|---|---:|---:|
| CPU NEON | 2,934 s | 8,993 s |
| CPU SME | 2,819 s | 7,654 s |
| CPU SME con QSA | 3,011 s | — |
| Metal QK con QSA | 2,967 s | 7,408 s, ritorno CPU |
| Metal BF16 tiled | 3,163 s | 7,274 s, copertura parziale |
| Metal Hyper | 5,407 s | 10,581 s |

Il runtime accetta `MODEL_PREFILL=hybrid` con disk5 nei link compatibili, mantenendo decode CPU. QK Metal usa le chiavi FP16 contigue nei primi due gruppi da 128. Si osservano 10 comandi a 180 ID e zero a 799. La prova breve con QSA attiva non misura il vantaggio della selezione sparsa su contesti lunghi. BF16 invia 280 e 120 comandi. I primi 8 ID di BF16 e QK coincidono con SME sui rispettivi casi. SME diverge da NEON. Hyper diverge da SME e la misura Hyper si sovrappone parzialmente a una verifica. Nessun cambio del default.

## Riproduzione e limiti

Il JSON riporta le variabili MODEL_ senza prefisso. Ogni processo scarta una richiesta di riscaldamento di 8 ID e 2 uscite. I testi vengono da `tools/route_study/prompts.py` agli indici 0, 5, 10, 15 e 20. Si sommano i millisecondi di decode e si dividono per le uscite effettive dopo il primo token. I byte sono richieste logiche di esperti, distinte dal traffico fisico SSD. I tempi delle serie brevi sono indicativi. Una sonda Metal si è sovrapposta alla prova del costo a 6 GiB. Mancano misure di energia, distribuzioni di latenza e validazione estesa della qualità.

Controlli sui link temporanei, con CODE_IDS un prompt di codice contato da 180 ID e una directory di lavoro scrivibile.

```sh
python3 -B tests/check_turn_cache.py "$CPU_MODEL" "$CODE_IDS" --memory 3G
python3 -B tests/check_verify_batch.py "$DF_MODEL" "$CODE_IDS" --memory 3G --disk-only
```

Entrambi passano, compresi spill forzato, riavvio del controllore, QSA accesa e spenta per il riuso e parità greedy per la verifica. I link temporanei non vengono distribuiti.
