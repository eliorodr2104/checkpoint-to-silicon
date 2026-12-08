# Perché Inkling rallenta quando riduciamo la RAM

[English](../../measurements/inkling-runtime.md) · [Español VE](../../es-VE/measurements/inkling-runtime.md)

Il confronto usa il binario M4 della revisione `be21cb8`. A ciascun limite riparte un processo con gli stessi pesi, gli stessi token, quattro thread CPU, prefill NEON e cache KV FP16. Drafting, skip e riuso del prompt sono disattivati. La tabella riporta mediane di quattro osservazioni. Il sistema operativo gestisce normalmente la cache dei file.

| Limite runtime | Prefill, tok/s | Decode, tok/s | GB richiesti agli esperti, prefill / decode | Attesa sul thread principale, prefill / decode |
|---:|---:|---:|---:|---:|
| 4 GiB | 11,01 | 5,19 | 4,279 / 10,053 | 1.137 / 2.296 ms |
| 6 GiB | 15,32 | 8,96 | 2,937 / 5,024 | 722 / 1.018 ms |
| 8 GiB | 17,96 | 15,02 | 2,393 / 2,009 | 553 / 322 ms |

Ogni richiesta fa il prefill di 16 token e segue una continuazione imposta di 16 passi. A 4 GiB, dei 3,08 secondi di decode circa 2,30 sono trascorsi aspettando gli esperti. A 8 GiB l’attesa occupa circa 0,32 secondi su 1,07. I campioni a 4 GiB provengono da una sessione diversa. Carico e ordine delle prove sono controllati meglio nel confronto diretto fra 6 e 8 GiB.

Nella generazione greedy separata, un prompt italiano di 29 token ha generato 32 token, compreso il primo prodotto dal prefill. A 6 GiB ha raggiunto 17,44 tok/s in prefill e 10,89 in decode. A 8 GiB ha raggiunto 22,03 e 16,15 tok/s. Nei 31 passi di decode il runtime ha richiesto rispettivamente 7,301 e 3,088 GB di esperti. Il contatore misura byte logici richiesti al file. Per misurare i byte effettivamente letti dalla NAND serve strumentazione diversa. [Protocollo e prove precedenti](../../measurements/evidence.md#retained-inkling-runtime-comparisons)

## Dal router all’attesa

1. Il router sceglie un esperto. Se il suo intervallo di pesi è ancora nel prefisso residente o in uno slot pronto, il calcolo può leggerlo. Tornando a una layer condivisa, il loop può chiedere un esperto già espulso durante una visita intermedia.
2. Quando manca, `_read_slot` chiama `_dispatch_async` a `0x100072900`. Il blocco accodato chiama `_pread` a `0x10007294c` sui byte compressi del file. Per un esperto ternario va completata anche l’espansione prima di segnalare che lo slot è pronto.
3. Quando il calcolo raggiunge quello slot, `_expert_wait` può sospendersi su `_os_sync_wait_on_address` a `0x100006a7c`. Anticipare la lettura può coprirne una parte col calcolo. Scegliere l’esperto sbagliato può consumare byte e cacciare uno slot utile. Per verificare l’effetto occorre confrontare attese, letture e token con gli stessi pesi. [RUN-EXPERT-LOCALITY](../../roadmap/runtime.md#run-expert-locality)

## Che cosa contiene il binario

La sezione eseguibile `__text` occupa 524.280 byte. I pesi integrati occupano 947.775.744 byte e il file degli esperti 9.951.903.744. I 242.030.600 byte virtuali di `__bss` descrivono spazio di indirizzamento. Per conoscere la RAM residente bisogna misurare il processo durante la richiesta.

| Simbolo | Byte fino al simbolo successivo | Lavoro |
|---|---:|---|
| `_quant_rows_at` | 120.472 | Seleziona le varianti affine per larghezza, blocco e residui. Contiene 10.416 istruzioni statiche USDOT. |
| `_fused_unit` | 53.936 | Calcola le proiezioni fuse affidate a un’unità del pool. |
| `_sme_dequant` | 48.996 | Prepara gli operandi SME a partire dai formati compressi. |
| `_table_rows` | 48.856 | Esegue le proiezioni a tabella. |
| `_block_run` | 43.300 | Esegue il programma di operazioni emesso per il blocco. |

Le dimensioni comprendono eventuale allineamento. Il numero statico di istruzioni serve per valutare la dimensione del codice. Per attribuire i cicli o i miss della cache istruzioni servono contatori durante l’esecuzione. Nella fixture NEON restringere il dispatch alle larghezze necessarie ha portato il codice da 154.984 a 57.396 byte con 540.672 byte di output identici. Per misurare la maschera delle larghezze su Inkling serve un nuovo lowering e un confronto A/B a pesi invariati. [CMP-KERNEL-IR](../../roadmap/compiler.md#cmp-kernel-ir) · [MODEL-ABLATION](../../roadmap/models.md#model-ablation)

Per misurare separatamente il dispatch e la memoria temporanea, genera un nuovo driver generale con `MODELC_BLOCK_PROGRAM=1 MODELC_MEMORY_PLAN=1`. `info` espone `block_program_available` e `workspace_plan_available`. `MODEL_BLOCK_PROGRAM=0` seleziona le chiamate dirette e `1` l’interprete. Con `MODEL_REUSE_WORKSPACE=0` entrambi usano il pool senza pianificazione. Con `1` usano gli stessi slot assegnati dal compilatore. Cambia un solo controllo per confronto ABBA e mantieni fissi pesi, ID di input e limite di memoria. Le misure del binario conservato precedono questa configurazione. [MODEL-ABLATION](../../roadmap/models.md#model-ablation)

## Riprodurre l’ispezione

Sul binario conservato, `xcrun llvm-objdump --section-headers "$bin"` mostra le sezioni, `nm -n "$bin"` ordina i simboli e `xcrun otool -tvV "$bin"` mostra le chiamate arm64. La directory locale `data/builds/inkling-4g/qualification-runtime/` contiene i risultati originali in `q4.json`, `memory-6g-8g.json` e `memory-6g-8g-generation.json`. I prefissi SHA-256 sono `7675152e50e6af40` per l’eseguibile e `632a561fce5cf339` per gli esperti. [Strumento di confronto](../../../tools/bench_ablation.py)

## Relink a pesi invariati sul M4

Il runtime alla revisione `8b828e1` è stato collegato in 13,83 secondi. Il picco RSS campionato del gruppo è stato 1.947 MiB con limite di compilazione di 4 GiB. Nei due eseguibili coincidono i 947.775.744 byte dei pesi integrati e i 9.951.903.744 byte degli esperti. Il nuovo eseguibile occupa 955.950.496 byte. La sezione di codice macchina passa da 524.280 a 530.764 byte. Lo schedule conservato precede sia la maschera delle larghezze NEON sia i piani a bit diversi per proiezione.

Ogni freccia confronta il binario conservato alla revisione `be21cb8` con il relink nello stesso blocco ABBA. Ogni numero è la mediana di due richieste cronometrate per binario dopo un riscaldamento per configurazione. Ogni richiesta avvia un processo nuovo. Il decode fisso segue 16 token di continuazione dopo 16 token di prompt. La generazione greedy parte da un prompt italiano di 29 token ed emette gli stessi 32 token, compreso il primo prodotto dal prefill. Il picco RSS del gruppo copre il confronto A/B a quel limite. Il JSON conserva le quattro richieste cronometrate e i controlli di parità.

| Limite runtime | Prefill fisso, tok/s | Decode fisso, tok/s | Prefill greedy, tok/s | Decode greedy, tok/s | Picco RSS del gruppo, MiB |
|---:|---:|---:|---:|---:|---:|
| 4 GiB | 10,96 → 11,05 | 5,16 → 5,15 | 12,95 → 13,01 | 6,15 → 6,00 | 3405 |
| 6 GiB | 15,27 → 15,31 | 8,99 → 8,96 | 17,27 → 17,27 | 10,70 → 10,56 | 5372 |
| 8 GiB | 17,83 → 17,87 | 14,04 → 13,84 | 22,04 → 22,14 | 16,10 → 16,18 | 7233 |

A 4 GiB entrambi i binari hanno richiesto circa 10,06 GB di letture degli esperti nella continuazione fissa e hanno passato circa 2,33 s ad attenderli. A 8 GiB hanno richiesto circa 2,01 GB. Sul decode breve le piccole differenze fra runtime sono dello stesso ordine della variabilità osservata. L’energia per richiesta include avvio, prefill e decode. Il contatore GPU copre tutto il sistema e quelli CPU, ANE e DRAM richiedono un campione PMGR attivo. L’eseguibile originale ha superato il gate indipendente sui cinque domini. Il confronto del relink verifica i logit su sequenze fisse e i token generati in greedy. [Gate sui testi riservati](../../measurements/evidence.md#full-held-out-inkling-gate)

### Quanto conta la profondità di prefetch ai diversi limiti di RAM?

| Confronto a pesi invariati | Prefill, tok/s | Decode, tok/s | GB letti per gli esperti nel decode |
|---|---:|---:|---:|
| Decode fisso, 4 GiB, prefetch 8 → 2 | 10,64 → 10,96 | 5,11 → 5,30 | 10,06 → 7,57 |
| Greedy, 4 GiB, prefetch 8 → 2 | 12,89 → 12,89 | 6,35 → 6,90 | 14,90 → 10,96 |
| Decode fisso, 4 GiB, prefetch 0 → 2 | 10,49 → 10,87 | 5,46 → 5,65 | 7,50 → 7,57 |
| Decode fisso, 4 GiB, adattamento spento → acceso con profondità 2 | 10,92 → 10,96 | 5,71 → 5,55 | 7,57 → 7,57 |
| Prefill di 128 token, 6 GiB, epilogo SME sui worker spento → acceso | 35,49 → 35,37 | 10,08 → 10,13 | 2,03 → 2,02 |
| Prefill di 128 token, 4 GiB, runtime precedente → relink (NEON) | 28,51 → 28,55 | 5,45 → 5,47 | 4,71 → 4,71 |
| Greedy, 6 GiB, prefetch 8 → 2 | 15,81 → 17,25 | 10,65 → 11,36 | 7,31 → 5,03 |
| Greedy, 8 GiB, prefetch 8 → 2 | 21,93 → 22,06 | 16,14 → 16,45 | 3,09 → 1,90 |
| Greedy, 4 GiB, prefetch 0 → 2 | 13,05 → 12,17 | 6,81 → 7,03 | 10,87 → 10,96 |

Lo schedule conservato ha tarato la residenza degli esperti con 512 MiB a disposizione. Le impostazioni scelte si applicano sotto 768 MiB. A 4 GiB totali il runtime ha assegnato 2,60 GiB agli esperti, fuori da quell’intervallo. La profondità predefinita è quindi diventata il top-k del router, pari a otto. Ridurre la profondità cambia quando e quanti intervalli compressi si leggono. I pesi e le scelte del router sono identici. In queste prove coincidono il checksum dei logit sulla sequenza fissa e i token generati. Con profondità due, la politica adattiva ha scelto la modalità normale in tutte le 752 decisioni per richiesta. Questo campione lascia aperto il beneficio del cambio di modalità. Nella prova SME il candidato ha eseguito 3.597 batch con softcap per richiesta preservando il checksum. La sua velocità di prefill rientra nella variabilità del controllo. Le due prove lasciano invariato il default generale.

Sul prompt di 29 token, passando da otto a due esperti anticipati il decode mediano è salito dell’8,6% a 4 GiB, del 6,6% a 6 GiB e del 2,0% a 8 GiB. Le letture logiche degli esperti sono scese a tutti e tre i limiti. A 4 GiB il thread principale ha passato 3,03 s in attesa degli esperti durante il decode, contro i precedenti 3,39 s. Ogni confronto comprende due richieste cronometrate per configurazione su un solo prompt. Conversazioni più lunghe possono attivare sequenze diverse di esperti.

Il checksum della sequenza fissa è stato raccolto in richieste di parità separate, per tenere il suo costo fuori dai tempi. Per la generazione greedy il JSON contiene anche l’impronta dei token di ogni richiesta cronometrata. Il contatore energetico PMGR non ha prodotto campioni validi nelle 60 richieste cronometrate.

[Contatori per richiesta, energia, impronte degli output e guard di memoria](../../measurements/inkling-runtime-samples.json)

## Qualifica del runtime a pesi invariati su input riservati

La campagna su M4 ha usato un nuovo eseguibile collegato con il runtime `8c5d1ac` e con gli stessi pesi del core e degli esperti della build originale da 10,91 GB. I digest SHA-256 dei due eseguibili sono diversi. Il gate di qualità completo riguarda l’originale. Il nuovo eseguibile ha riprodotto una riga archiviata per dominio e modalità, senza scarti riportati su NLL, KL e accordo top-1. Sono 2.555 predizioni in prefill e 2.555 in decode un passo alla volta. L’export registra entrambi i digest, gli header conservati e le righe originali. [Gate di qualità completo](../../measurements/evidence.md#full-held-out-inkling-gate) · [Misure per blocco e prove](../../measurements/inkling-native-qualification.json)

### Che cosa cambia riducendo il prefetch da otto a due esperti?

Le prove brevi usano 64 token di prompt da elaborare e 16 token di continuazione forniti. Wiki, codice e ragionamento provengono dalla prima metà dei corpus di validazione, distante dalle righe finali usate per la sensibilità. Ogni cella contiene un blocco ABBA con due processi nuovi e cronometrati per variante e checksum dei logit separati prima e dopo le misure. Il riuso del prefisso e il routing approssimato erano disattivati. I valori sono le mediane per variante. Le letture sono byte logici richiesti dal file degli esperti. L’attesa misura il tempo in cui il thread principale è rimasto fermo in attesa delle letture. Per misurare il traffico fisico dell’SSD servono contatori dedicati.

| Limite RAM | Input di validazione | Decode tok/s | Letture esperti richieste, GB | Attesa esperti, s |
|---:|---|---:|---:|---:|
| 4 GiB | Wiki | 5,59 → 6,12 | 9,15 → 6,85 | 2,09 → 1,86 |
| 4 GiB | Codice | 5,64 → 6,15 | 9,01 → 6,82 | 2,06 → 1,85 |
| 4 GiB | Ragionamento | 5,26 → 5,89 | 9,47 → 7,15 | 2,27 → 1,96 |
| 6 GiB | Wiki | 9,64 → 10,06 | 4,39 → 3,22 | 0,91 → 0,85 |
| 6 GiB | Codice | 9,57 → 10,11 | 4,43 → 3,17 | 0,92 → 0,82 |
| 6 GiB | Ragionamento | 9,55 → 10,07 | 4,73 → 3,37 | 0,92 → 0,85 |
| 8 GiB | Wiki | 15,69 → 15,93 | 1,55 → 1,09 | 0,28 → 0,27 |
| 8 GiB | Codice | 14,46 → 14,96 | 2,00 → 1,34 | 0,35 → 0,32 |
| 8 GiB | Ragionamento | 15,06 → 15,97 | 1,68 → 1,15 | 0,25 → 0,26 |

Per le nove celle, ridurre la profondità ha tagliato le letture logiche del 24–33%. I budget effettivi per gli esperti sono rimasti a 2,60, 4,60 e 6,60 GiB con i limiti totali di 4, 6 e 8 GiB. Ridurre le letture e aumentare il budget degli esperti sono due interventi distinti. Su Wiki a profondità otto, portare il limite da 4 a 8 GiB ha ridotto le letture da 9,15 a 1,55 GB e l’attesa da 131 a 17 ms per token negli stessi 16 passi di decode. Sul ragionamento a 8 GiB, la profondità due ha ridotto i byte mentre l’attesa è salita da 0,25 a 0,26 s per richiesta.

Una prova separata ha fissato la configurazione a 128 slot. Sul codice a 8 GiB, la profondità due ha ridotto le letture da 5,60 a 4,36 GB, mentre l’attesa è aumentata da 1,08 a 1,21 s e il decode è sceso da 8,41 a 8,13 tok/s. Su Wiki allo stesso limite e a profondità due, passare da 128 a 256 slot configurati ha ceduto 0,51 GiB di prefisso residente in cambio di 128 slot attivi in più (120 → 248). Il budget esperti è rimasto a 6,60 GiB e le letture del decode sono passate da 1,60 a 1,50 GB.

Su Wiki e codice a 4 e 6 GiB la politica adattiva ha alternato le modalità normale e ridotta. A 8 GiB le due richieste cronometrate di Wiki sono rimaste in modalità ridotta per tutte le 752 decisioni ciascuna. Nei sei confronti le letture del decode sono scese del 12–28%. Non si sono presentati né lo stato disattivato né il recupero sotto pressione. Il predittore online basato sullo storico di routing ha indovinato 201 previsioni su 286 per richiesta di codice a entrambi i limiti di 6 e 8 GiB. Il decode è passato rispettivamente da 10,12 a 10,07 e da 14,58 a 14,76 tok/s. Le letture sono passate da 3,17 a 3,20 GB e da 1,342 a 1,339 GB. [Località degli esperti e politica adattiva](../../roadmap/runtime.md#run-expert-locality)

### Perché la velocità di prefill differisce tra la prova storica e quella attuale?

La misura storica di 21,5–27,4 tok/s a 1.024 token usava pesi uniformi a 4 bit da 13,99 GB e un budget di 6 GiB per gli esperti mentre il Mac eseguiva altre compilazioni e usava circa 4–4,6 GB di swap. Ora cambiano i pesi a larghezze miste, il prompt, il limite totale, il backend e le condizioni del Mac. Con il nuovo eseguibile, 64 token di Wiki su NEON hanno raggiunto 18,28 e 31,58 tok/s ai limiti totali di 4 e 8 GiB. A 8 GiB il percorso CPU con SME ammessa a 1.024 token ha richiesto circa 8 MB di letture logiche per token di prompt, contro circa 76 MB su 64 token in NEON. Un blocco di prefill più lungo può riutilizzare la lettura di un esperto su più righe. Questo confronto tra carichi non isola l’effetto del relink. Nella prova lunga attuale lo swap è rimasto intorno a 684 MiB durante le misure. [Misure storiche dei modelli a esperti](../../measurements/evidence.md#routed-weights-and-trained-loops)

Sul medesimo input da 1.024 token a 8 GiB, il prefill ha richiesto 11,45 s su CPU con SME ammessa (89,47 tok/s) e 13,19 s nell’ibrido con message gate su Metal (77,63 tok/s). L’ibrido ha inviato 96 comandi a richiesta e ha misurato circa 1,04 s sul dispositivo. Il tempo mediano dell’intera richiesta, compreso l’unico passo di decode, è passato da 11,71 a 13,50 s. I checksum separati sono risultati uguali. Il confronto di riserva NEON/SME è stato saltato perché l’ibrido ha funzionato. Riuso del prefisso, trasferimenti e driver GPU completo hanno criteri di verifica separati. [Roadmap del prefill](../../roadmap/inkling.md#ink-prefill)

Una prova successiva su CPU ha usato lo stesso eseguibile, gli stessi 1.024 token di Wiki e la stessa cache KV FP16. Il prefill ha richiesto 16,35 s con NEON forzato (62,64 tok/s) e 11,45 s con SME abilitata (89,42 tok/s). Il checksum dei logit sulla continuazione fissa è risultato diverso. Il confronto si è quindi fermato prima del blocco cronometrato ABBA. Il guadagno a parità di output resta da dimostrare. [Checksum e tempi delle due modalità](../../measurements/inkling-follow-up.json)

### Che cosa mostrano le altre prove a pesi invariati?

Il blocco ABBA di DSpark ha avviato due server nuovi per variante. Ogni server ha elaborato gli stessi due prompt indipendenti di Wiki e codice. Ogni turno ha generato 32 token senza riuso del prefisso. Il sidecar ufficiale BF16 a profondità tre ha preservato tutti gli output greedy e ha accettato 68 proposte su 168 a ciascun limite. Il decode aggregato è sceso da 9,40 a 0,92 tok/s a 6 GiB e da 14,21 a 1,03 a 8 GiB. Nei quattro turni con draft per ciascun limite, il contatore delle proposte ha totalizzato circa 106 s e quello del contesto circa 4,5 s. I contatori di verifica del modello principale riportano separatamente 26,20 s a 6 GiB e 13,32 s a 8 GiB. La prova dimostra parità su questi turni, con un costo elevato in velocità. [Procedura DSpark nativa](../../../tools/qualify_draft.py)

Nel decode breve su Wiki, passare da quattro a dieci worker ha dato 9,68 → 10,13 tok/s a 6 GiB e 15,82 → 17,66 a 8 GiB. A 6 GiB le prove Q4 generato e cache delle sorgenti dei messaggi hanno mosso il decode di meno di 0,2 tok/s ciascuna. Lo schedule conservato non conteneva il programma a blocchi interpretato, quindi la relativa variante non era disponibile. Sono stati qualificati 30 casi su 32 senza divergenze di output. Il picco RSS campionato con runner e processo nativo è stato di 7.742 MiB. Un solo blocco cronometrato per confronto e l’assenza di misure energetiche lasciano aperti i percentili di latenza, i consumi e la scelta dei valori predefiniti. [Protocollo appaiato](../../../tools/bench_ablation.py) · [Casi, contatori e motivi delle esclusioni](../../measurements/inkling-native-qualification.json)
