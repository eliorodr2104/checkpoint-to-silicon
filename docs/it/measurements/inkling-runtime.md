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
