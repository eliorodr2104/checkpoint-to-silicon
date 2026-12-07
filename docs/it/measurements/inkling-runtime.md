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

Le dimensioni comprendono eventuale allineamento. Il numero statico di istruzioni serve per valutare la dimensione del codice. Per attribuire i cicli o i miss della cache istruzioni servono contatori durante l’esecuzione. Nella fixture NEON restringere il dispatch alle larghezze necessarie ha portato il codice da 154.984 a 57.396 byte con 540.672 byte di output identici. La prova A/B sul modello isola questo effetto da I/O, pesi e scheduling. [CMP-KERNEL-IR](../../roadmap/compiler.md#cmp-kernel-ir) · [MODEL-ABLATION](../../roadmap/models.md#model-ablation)

## Riprodurre l’ispezione

Sul binario conservato, `xcrun llvm-objdump --section-headers "$bin"` mostra le sezioni, `nm -n "$bin"` ordina i simboli e `xcrun otool -tvV "$bin"` mostra le chiamate arm64. La directory locale `data/builds/inkling-4g/qualification-runtime/` contiene i risultati originali in `q4.json`, `memory-6g-8g.json` e `memory-6g-8g-generation.json`. I prefissi SHA-256 sono `7675152e50e6af40` per l’eseguibile e `632a561fce5cf339` per gli esperti. [Strumento di confronto](../../../tools/bench_ablation.py)
