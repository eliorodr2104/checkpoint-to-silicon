# Precisione del drafter, esperti residenti e prefill su M4

Prova del 17 dicembre 2026 su Qwen4-Mixed-16G, M4 con 16 GiB. Estende il [confronto iniziale](qwen4-dflash2-m4.md). Il file [dati](qwen4-draft-precision-m4.json) contiene le impronte dei pacchetti di prova, i risultati per dominio e le misure degli eseguibili.

## Spazio e condivisione

Per ogni tensore BF16 di [DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8) ho confrontato tipo, dimensioni e SHA-256 dei byte con i tensori corrispondenti nei 33 shard originali del target. Tutti gli 81 tensori del drafter sono distinti. Fra i 202 tensori target candidati per tipo e forma, nessuno coincide. Il controllo riguarda tensori interi nella rappresentazione originale, senza permutazioni o fattorizzazioni.

Embedding e testa Q4 vengono letti dallo stesso payload del target. I cinque stati intermedi alimentano la proiezione del drafter. I suoi K/V richiedono proiezioni proprie e una cache separata. In particolare la larghezza della testa di attenzione è 128 nel drafter e 256 nel target. Le tabelle del selettore di rango 256 descrivono relazioni fra candidati e predecessori. Sostituirle con righe della testa di uscita di larghezza 2048 cambierebbe la funzione appresa.

| Formato | Tabelle | FFN dei cinque strati | Totale drafter | Risparmio |
|---|---:|---:|---:|---:|
| Precedente | 128,83 MiB | 101,25 MiB | 290,71 MiB | – |
| Q4 | 68,20 MiB | 101,25 MiB | 230,08 MiB | 60,63 MiB |
| Q3 | 68,20 MiB | 78,75 MiB | 207,58 MiB | 83,13 MiB |
| Ternario | 68,20 MiB | 56,25 MiB | 185,08 MiB | 105,63 MiB |

Tutti i nuovi formati mantengono le proiezioni Q/O a 4 bit, K/V, proiezione degli stati, proiezione del selettore e proiezioni della convoluzione a 8 bit. Le tre matrici gate, up e down cambiano insieme. La scala FP16 pesa mezzo bit per parametro. Q3 rappresenta da −3 a 3, il ternario usa due bit per −1, 0 e 1. Entrambi adattano la scala ai valori del gruppo con quattro passaggi ai minimi quadrati. Il kernel NEON scompatta un gruppo alla volta. Le dimensioni in tabella includono le scale e si riferiscono ai byte aggiunti al payload. La RAM complessiva dipende anche da cache, buffer e slot degli esperti.

## Verifica delle proiezioni del target

Per ciascuno dei cinque corpora test ho scelto dieci frammenti di 2500 caratteri, con indici iniziali `(2*j+1)*(len(text)-2500)//20`, per j da 0 a 9. Per l'italiano ho unito con uno spazio le righe `# text = ` private del prefisso. Ogni frammento è stato tokenizzato senza token di controllo e troncato a 256 ID. Le 50 sequenze sono distinte. Ogni confronto usa 255 predizioni del token successivo condizionate sugli stessi prefissi reali. Il bootstrap appaiato ricampiona dieci frammenti per dominio con reinserimento, 10000 volte, con seme 274. L'intervallo riguarda questi corpora e questa procedura di campionamento.

Il controllo e il candidato usano il medesimo link Q3, drafter disattivato, QSA attiva, 6 GiB e otto thread. `MODEL_HYPER_MIXED` abilita 22 proiezioni Q4 e 138 Q8, conservando il prefisso BF16 nello stesso file. La configurazione è quella dell'esperimento iniziale. Il test non misura la correttezza di programmi o soluzioni matematiche generate.

| Dominio | NLL BF16 | NLL mista | Variazione | Top-1 corretti in più |
|---|---:|---:|---:|---:|
| Inglese | 2,24058 | 2,23985 | −0,00073 | +1 |
| Italiano | 3,24897 | 3,24836 | −0,00060 | +10 |
| Codice | 1,45655 | 1,45792 | +0,00136 | +12 |
| Matematica | 1,29056 | 1,29059 | +0,00003 | −2 |
| Ragionamento | 2,01910 | 2,00281 | −0,01629 | +8 |
| Totale | 2,05115 | 2,04791 | −0,00325 | +29 |

La NLL è la perdita logaritmica media in nat per token, più bassa è meglio. L'intervallo bootstrap al 95% della variazione complessiva va da −0,00888 a +0,00235. La perdita peggiora in 23 frammenti su 50. Il vantaggio medio dipende quasi tutto dal ragionamento. Sul codice, il numero di primi classificati corretti aumenta mentre la perdita peggiora leggermente. I due indicatori misurano proprietà diverse. I dati non dimostrano né superiorità né equivalenza entro un margine prefissato.

## Protocollo delle misure

I tre link sperimentali seguono il [comando iniziale](qwen4-dflash2-m4.md#riproduzione) con `--hyper mixed`, senza Metal, aggiungendo `--dflash-format q4`, `q3` o `ternary`. In ogni eseguibile c'è una sola copia delle matrici del drafter. Le metriche di velocità tengono disattivate le proiezioni miste del target per isolare le differenze del drafter. L'originale BF16 e i 318 MiB di alternative restano conteggiati. I confronti sono tra controllo e trattamento dello stesso eseguibile.

L'opzione `MODEL_DRAFT_RESIDENCY=1` usa le frequenze di calibrazione e controlla per ogni esperto la presenza nel prefisso mappato o negli slot. Stima la probabilità p con la frequenza relativa nello strato moltiplicata per il massimo top-k, limitata a 1. Per un blocco di T righe il contributo di un esperto assente è la dimensione da leggere per `1-(1-p)^T`. Il limite confronta il costo per token emesso stimato con quello di una riga, aggiornando la probabilità di accettazione per posizione. Due osservazioni iniziali per posizione e un tentativo ogni 16 passi permettono di rivalutare profondità ritenute costose. Le scelte reali degli esperti possono essere correlate e la stima non anticipa le espulsioni dagli slot. Questa opzione non forza il routing né scarta esperti.

La velocità del prefill divide i token in ingresso per il tempo di prefill. La velocità di decode esclude il primo token di risposta. Il tempo al primo token è la mediana dal momento della scrittura della richiesta a quello di lettura del primo ID. Il totale somma i tempi misurati dal client fino alla ricezione delle metriche finali. I byte degli esperti riguardano il decode e includono eventuali letture servite dalla cache del sistema.


## Risultati per richiesta e per fase

Le colonne con due valori riportano prima il controllo CPU e poi la stessa configurazione con DFlash2. Tutte le coppie hanno prodotto gli stessi ID fra controllo e verifica speculativa. I confronti principali usano NEON. In entrambe le configurazioni la soglia per la ricorrenza diretta DeltaNet è 8. Il precedente esperimento usava la soglia predefinita e tre delle quattro sequenze sono diverse fra le campagne. Non si può attribuire la variazione di accettazione fra campagne alle sole tabelle del selettore.

| GiB | Variante | Prefill tok/s | Primo token ms | Decode tok/s | Totale s | Accettati / proposti |
|---:|---|---:|---:|---:|---:|---:|
| 6 | Q4 | 46,11 / 43,45 | 2952 / 3128 | 13,15 / 9,93 | 21,06 / 24,83 | 57 / 139 |
| 6 | Q3 | 48,09 / 41,82 | 2768 / 3090 | 13,41 / 8,51 | 20,39 / 27,39 | 51 / 150 |
| 6 | Ternario | 43,95 / 49,32 | 3157 / 2712 | 11,44 / 10,63 | 23,04 / 22,54 | 52 / 149 |
| 6 | Q3 con limite | 46,49 / 49,77 | 2825 / 2672 | 13,08 / 12,99 | 21,02 / 20,32 | 4 / 16 |
| 8 | Q4 | 51,20 / 55,40 | 2528 / 2371 | 18,73 / 15,13 | 17,09 / 17,88 | 57 / 139 |
| 8 | Q3 | 54,33 / 53,91 | 2425 / 2460 | 19,68 / 14,77 | 16,17 / 18,34 | 51 / 150 |
| 8 | Ternario | 51,66 / 53,59 | 2475 / 2507 | 16,92 / 14,22 | 17,71 / 18,72 | 52 / 149 |
| 8 | Q3 con limite | 52,93 / 55,83 | 2458 / 2330 | 17,34 / 18,43 | 17,28 / 16,33 | 4 / 16 |
| 6 | Ternario con prefill SME | 56,62 / 56,35 | 2353 / 2378 | 13,64 / 11,16 | 18,56 / 20,63 | 51 / 145 |
| 6 | Q3 con target misto | 49,77 / 47,16 | 2678 / 2883 | 15,04 / 13,48 | 19,02 / 20,57 | 61 / 131 |

Le differenze di prefill tra formati sono sensibili all'ordine di esecuzione. Il drafter raccoglie gli stati durante il prompt, ma inizia a proporre solo dopo il primo token del target. Una singola coppia col prefill più breve non dimostra che la speculazione acceleri il prefill. Con SME sul link ternario a 6 GiB entrambi i processi hanno usato 2723 gruppi di esperti per le quattro richieste calde. La prova SME usa la soglia 16, con decode SME disattivato. La parità è verificata rispetto al controllo con lo stesso prefill.

Con Q3 il limite ha ridotto le letture da 18,80 a 12,63 GiB a 6 GiB, e da 8,11 a 5,12 GiB a 8 GiB. La CPU semplice legge 11,53 e 4,58 GiB. A entrambi i budget il limite è intervenuto 116 volte su 116 controlli. Restano 12 verifiche, con 4 proposte accettate su 16. La stima assoluta dei byte è troppo alta. A 6 GiB la somma delle stime dei blocchi sui soli passi controllati è 34,38 GiB contro 12,63 GiB letti nell'intero decode. La prossima calibrazione dovrebbe usare le co-occorrenze osservate e il tempo di attesa esposto.

### Ripetizione a ordine inverso

A 8 GiB ho ripetuto il confronto Q3 con limite in ordine CPU, drafter, drafter, CPU. I quattro tempi sono 29,056, 15,897, 16,975 e 17,113 secondi. Il prefill dà rispettivamente 33,51, 56,70, 57,53 e 52,67 token/s e il decode 9,56, 19,26, 16,20 e 17,89 token/s. I due controlli CPU leggono entrambi 4,584 GiB e i due giri con drafter 5,118 GiB. La forte variabilità del controllo e il cambio di segno del confronto di decode impediscono di concludere che il drafter acceleri il modello. Nel secondo giro il totale cambia di soli 138 ms su quattro richieste.

### Come ripetere

Nel JSON ogni chiave di bench indica formato, GiB, profondità, limite di residenza, prefill SME e proiezioni miste (gli ultimi tre sono interruttori). Si usano i file 0, 5, 10 e 15 generati con la procedura del rapporto iniziale. Ogni processo scarta una richiesta di riscaldamento. Le quattro richieste calde contano 536 token in ingresso e 128 in uscita, di cui 124 dopo il primo. Un giro per configurazione e altri due per il confronto in ordine inverso, in tutto 24 processi. Non sono state misurate le energie in questa seconda campagna.

```sh
export MODEL_THREADS=10 MODEL_KV=0 MODEL_PREFETCH=0 MODEL_PLE_PREFETCH=0 MODEL_QSA=1
export MODEL_DRAFT_REPAIR=1 MODEL_DELTANET_DIRECT_TOKENS=8 MODEL_PREFILL=neon
export MODEL_DRAFT_RESIDENCY=0 MODEL_HYPER_MIXED=0
python3 -B tools/mtp_bench.py "$OUT/model" 6G 32 1 df2 "$WORK/0.ids" "$WORK/5.ids" "$WORK/10.ids" "$WORK/15.ids"
```

Per il confronto in ordine inverso usare il link Q3, 8G, due giri e MODEL_DRAFT_RESIDENCY=1. Per il prefill SME usare MODEL_PREFILL=cpu sul link ternario compilato dopo l'aggiunta del supporto SME. Il benchmark imposta MODEL_SME_TOKENS=16 e MODEL_SME_DECODE=0. Per la validazione sui 50 testi usare il comando seguente con il link Q3 e i due valori di MODEL_HYPER_MIXED. Ogni riga del file di input contiene il numero di ID seguito dagli ID.

```sh
for H in 0 1; do
  MODEL_THREADS=8 MODEL_MEMORY=6G MODEL_PREFILL=cpu MODEL_DECODE=cpu MODEL_DRAFT=0 \
  MODEL_SKIP=0 MODEL_LOCK=0 MODEL_REUSE=0 MODEL_GENERATED_Q4=0 MODEL_HYPER_MIXED=$H \
  MODELC_SCORE_GROUP_ROWS=10 "$OUT/model" score < "$WORK/validation.ids"
done
```
