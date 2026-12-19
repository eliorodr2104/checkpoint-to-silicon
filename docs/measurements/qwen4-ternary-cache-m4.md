# Qwen4 su M4 · drafter ternario integrato, cache e attese degli esperti

Prova del 17 dicembre 2026 su M4 con 16 GiB. Il [registro](qwen4-ternary-cache-m4.json) conserva digest, contatori e tempi. Il [confronto delle precisioni](qwen4-draft-precision-m4.md) contiene i risultati Q4, Q3 e ternario e la ricerca di pesi identici fra i due checkpoint.

## Cosa si condivide

Il linker incorpora DFlash2 nel payload di Qwen4. Il drafter aggiunge 194.073.600 byte (185,08 MiB). La quantizzazione ternaria riguarda gate, up e down dei cinque strati FFN. Le tabelle del selettore sono Q4, le altre proiezioni usano Q4 o Q8. La testa di uscita e gli embedding del target restano unici. Il modello continua a usare i propri file di esperti e PLE. Entrambi i link hanno lo stesso SHA-256 per il payload, per gli esperti e per PLE. Cambiano il codice e la presenza della tabella di calibrazione. Il controllo contiene il runtime della prova precedente senza le proiezioni opzionali Hyper. Le misure usano QSA e prefill SME con decode NEON.

Il target emette cinque stati intermedi. Ora ogni stato entra direttamente nel formato di ingresso della proiezione del drafter. I confini dei gruppi da 32 elementi coincidono con quelli dei cinque vettori. Per ciascun gruppo il runtime conserva 32 codici INT8 e una scala FP32. Dopo la proiezione e la normalizzazione, le dieci matrici K e V leggono la stessa attivazione impacchettata una sola volta. I loro pesi e le uscite sono distinti.

Condividere direttamente le righe K/V del target cambierebbe la funzione appresa. Le teste del target hanno larghezza 256, quelle di DFlash2 128. Il drafter proietta una combinazione dei cinque stati in ogni strato e usa le proprie normalizzazioni e rotazioni. Tagliare le teste non risolve queste differenze. L'esperimento conserva in FP16 solo le K/V confermate del drafter. Le righe temporanee del blocco restano in FP32. Ogni proposta passa ancora per la verifica del target.

Una trasformazione ulteriore sarebbe conservare unicamente lo stato normalizzato impacchettato comune ai cinque strati. Alla finestra massima occuperebbe 2.048 × (2.048 + 64 × 4) byte, cioè 4,50 MiB. Si risparmierebbero altri 5,50 MiB sulla cache FP16. La ricostruzione integrale di K e V ad ogni proposta costerebbe però 2.048 posizioni × 10 matrici × 2.048 ingressi × 256 uscite, circa 10,74 miliardi di moltiplicazioni con accumulo prima di norma e RoPE. È una stima aritmetica della ricostruzione ingenua. Ho mantenuto K/V incrementali e condiviso l'ingresso alle proiezioni.

| Memoria logica del drafter con due proposte | Prima | Nuovo con KV16 |
|---|---:|---:|
| Stati intermedi, massimo di 2.056 righe | 80,31 MiB | 22,59 MiB |
| K/V di 2.048 posizioni | 20,00 MiB | 10,00 MiB |
| Altri buffer e logits | 7,42 MiB | 2,70 MiB |
| Totale a finestra piena | 107,73 MiB | 35,29 MiB |

Il massimo precedente è calcolato dalle strutture. Il nuovo codice addebita al budget solo il prefisso impegnato e i logits delle proposte richieste. Sui dieci prompt brevi il massimo dei tre contatori insieme è 5,92 MiB. Le cifre escludono arrotondamento a pagine, buffer comuni, copia di verifica, pesi e cache del target. Nel confronto a dieci prompt il picco RSS del processo era 7,09 GiB per la CPU e 7,52 GiB con drafter. La differenza fra i buffer logici non si traduce direttamente in una riduzione del picco RSS.

## Qualità e proposte

Su cinque prompt identici a 8 GiB, il vecchio percorso e il nuovo con cache FP32 hanno accettato entrambi 52 proposte su 130. Le coppie di conteggi coincidono per prompt. Con cache FP16 si arriva a 53 su 128. Cambia soltanto la riga italiana. Su dieci prompt a 8 GiB si arriva a 109 su 252 (43,25%). Tutti i 240 ID emessi coincidono con la generazione greedy senza drafter. Questa è una verifica di parità con il target compilato sui prefissi provati. Restano da misurare accuratezza semantica su compiti completi e confronto su un campione ampio con altri drafter.

### Superamento della finestra

Dopo la rimozione del checkpoint sorgente DFlash2, ho concatenato gli ID dei 24 prompt in ordine, senza i conteggi, e preso i primi 2.054. A 8 GiB ho inviato una richiesta `generate 12` a ciascuno di due processi `serve` nuovi del secondo link. Il primo usa `MODEL_DRAFT=0`, il secondo `MODEL_DRAFT=2 MODEL_DFLASH=1 MODEL_DFLASH_KV16=1`. Entrambi usano `MODEL_DRAFT_RESIDENCY=0`. La finestra del drafter è di 2.048 posizioni. Le 12 uscite coincidono e il target accetta 6 proposte su 10. I tre contatori del drafter confermano 23.685.120, 10.485.760 e 2.832.384 byte, per un totale di 35,29 MiB.

Il prefill passa da 29,48 a 28,30 s, il decode da 1,52 a 2,38 s e l'attesa degli esperti da 642 a 390 ms. Le cinque chiamate del drafter richiedono complessivamente 547 ms, inclusa la prima proiezione della finestra. La riduzione dell'attesa da sola non copre il costo delle proposte. La prova verifica il comportamento circolare e il funzionamento autonomo del pacchetto, con un solo confronto a freddo.

## Correlazioni fra token consecutivi

La [ricerca sulle transizioni](../roadmap/runtime.md#run-expert-locality) usa le scelte precedenti per anticipare pesi. Lo [studio su 3.802 token](qwen4-expert-lookahead-m4.json) ha già confrontato LRU, LFU, router anticipato, regressione ridge e blocchi di verifica. Con due letture per layer la precisione del router anticipato era 32,2%. Qui si stima quanti esperti aggiunge un blocco, senza tentare di indovinarne gli ID.

Per ogni strato e distanza da 0 a 7, il compilatore registra la quota di esperti scelti che non compare nei token precedenti entro quella distanza. Le otto frazioni FP32 occupano 1.280 byte su 40 strati. Il runtime moltiplica la probabilità marginale per la somma delle frazioni fino alla profondità richiesta, limita la probabilità a uno, scarta gli esperti residenti e pesa il risultato con i byte effettivi. Le proposte dipendono anche dalle accettazioni osservate. Nessuna rotta del target viene sostituita.

Per valutare la sola stima ho escluso una delle cinque tracce alla volta dal calcolo delle frazioni. Le frequenze marginali del pacchetto restano quelle originali di calibrazione. Per ogni traccia esclusa e strato ho contato gli esperti distinti nelle finestre contigue e confrontato la media con quella prevista. La tabella riporta la media su 200 coppie traccia-strato. L'errore è la media degli scarti assoluti delle medie. L'esperimento comprende anche il prefill e utilizza token reali della calibrazione. Non stima direttamente i byte freddi di un blocco contenente proposte errate.

| Token nel blocco | Esperti distinti osservati | Stima indipendente | Stima con riuso | Errore indipendente | Errore con riuso |
|---:|---:|---:|---:|---:|---:|
| 2 | 12,32 | 15,47 | 12,31 | 3,15 | 0,50 |
| 3 | 15,96 | 22,47 | 15,93 | 6,52 | 0,93 |
| 5 | 22,02 | 35,26 | 21,97 | 13,24 | 1,61 |
| 8 | 29,40 | 51,93 | 29,32 | 22,53 | 2,42 |

## Scheduler esistente

I [test precedenti su Inkling](../roadmap/runtime.md#run-expert-scheduler) avevano ridotto le letture respingendo tutti i candidati. I [test Qwen4 sul prefetch](evidence.md#apple-m4-measurements) avevano già indicato il valore del controllo senza prefetch. Ho quindi confrontato tre impostazioni sullo stesso link di controllo. Un prompt di codice con 64 token è seguito da 24 passi forzati. Ordine A B C C B A per ciascun budget, poi ripetizione con checksum di tutti i logits. A spegne il prefetch, B usa profondità 8, C aggiunge lo scheduler a scadenze a B. Lo scheduler esistente interviene su T=1. Le prove del drafter tengono il prefetch spento.

| GiB | Politica | Letture GB | Attesa ms/passo | Decode ms/passo | Attesa con checksum ms/passo | Decode con checksum ms/passo |
|---:|---|---:|---:|---:|---:|---:|
| 6 | Spento | 1,048 | 19,62 | 82,54 | 16,21 | 63,83 |
| 6 | Profondità 8 | 3,154 | 13,93 | 109,21 | 13,41 | 78,29 |
| 6 | Scheduler | 1,056 | 13,86 | 58,54 | 15,32 | 59,66 |
| 8 | Spento | 0,444 | 5,24 | 89,80 | 4,67 | 95,47 |
| 8 | Profondità 8 | 1,815 | 3,95 | 101,47 | 3,51 | 86,59 |
| 8 | Scheduler | 0,537 | 3,87 | 99,37 | 5,36 | 81,06 |

Medie di due misure per colonna e impostazione. Letture logiche senza checksum, in GB decimali. L'attesa è quella del thread principale. Il checksum è sempre `a076548a4ad88309` nelle dodici prove verificate. Lo scheduler ha avviato 43 e 45 letture anticipate a 6 GiB, 97 e 87 a 8 GiB nelle prove senza checksum. A 6 GiB vale la pena ripetere su più richieste. A 8 GiB l'effetto sul tempo cambia segno fra i due confronti. Nessun cambio dei valori predefiniti.

## Confronti nel decode

Cinque prompt comuni, ciascuno con 24 token di risposta, un riscaldamento escluso per processo. Ogni coppia riporta CPU senza drafter e poi CPU con DFlash2, usando lo stesso eseguibile. Ogni gruppo di cinque contiene 115 token di decode dopo i primi token. Le letture sono quelle logiche degli esperti nel decode. I tempi totali comprendono il prefill. Tutte le coppie hanno prodotto gli stessi token, anche confrontando i prompt comuni fra budget e politiche.

| GiB | Cache e limite | Accettati / proposti | Letture GiB | Attesa ms/token | Prefill tok/s | Decode tok/s | Totale s |
|---:|---|---:|---:|---:|---:|---:|---:|
| 6 | FP16 fisso | 53 / 128 | 10,37 / 14,95 | 30,44 / 31,16 | 41,38 / 45,51 | 12,68 / 7,63 | 24,25 / 28,87 |
| 6 | FP16 frequenze | 8 / 20 | 10,37 / 11,23 | 29,27 / 32,88 | 50,16 / 41,16 | 10,02 / 11,40 | 24,01 / 25,35 |
| 6 | FP16 correlazioni | 13 / 28 | 10,37 / 11,54 | 22,70 / 28,94 | 32,97 / 46,94 | 6,98 / 8,92 | 35,53 / 26,28 |
| 8 | FP32 fisso | 52 / 130 | 4,40 / 6,86 | 11,35 / 13,33 | 48,57 / 47,47 | 15,48 / 11,95 | 20,37 / 22,86 |
| 8 | FP16 fisso | 53 / 128 | 4,40 / 6,78 | 11,01 / 11,64 | 36,60 / 40,08 | 9,89 / 7,71 | 28,80 / 30,59 |
| 8 | FP16 correlazioni | 13 / 28 | 4,40 / 5,04 | 9,56 / 8,65 | 31,17 / 35,61 | 8,13 / 5,97 | 34,29 / 36,90 |

Rispetto alla profondità fissa, le correlazioni riducono le letture del 22,8% a 6 GiB e del 25,7% a 8 GiB. Rispetto alla CPU senza speculazione restano circa l'11% e il 14% in più. A 6 GiB il limite precedente sulle frequenze consuma meno byte del nuovo limite. Il nuovo profilo limita 94 decisioni su 98 a entrambi i budget e consente più proposte. La stima assoluta rimane troppo alta. Il contatore delle stime sui soli passi valutati è 28,23 GiB a 6 GiB e 20,16 GiB a 8 GiB, superiore persino alle letture misurate su tutti i passi. Il modello di costo usa medie per strato. Mancano il riuso specifico degli esperti assenti dagli slot e l'effetto delle proposte rifiutate.

La macchina era in uso. Su un'identica lettura di 10,37 GiB la CPU a 6 GiB varia da 6,98 a 12,68 tok/s. Su tutti e dieci i prompt del giro FP16 fisso a 8 GiB, CPU e drafter passano da 7,50 a 10,45 tok/s, con prefill da 32,05 a 43,93 tok/s e tempo totale da 68,72 a 49,77 s. Sui primi cinque dello stesso giro il vantaggio si inverte. Non attribuisco un guadagno stabile al drafter. Anche il prefill è variabile. Una parte delle misure brevi si è sovrapposta alla compilazione dei test. Non ho misurato energia o traffico fisico SSD.

## Riproduzione

Usare la [procedura di link DFlash2](qwen4-dflash2-m4.md#riproduzione) con QSA, senza Metal, omettendo `--hyper mixed` e aggiungendo `--dflash-format ternary`. Il profilo viene da cinque righe di calibrazione del modello, con indici 1, 33, 65, 97 e 129 partendo da 1. Per ciascuna usare 144 ID con conteggio aggiornato, poi lanciare il comando seguente con il link di controllo. Il registro conserva gli hash della ricevuta QSA, degli input e delle tracce.

```sh
export MODEL_THREADS=10 MODEL_QSA=1 MODEL_PREFETCH=0 MODEL_DRAFT_REPAIR=1
export MODEL_DELTANET_DIRECT_TOKENS=8 MODEL_PREFILL=cpu MODEL_PLE_PREFETCH=0
export MODEL_SME_TOKENS=16 MODEL_SME_DECODE=0 MODEL_REUSE=0 MODEL_LOCK=0
export MODEL_GENERATED_Q4=0 MODEL_DECODE=cpu MODEL_SKIP=0 MODEL_KV=0
for i in 1 33 65 97 129; do
  sed -n "${i}p" "$STG/cohorts/calibration.ids" | awk '{printf "144"; for(i=2;i<=145;i++) printf " %s",$i; print ""}' > "$W/cal$i.ids"
  MODEL_DECAY=0 MODEL_PREFILL=neon MODEL_DRAFT=0 MODEL_MEMORY=8G MODEL_BENCH_ROUTES="$W/cal$i.bin" \
    "$W/control/model" bench 128 < "$W/cal$i.ids"
done
python3 -B tools/draft_routes.py "$STG/lowered" "$W"/cal{1,33,65,97,129}.{ids,bin} > "$W/curve.json"
```

Per il secondo link aggiungere `--draft-routes SHA256:/percorso/assoluto/curve.json`. Usare i prompt di `tools/route_study/prompts.py` con indice da zero. Gli indici 0, 5, 10, 15, 20 coprono inglese, italiano, codice, matematica e ragionamento. Il giro FP16 fisso a 8 GiB aggiunge in coda 2, 7, 12, 17, 22. Nell'ordine ho eseguito il controllo a 8 GiB, i confronti dello scheduler, FP16 fisso a 8, FP32 fisso a 8, correlazioni a 6, frequenze a 6, FP16 fisso a 6 e correlazioni a 8. I due comandi seguenti esemplificano le diverse prove. Per lo scheduler, code.ids contiene il conteggio 88 seguito dai primi 88 ID del prompt 10. Omettere MODEL_BENCH_VERIFY_CHECK per la misura senza checksum.

```sh
MODEL_DRAFT=0 MODEL_MEMORY=6G MODEL_PREFETCH=8 MODEL_EXPERT_SCHEDULER=1 MODEL_BENCH_VERIFY_CHECK=1 \
  "$W/control/model" bench 64 < "$W/code.ids"
MODEL_DFLASH_KV16=1 MODEL_DRAFT_RESIDENCY=2 \
  python3 -B tools/mtp_bench.py "$W/joined/model" 6G 24 1 df2 "$W"/{0,5,10,15,20}.ids
```
