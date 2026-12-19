# Qwen4 su M4 con drafter incorporato e verifica Metal

Prova del 17 dicembre 2026 su Apple M4 con 16 GiB. La scelta per il decode resta la CPU senza speculazione. A 6 GiB il recupero locale evita 36 replay per giro e migliora MTP a profondità 2 del 33%. La CPU semplice resta più veloce. Il risultato più stabile al variare del carico è la crescita delle letture degli esperti.

## Condizioni

Il [registro delle 38 esecuzioni](qwen4-dflash2-m4.json) conserva i risultati in ordine, i digest dei report e le impronte delle sequenze. Ogni esecuzione usa un processo `serve`, una richiesta di riscaldamento e quattro richieste di 129, 117, 180 e 110 token, ciascuna con 32 token generati. Si tratta dei prompt 0, 5, 10 e 15 di `tools/route_study/prompts.py` in inglese, italiano, codice e matematica. Il primo token arriva dal prefill. La velocità aggregata divide i 124 token successivi per la somma dei tempi di decode, senza riscaldamento. Le letture sono byte richiesti dal runtime per gli esperti, anche quando il sistema li trova in cache. Il tempo di attesa misura la parte esposta.

I joule di processo di `tools/energy.c --json` comprendono avvio, prefill e riscaldamento. PMGR non era attivo. Manca una misura affidabile dell'energia totale del dispositivo. Il limite MODEL_MEMORY riguarda la contabilità del runtime. Il picco RSS include anche pagine mappate e transitorie. Con MTP a 6 GiB è arrivato a 6766 MiB, con DFlash2 da solo a 6018 MiB. Tutte le richieste misurate sono rimaste nel budget contabile. Nessuna verifica è stata rifiutata dal controllo di memoria.

Il Mac era in uso. Parte della prima campagna si è sovrapposta ai link successivi. Nella serie Metal a 8 GiB il carico medio a un minuto ha superato 18. Confrontare le varianti con il controllo dello stesso link e considerare i tempi a 8 GiB esplorativi. I link sono candidati di prova dello stesso layout e receipt. Le ultime modifiche alla gestione di MODEL_MTP=0 e all'help sono successive alle misure.

## MTP del checkpoint

Due giri in ordine inverso sul link base. Il file separato del drafter esistente pesa 531,3 MiB. Ogni giro a profondità 2 accetta 65 proposte su 120, con e senza recupero. Il recupero ripristina lo stato iniziale e applica solo le ricorrenze e le scritture confermate di DeltaNet, PLE e QSA. Le letture degli esperti scendono da 16,23 a 13,97 GiB a 6 GiB. A 8 GiB i due giri con recupero danno 15,92 e 5,78 tok/s. Su questo budget la variabilità impedisce una conclusione sul vantaggio.

| Variante | tok/s a 6 GiB | J medi a 6 GiB | tok/s a 8 GiB | J medi a 8 GiB |
|---|---:|---:|---:|---:|
| CPU | 15,95 | 197,9 | 17,52 | 210,6 |
| MTP 2 con replay | 10,07 | 231,9 | 12,86 | 254,4 |
| MTP 2 con recupero | 13,38 | 207,0 | 8,48 | 251,2 |
| Recupero e profondità 0–3 | 10,67 | 217,3 | 8,68 | 262,9 |
| Come sopra con lookup | 10,87 | 215,7 | 13,89 | 235,6 |

## DFlash2

Il [checkpoint RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8) occupa 790326352 byte BF16. Il payload aggiunto è di 304829440 byte, pari a 290,7 MiB. Include le due tabelle del selettore. Il linker genera le costanti dei cinque strati, dei punti di acquisizione e del blocco da otto posizioni. Le proiezioni usano Q4 o Q8 in gruppi di 32 e accumulo con input INT8. Il kernel per una riga distingue Q4 e Q8. Per più righe il kernel riusa lo stesso gruppo di pesi. Embedding e testa Q4 sono quelli del target. La cache del drafter contiene solo il contesto confermato.

Un giro per budget sul link block. Le stesse proposte vengono accettate ai due budget. Tutte le continuazioni coincidono con il controllo greedy. I dati sono compatibili con una verifica che legge troppi esperti diversi. Da 2 a 7 proposte a 6 GiB si risparmiano 12 verifiche, ma il tempo in attesa degli esperti passa da 4,11 a 7,02 secondi. Il tempo del drafter passa da 0,78 a 0,95 secondi. L'ottimizzazione prioritaria è contenere le letture del target durante la verifica.

| Proposte massime | Accettate / proposte | tok/s a 6 GiB | Letture GiB | tok/s a 8 GiB | Letture GiB |
|---|---:|---:|---:|---:|---:|
| 0 | – | 15,48 | 9,03 | 14,13 | 3,59 |
| 2 | 55 / 140 | 12,18 | 14,31 | 13,60 | 6,11 |
| 4 | 64 / 236 | 10,00 | 19,42 | 12,98 | 8,19 |
| 7 | 67 / 369 | 7,82 | 26,33 | 7,00 | 10,79 |

[DMTP](https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp) condiziona il blocco con il primo token e la rappresentazione predittiva della testa MTP. Richiede anche MTP e un adattatore dedicato. È un candidato per aumentare l'accettazione iniziale, con un costo di memoria aggiuntivo da verificare. In questa prova è stato valutato solo sulla documentazione.

## Proiezioni miste e Metal

Il link metal conserva il prefisso BF16 autenticato per il controllo e aggiunge 318 MiB di alternative. Anche quando disattivate riducono lo spazio contabile per gli esperti. La scelta sperimentale usa Q4 se la stima dell'errore RMS relativo dei pesi su un gruppo ogni 31 è al massimo 11%, Q8 altrimenti. Risultano 22 proiezioni Q4 e 138 Q8. Iniezioni e fusione finale restano BF16. La soglia è stata scelta osservando la distribuzione degli errori dei pesi. Manca una calibrazione sulla perdita per layer.

Un giro per budget. QSA era abilitata, con contesti brevi sotto la soglia di selezione. A 6 GiB la verifica GPU con DFlash2 ha eseguito 710 dispatch QK, con 395 ms di attesa CPU. Le quattro continuazioni miste differiscono dalle quattro originali, e ciascuna coincide con il rispettivo controllo misto senza speculazione. Sul testo fisso dei quattro prompt, con 6 thread a 6 GiB, la perdita media passa da 2,12524 a 2,12362 nat per token e le predizioni corrette da 351 a 352 su 532. Il campione è insufficiente per promuovere la quantizzazione.

| Variante | tok/s a 6 GiB | tok/s a 8 GiB |
|---|---:|---:|
| CPU | 14,76 | 10,22 |
| DFlash2 con 2 proposte e recupero | 11,79 | 5,65 |
| Stessa verifica con QK Metal | 11,10 | 2,31 |
| CPU con proiezioni miste | 14,02 | 9,65 |
| Miste, DFlash2 e QK Metal | 9,23 | 4,89 |

Una prova separata con maschera 48 su un prompt, 10 token e 6 thread a 6 GiB ha eseguito 7398 dispatch per gli esperti e 50 per QK. I token coincidono. I 1429 ms di attesa GPU su nove token di decode rendono costoso anche l'invio a coppie. La configurazione ha dato 2,02 tok/s contro 11,92 della CPU senza drafter.

## Controlli mirati

Con un prompt sintetico di 2054 token (ripetizione del primo prompt), il gruppo QSA di quattro token supera il budget di 2048. A 8 GiB con sei thread e prefill ibrido, la maschera di operazioni 32 ha eseguito 10 prodotti QK su Metal nell'ultimo blocco. Gli altri 20 hanno usato il fallback CPU per dimensione. Le due configurazioni, maschere 0 e 32, hanno generato gli stessi sei token. Il prefill ha richiesto rispettivamente 26,70 e 23,57 secondi. Una sola coppia con copertura parziale non dimostra un'accelerazione. Il test indipendente `test_metal_ops` controlla ogni punteggio con e senza maschera su teste da 256 elementi.

Con KV5 in RAM, QSA attiva, DFlash2 a profondità 3 e due prefissi di 126 e 125 token, entrambe le richieste attraversano il confine a 128. A 6 GiB con sei thread i 28 token coincidono tra CPU semplice, replay e recupero locale. I 13 replay diventano 13 recuperi. Restano da qualificare lo spill su disco, contesti molto lunghi e la qualità su un insieme ampio.

Come riferimento per i punti di acquisizione, il selettore e il recupero ricorrente sono stati consultati il [driver](https://github.com/lintware/mlx-asm/blob/aa952e7bf4402f190ce26a6c2e10cbb42febe4a6/src/metal/qwen4_metal.m) e i [kernel Metal](https://github.com/lintware/mlx-asm/blob/aa952e7bf4402f190ce26a6c2e10cbb42febe4a6/src/metal/qwen4_spec.metal) di mlx-asm. Il confronto numerico usa esclusivamente eseguibili C2Si.

## Riproduzione

Usare una directory nuova sul volume APFS del layout. Per il link base omettere le due opzioni sperimentali e disattivare MODELC_METAL_HYBRID. Per block aggiungere solo --dflash. Per metal usare entrambe le opzioni e la toolchain Metal. I file di origine sono quelli di Qwen4-Mixed-16G. Il checkpoint del drafter deve avere accanto il proprio config.json con digest `62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f`.

```sh
MODELC_METAL_HYBRID=1 MODELC_METAL="$(xcrun --find metal)" build/c2si link-staged \
  "$STG/layout" "$(shasum -a 256 "$STG/layout/shards.json" | cut -d' ' -f1)" \
  "$(shasum -a 256 "$STG/lowered/receipt.json" | cut -d' ' -f1):$STG/lowered/receipt.json" "$OUT" \
  --target m4 --languages en,it,code,math,reasoning --qsa-context 1048576 \
  --qsa-weights "36aec81ebd984275e22f80a73e729954184cc12242bd959a99c01f71c04c474e:$INDEX/receipt.json" \
  --dflash "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d:$DF/model.safetensors" --hyper mixed
python3 -B tools/route_study/prompts.py data/corpora "$OUT/model.tokenizer.json" build/c2si "$WORK/prompts.in" 32
for i in 0 5 10 15; do sed -n "$((2*i+2))p" "$WORK/prompts.in" > "$WORK/$i.ids"; done
export MODEL_THREADS=10 MODEL_LOCK=0 MODEL_KV=0 MODEL_REUSE=0 MODEL_PREFETCH=0 MODEL_SKIP=0
export MODEL_GENERATED_Q4=0 MODEL_DECODE=cpu MODEL_PREFILL=neon MODEL_PLE_PREFETCH=0
export MODEL_DRAFT_REPAIR=1
python3 -B tools/mtp_bench.py "$OUT/model" 6G 32 1 df2,df4,df7 "$WORK/0.ids" "$WORK/5.ids" "$WORK/10.ids" "$WORK/15.ids"
```

Il comando riproduce il confronto di decode e controlla gli ID completi. Ripetere con 8G. Nel registro i suffissi r, a e l attivano rispettivamente MODEL_DRAFT_REPAIR, MODEL_DRAFT_ADAPT e MODEL_DRAFT_LOOKUP. I suffissi q, g e h attivano MODEL_QSA, MODEL_VERIFY_METAL e MODEL_HYPER_MIXED. I valori non indicati sono zero. Per MTP impostare MODEL_MTP al percorso del file e usare una profondità numerica. Le proposte contate dal drafter escludono quelle ricavate dal lookup. Le impronte sono i primi 16 caratteri esadecimali dello SHA-256 della rappresentazione Python della lista di ID. Il registro raccoglie i contatori delle quattro richieste calde, tranne picco RSS e joule che riguardano il processo intero.
