# Qwen4 su M4 · testa condivisa e verifica speculativa

17 dicembre 2026, M4 con 16 GiB. [Registro delle 107 generazioni e delle tre prove di qualità](qwen4-draft-head-m4.json) · [Opzioni](../spec.md) · [Scheduler precedente](qwen4-draft-pipeline-m4.md) · [Link ternario e catture di calibrazione](qwen4-ternary-cache-m4.md).

**Scelta operativa**. Terrei la selezione di 16.384 righe per la prossima prova e lascerei la generazione speculativa disattivata di default. La proiezione del drafter è diventata economica. Nella verifica finale occupa lo 0,48% del decode a 6 GiB e lo 0,62% a 8 GiB. Anche azzerandola resterebbe quasi tutto il costo. La prossima misura da ottimizzare è il tempo di verifica per token emesso, compresi gli esperti caricati per token poi scartati.

## Confronto di conferma sul target Q4

CPU e DFlash integrato nello stesso eseguibile B. La variante DFlash combina la riduzione greedy sul target, la top-16 fusa sul drafter e la selezione dinamica di 16.384 righe. Ogni cella aggrega due processi da tre richieste, con ordine CPU, DFlash, DFlash, CPU. Input di 48 token, 24 in uscita, codice, inglese e ragionamento. Il budget limita la memoria del runtime. RSS è il picco di processo osservato.

| Budget | Variante | Decode tok/s | Prefill tok/s | Primo token mediano s | Totale medio s | RSS GiB | Letture GiB | Attesa s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 6 GiB | CPU | 13,40 | 26,29 | 1,876 | 3,542 | 5,77 | 8,40 | 2,336 |
| 6 GiB | DFlash | 7,94 | 22,09 | 2,279 | 5,073 | 5,80 | 11,75 | 1,966 |
| 8 GiB | CPU | 8,85 | 14,84 | 2,515 | 5,836 | 7,20 | 3,89 | 0,957 |
| 8 GiB | DFlash | 10,59 | 22,62 | 2,107 | 4,296 | 7,34 | 5,68 | 0,773 |

A 6 GiB il decode perde il 40,8%. Le due coppie, espresse in ordine CPU → DFlash, danno 13,42 → 6,34 e 13,38 → 10,60 tok/s. A 8 GiB il +19,7% aggregato dipende soprattutto dal secondo confronto, con 10,79 → 10,83 e 7,50 → 10,36 tok/s. Anche il prefill varia molto con lo stesso percorso CPU. Non attribuiamo tale variazione alla speculazione. Il test breve D su un solo prompt a 8 GiB dà il segno opposto, 13,41 → 7,74 tok/s.

In entrambi i budget vengono accettati 70 token su 132 proposti. I passi di decode scendono da 138 a 68. Le letture logiche degli esperti in decode, sommate sulle sei richieste, crescono del 40% e del 46%. Possono colpire la cache del sistema operativo. L'attesa misurata scende in entrambi i casi, quindi questi contatori da soli non spiegano la regressione. Il drafter costa 900 e 739 ms complessivi, inclusi 84 e 81 ms di testa e selettore, su 17.389 e 13.027 ms di decode. La riduzione greedy del target misura 973 e 975 ms sulle richieste, primo token incluso.

## A e B · fusione e disposizione fisica

A conserva l'ordine iniziale. I worker operano su blocchi locali fino a 64 righe, poi fondono il massimo sul target greedy o i 16 candidati sul drafter. Evitano la scrittura di tutti i logit in questi percorsi. Le altre operazioni possono ancora riservare lo spazio per il vettore intero.

B mette in testa al file le righe più frequenti nella calibrazione, a parità di frequenza in ordine di ID. Target e drafter leggono una sola matrice. L'embedding resta nel suo ordine. Il drafter riserva fino a un quarto delle righe ai blocchi con ID recenti, sugli ultimi 512 token, e completa in ordine di frequenza. Tutte le posizioni condividono la lista. Il target verifica sempre le 248.320 righe. Per il drafter 16.384 righe Q4 valgono circa 17 MiB per scansione, il 93,4% di righe in meno. I 970 centroidi aggiungono 7.946.240 byte al link, anche quando si usa solo la frequenza.

Nel pilota A e B riproducono gli stessi 12 token di codice. Il carico medio di sistema registrato durante il pilota arriva a 63. Nel confronto B a 6 GiB, quattro richieste per modalità, i tempi aggregati della testa del drafter passano da 275,7 ms a 233,1 con la fusione e a 120,8 con la lista corta. Le tre modalità accettano 36 token su 54. Il carico e le attività di link concomitanti rendono queste prime misure inadatte a stimare il guadagno complessivo.

## Controllo della profondità e suffissi

Sul link D a 6 GiB abbiamo provato due ordini inversi, 48 token di input e 16 di output su codice e inglese. I millisecondi e le letture sono somme sulle quattro richieste. Ogni riga da “Lista corta” in poi aggiunge una funzione alla precedente.

| Modalità | Decode tok/s | Testa drafter ms | Drafter ms | Accettati / verificati | Letture GiB |
|---|---:|---:|---:|---:|---:|
| CPU | 10,17 | — | — | — | 4,53 |
| CPU con massimo fuso | 11,99 | — | — | — | 4,53 |
| DFlash fuso, tutte le righe | 11,51 | 164,0 | 384,8 | 36 / 54 | 5,61 |
| Lista corta | 14,32 | 11,5 | 208,7 | 36 / 54 | 5,61 |
| Confidenza | 14,25 | 13,7 | 223,2 | 28 / 38 | 5,15 |
| Suffissi | 11,45 | 23,0 | 279,0 | 27 / 41 | 5,33 |
| Albero | 12,40 | 29,1 | 413,9 | 27 / 38 | 5,26 |

La lista corta risparmia il 93,0% sulla testa e il 45,8% sul drafter. I confronti fra vocabolario intero e lista corta danno 14,91 → 14,97 e 9,37 → 13,72 tok/s. Il minor costo della testa è più convincente del vantaggio complessivo.

La confidenza usa probabilità condizionate ai 16 candidati, quattro intervalli di affidabilità aggiornati sugli esiti e tempi per profondità. Taglia 19 delle 57 proposte neurali già calcolate. Riduce le letture di circa l'8%, con otto token accettati in meno. Il livello 3 di residenza insieme alle tre politiche, provato solo nel primo ordine, dà 13,60 tok/s su due richieste.

Il suffisso storico estende due volte la proposta, con zero token aggiunti accettati nel confronto naturale. Nel controllo sintetico, primi otto token di codice ripetuti sei volte, passano tutti e quattro i token da suffisso e tutti e quattro quelli neurali. Il decode scende comunque da 15,90 a 5,49 tok/s su una richiesta di 12 token.

## C · selezione gerarchica

Ogni gruppo di 256 righe ha una riga media. Il drafter calcola un punteggio economico per gruppo e spende metà del budget sui gruppi che rispondono meglio ad almeno una posizione. Poi valuta singolarmente le righe scelte. I gruppi seguono l'ordine di frequenza. Non è stato addestrato un raggruppamento semantico.

Sul link B a 6 GiB, a parità di 36 accettati su 54, il tempo della testa passa da 120,8 a 119,7 ms. A 8 GiB, due richieste per variante e 18 su 27, passa da 14,7 a 65,1 ms contro 78,5 ms con la testa completa. Nessun vantaggio ripetibile rispetto alla lista corta.

## D · precisione per matrice e per zona del vocabolario

Il link D conserva le prime 32.768 righe Q4 e ricodifica in Q3 le altre 215.552 partendo dai valori già quantizzati. Il risparmio teorico per scansione completa è di 52,625 MiB. Gli offset successivi sono invariati grazie al riempimento con zeri. Il file e la riserva del core mantengono la stessa estensione. Cambia anche il target.

Per ciascuna delle 49 matrici group32 del drafter il linker prova ternario, Q3, Q4 e Q8 su un massimo di 4.096 gruppi. Le soglie sperimentali di errore RMS relativo sono 44,5% per FFN, 20% per Q/O e codebook, 10,5% per le altre proiezioni. Risultano 15 matrici FFN ternarie, 32 Q4 e 2 Q8. Nessuna seleziona Q3. Norme e convoluzioni corte restano FP32. Con i centroidi il blocco integrato passa da 202.019.840 a 194.155.520 byte, 7,5 MiB in meno. I piani degli esperti restano quelli dello staging. L'alternativa Hyper mista aggiunge 333.447.168 byte al pacchetto D, 22 matrici Q4 e 138 Q8, anche quando è inattiva. È attiva solo nella terza prova di qualità.

Su 24 testi completi, cinque in inglese, cinque in italiano, cinque di codice, cinque di matematica e quattro di ragionamento, il target assegna probabilità al token successivo dato il prefisso vero. Una perdita inferiore è migliore.

| Target | Corretti / 3.040 | Perdita media | Perplessità |
|---|---:|---:|---:|
| B, Q4 | 1.836 | 2,20989 | 9,115 |
| D, Q4/Q3 | 1.838 | 2,21978 | 9,205 |
| D con Hyper misto | 1.838 | 2,22458 | 9,250 |

La coda Q3 peggiora la perdita in tutte e cinque le famiglie. I due successi top-1 in più non provano un miglioramento di qualità. Il test esclude il drafter. La qualità delle proposte richiede confronti sulla stessa testa target. La generazione greedy con verifica coincide con il rispettivo controllo CPU per tutte le richieste, senza rinunce alla verifica. I confronti fra link con precisione diversa non isolano la quantizzazione del drafter.

## Albero con un ramo alternativo

Sotto 0,9 di confidenza sulla prima posizione, con almeno due posizioni neurali, il runtime riclassifica la seconda proposta condizionandola alla prima alternativa. Mantiene una sola storia KV. Se il target emette proprio l'alternativa, il passo successivo può usare quel figlio. Questa prova non verifica l'intero albero in parallelo.

Con la confidenza attiva nessuna delle 17 biforcazioni del confronto breve è stata scelta. Nella prova dedicata a 6 GiB, senza tagli né suffissi, su italiano, matematica e ragionamento, il target ha scelto 5 alternative su 32. Tutti e 5 i figli sono stati riusati e uno accettato. Il lavoro neurale scende da 83 a 75 proposte e da 250 a 228 ms. Il decode passa da 11,79 a 11,45 tok/s, contro 12,55 della CPU. Una sola sequenza di confronti.

## Riproduzione

Usare uno staging separato, le cinque catture del [protocollo ternario](qwen4-ternary-cache-m4.md), il checkpoint DFlash e la ricevuta QSA già verificati. Il registro conserva le impronte dei candidati, le precisioni, le opzioni per richiesta e gli hash di input e output. Esempio Bash con percorsi assoluti, W come area di prova e STG come staging qwen4-mixed/staged-16p0.

```bash
pin() { echo "$(shasum -a 256 "$1" | cut -d' ' -f1):$1"; }
MAN=$(shasum -a 256 "$STG/layout/shards.json" | cut -d' ' -f1)
for variant in B D; do
  options=()
  precision=(--dflash-format ternary)
  if [[ $variant == D ]]; then
    options=(--head-q3-after 32768)
    precision=(--dflash-format mixed --hyper mixed)
  fi
  python3 -B tools/draft_routes.py --residency --vocabulary "$STG/cohorts/calibration.ids" \
    "${options[@]}" "$STG/lowered" "$W"/cal{1,33,65,97,129}.{ids,bin} > "$W/$variant.json"
  MODELC_METAL_HYBRID=0 build/c2si link-staged "$STG/layout" "$MAN" \
    "$(pin "$STG/lowered/receipt.json")" "$W/$variant" --target m4 \
    --languages en,it,code,math,reasoning --qsa-context 1048576 \
    --qsa-weights "$(pin "$W/qsa/receipt.json")" --dflash "$(pin "$W/df/model.safetensors")" \
    "${precision[@]}" --draft-routes "$(pin "$W/$variant.json")"
done
python3 -B tools/route_study/prompts.py data/corpora data/builds/Qwen4-Mixed-16G/model.tokenizer.json build/c2si "$W/prompts.in" 32
awk 'NR%2==0' "$W/prompts.in" > "$W/quality.ids"
export MODEL_THREADS=4 MODEL_SPIN_US=0 MODEL_QSA=1 MODEL_PREFETCH=0 MODEL_DRAFT_REPAIR=1
export MODEL_DELTANET_DIRECT_TOKENS=8 MODEL_PREFILL=cpu MODEL_PLE_PREFETCH=0
export MODEL_SME_TOKENS=16 MODEL_SME_DECODE=0 MODEL_REUSE=0 MODEL_LOCK=0
export MODEL_GENERATED_Q4=0 MODEL_DECODE=cpu MODEL_SKIP=0 MODEL_KV=0 MODEL_DFLASH_KV16=1
export MODEL_MEMORY=6G MODEL_DRAFT=0
"$W/B/model" score < "$W/quality.ids"
"$W/D/model" score < "$W/quality.ids"
MODEL_HYPER_MIXED=1 "$W/D/model" score < "$W/quality.ids"
```

Per la conferma ripetere a 6G e 8G con MODEL_EXPERT_READY=1 e MODEL_DFLASH_FAST=1. Avviare un processo serve per variante. Per la CPU azzerare MODEL_DRAFT, MODEL_DFLASH, MODEL_HEAD_GREEDY e MODEL_DFLASH_FUSED. Per la lista corta impostarli a 2, 1, 1 e 1 e aggiungere MODEL_DFLASH_ROWS=16384. La pipeline di preparazione è disattivata. Il pilota A usava 10 thread e 20 µs di spin. B e D usano quattro thread e zero spin.

Scaldare ogni processo generando due token sui primi otto ID del testo 0. Escludere questo avvio. Inviare generate N e sulla riga seguente 48 e i primi 48 ID. Indici da zero 10, 0, 20 per la conferma, 10 e 0 per il confronto breve, 5, 15, 20 per l'albero dedicato. Il decode divide la somma dei token dopo il primo per la somma dei tempi di decode. Il prefill usa tutti i token in ingresso. Il tempo al primo token e il tempo fino alle metriche sono misurati dal client.

Dopo le misure sono stati separati i sondaggi periodici CPU e di residenza (15 e 16 passi), corretti i contatori delle verifiche effettive, spostato il codificatore Q3 e rafforzati i controlli del profilo. Il link B precede il campo esplicito head_layout nei metadati. Verificati il compilatore, runtime-check, la sintassi sul modello D, otto test nativi mirati e quattro test Python. Le misure non sono state ripetute sui binari finali. Restano da verificare la suite completa, l'energia, il campionamento e le generazioni lunghe. Il riordino può cambiare l'ordine dei logit grezzi, la somma in virgola mobile e il campionamento.
