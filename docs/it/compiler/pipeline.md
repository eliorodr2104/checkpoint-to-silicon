# Dal checkpoint all’eseguibile

[English](../../en/compiler/pipeline.md) · **Italiano** · [Español VE](../../es-VE/compiler/pipeline.md)

C2Si specializza sia la **rappresentazione del checkpoint** sia il **programma che lo esegue**. La quantizzazione decide quali coefficienti conservare e in che formato. Il lowering traduce in C la sequenza delle operazioni, le dimensioni e le posizioni degli operandi. La toolchain di sistema compila quel C insieme ai kernel del runtime. Seguiamo la prima proiezione query di Qwen2.5-0.5B-Instruct lungo questo percorso.

## 1. Associare i tensori alle operazioni

Il checkpoint dichiara `model_type=qwen2`, 24 layer, larghezza 896 e 14 teste di attenzione per le query e due per chiavi e valori, da 64 elementi per testa. La matrice `model.layers.0.self_attn.q_proj.weight` ha 896 righe e 896 colonne. Le matrici di chiavi e valori hanno 128 righe ciascuna. Embedding e readout condividono i pesi. Puoi ispezionare questa struttura prima della calibrazione. Il test del modello verifica le forme, il BF16 del checkpoint e la condivisione del readout. [Test del checkpoint](../../../tests/test_model.c) · [Ricette](../../../src/frontend/recipes.c)

`main` chiama `compile_model`, che passa il checkpoint a `model_open`. Il loader mappa i safetensors in sola lettura. `compose` trova la ricetta `qwen2` e associa il nome della matrice alla posizione `SLOT_Q` dell’operazione `attn`. Il risultato contiene operazioni tipizzate e la lista ordinata delle applicazioni. Un blocco Qwen esegue normalizzazione, attenzione, scrittura sul residuo, normalizzazione, feed-forward e un’altra scrittura. In Inkling la lista può tornare allo stesso layer, con gli stessi pesi e uno stato distinto per attenzione o convoluzione. [CLI](../../../src/main.c) · [Compilatore](../../../src/compile.c#L592) · [Loader](../../../src/frontend/model.c#L250) · [Composizione](../../../src/frontend/compose.c#L318)

L’importatore sceglie la ricetta del checkpoint prima di aprire i tensori. Legge il file di configurazione una sola volta e usa lo stesso oggetto per costruire il grafo. La ricetta dichiara il layout dei pesi e la regola di normalizzazione dei pesi top-k del router. Il riferimento e gli operatori generati ereditano la stessa regola. Una nuova famiglia richiede ancora una ricetta per gli aspetti semantici che le forme dei tensori non permettono di ricostruire.

### Verificare un layer del reference a partire dagli shard

Un checkpoint può dividere i pesi di un layer fra più file. Per il decoder testuale con un’applicazione per layer salvato, `c2si apply-layer --deps` legge configurazione, indice e header degli shard verificati e ricava dal grafo i tensori necessari. `c2si extract-shard` copia da ogni file sorgente verificato i byte dei tensori richiesti. Registra lo SHA-256 della sorgente e quello del frammento prodotto. In questa fase i valori mantengono tipo e forma originali.

A `apply-layer` servono sia gli ID dei token sia lo stato residuo FP32 in ingresso. Un layer con embedding per layer (PLE) usa gli ID per cercare righe aggiuntive nella propria tabella. Il risultato è lo stato che riceverà il layer successivo. Sul tiny, i pesi del secondo layer erano divisi fra due shard. Dopo aver rimosso gli originali dalla directory di prova, tutti i 16.384 byte prodotti per otto token coincidevano con il reference calcolato sul checkpoint completo.

Nella verifica della qualità, da una riga di otto ID l’embedding elabora i primi sette. L’ottavo è l’ultimo token da predire. Se cambia solo quel token, cambia l’impronta della riga e lo stato in ingresso rimane identico. Per le sette posizioni, il primo layer ha prodotto gli stessi 14.336 byte del reference sul checkpoint completo. Gli stessi ID e target accompagnano lo stato residuo attraverso i layer successivi. [Formati e comandi](../../spec.md) · [Test di confronto](../../../tests/check_layer_source.py)

Una seconda prova ha seguito le stesse sette posizioni dall’embedding attraverso tutti e quattro i layer del tiny. Ogni layer ha verificato la ricevuta del predecessore con `--after`. Tutti e quattro gli stati coincidevano byte per byte con quelli del checkpoint completo. Il controllo ha rilevato anche la sostituzione del target finale, benché i valori dell’embedding fossero rimasti identici.

Il `readout` finale combina i flussi residui e applica la proiezione di uscita per valutare il token successivo. Usa i pesi indicati dal grafo e la stessa funzione di calcolo di `c2si score`. In una prova su tre righe del tiny, le perdite per riga e il numero di volte in cui il token più probabile coincideva con il target erano identici su tutte le 21 predizioni. Un confronto separato ha verificato bit per bit gli ID dei token più probabili e i rispettivi logaritmi delle probabilità. [Test del readout](../../../tests/test_bound_carry.c)

Un layer PLE può leggere le righe BF16 dallo stesso file di tabelle usato dall’eseguibile nativo. Il reference controlla l’indice rispetto a una ricevuta associata al checkpoint sorgente. Verifica poi ogni blocco prima di convertirne i valori in FP32. In una prova con due layer, per 37 token ciascun layer ha letto 98.304 byte dalla propria tabella di 148.480 byte. In entrambi i casi tutti i 75.776 byte dello stato in uscita coincidevano con il reference. Il conteggio misura i byte logici richiesti e include le letture ripetute quando gruppi successivi di token usano lo stesso blocco. [Prove di lettura e di corruzione dei dati](../../../tests/check_layer_ple.py)

Il compilatore può produrre il file con `c2si export-ple` aprendo uno shard sorgente alla volta. Copia i byte BF16 nelle posizioni definitive prima di rilasciare lo shard. Durante la lettura finale confronta ogni intervallo con la sua sorgente e completa l’indice dei blocchi. Fornendo gli shard del tiny in ordine inverso, l’export ha prodotto esattamente lo stesso file ottenuto con tutto il checkpoint aperto.

Per impostazione predefinita `lower-stages` clona la tabella BF16. `--ple-bits 4|6|8` riscrive tutte le righe con una sola larghezza. `--ple-bits mixed:BITS[:GROUP_ROWS[:MINWIDTH]]` sceglie una larghezza per ogni gruppo di GROUP_ROWS righe consecutive (4.096 per impostazione predefinita). MINWIDTH è la larghezza più bassa offerta: `4` per impostazione predefinita, oppure `3` o `ternary`. Sono offerte anche tutte le larghezze superiori fino a INT8, nell’ordine ternaria, INT3, INT4, INT6, INT8. Una riga INT3 conserva una scala FP16 e campioni con segno a 3 bit, arrotondati al più vicino con parità sui pareggi. Una riga ternaria conserva una scala FP16 e, per ogni campione, uno di tre valori (meno la scala, zero o la scala), cinque campioni per byte, circa 1,6 bit per valore. Il compilatore sceglie la scala di una riga ternaria con quattro passaggi che mediano i moduli sopra metà scala. BITS è il numero medio di bit memorizzati per valore della tabella che il file finito può usare, contando scale, riempimento dei gruppi e mappa delle larghezze, ma non l’indice dei blocchi. Per ogni riga il compilatore misura l’errore di ricostruzione a ciascuna larghezza offerta partendo dai valori BF16 originali. La riga pesa quante volte le righe di calibrazione la toccano attraverso l’hash, più uno, così una riga mai toccata conta comunque. `--ple-ids SHA256:/IDS` fornisce quelle righe. Senza, tutte le righe pesano uguale. Tutti i gruppi partono dalla larghezza più bassa offerta. Il compilatore ordina i possibili passaggi a una larghezza maggiore per errore pesato eliminato per byte, a parità per layer e gruppo, e li applica finché il successivo supererebbe il budget. Con gli stessi ingressi piano e byte sono identici, un budget maggiore non dà mai un errore pesato maggiore e un budget inferiore alla dimensione con tutti i gruppi alla larghezza più bassa fallisce con un messaggio che indica quella dimensione. BITS può essere inferiore a 4 solo se si offre INT3 o ternaria. Ogni layer inizia con una mappa delle larghezze e conserva ogni gruppo in blocchi interi alla sua larghezza, quindi il lettore nativo legge ancora un blocco autenticato per riga. Le tabelle scritte a larghezza unica e quelle miste che usano solo INT4, INT6 e INT8 non cambiano. `apply-layer --ple-preview-mixed BITS[:GROUP_ROWS[:MINWIDTH]]` ripete la ricerca impacchettata con le righe che lo stesso pianificatore scriverebbe quando tutte le righe pesano uguale. Nessun checkpoint reale ha prodotto una tabella mista e non esiste alcuna misura di qualità delle righe INT3 o ternarie su dati reali, quindi dimensione ed effetto sulle previsioni non sono misurati. [Test della tabella mista](../../../tests/test_ple_mixed.c)

### Quali attivazioni riceve il layer successivo?

La valutazione del checkpoint e la calibrazione dei pesi attraversano lo stesso confine tra due layer con tensori diversi. Per valutare una riga di otto ID, il riferimento propaga sette posizioni e usa l’ottavo ID come bersaglio dell’ultima previsione. Per calibrare un layer, `quantize-layer` propaga tutte e otto le posizioni. Il calibratore ordinario adatta le proiezioni, impacchetta i codici e usa questi pesi per calcolare lo stato residuo successivo. Sostituirlo con lo stato prodotto dai pesi originali cambierebbe i dati sui quali viene calibrato il layer seguente.

Sul checkpoint tiny del fornitore abbiamo seguito tre righe di otto ID attraverso l’embedding e quattro layer. Per ogni matrice abbiamo ottenuto gli stessi byte della calibrazione ordinaria. Coincidevano anche gli stati residui FP32 a ogni confine e il numero di assegnazioni a ciascun esperto. La prova include precisioni diverse per le proiezioni ricorrenti e per gli esperti. Il singolo stadio più grande ha scritto 163.840 byte di codici, mentre il file dei codici del calibratore ordinario occupava 688.128 byte. Per stimare il disco di una compilazione reale servono anche frammenti, attivazioni e file di lavoro.

Per riprendere si passa la ricevuta dello stadio precedente con il suo SHA-256. La ricevuta identifica frammenti, piano dei bit, sequenza di ID, criteri di calibrazione, impostazioni del riferimento e stato in ingresso. Il compilatore pubblica insieme i nuovi codici, lo stato in uscita e la ricevuta dopo averli verificati. La proiezione finale sul vocabolario richiede un ingresso diverso. Il calibratore ordinario ne stima il secondo momento sulle attivazioni del checkpoint originale, considerando tutte le posizioni di calibrazione. Per riprodurlo, `apply-layer --calibrate` propaga le righe complete con i pesi originali e `quantize-layer head` verifica e usa l’ultimo stato. Nella prova su tre righe, dai 49.152 byte di stato si sono ottenuti gli stessi codici del percorso ordinario in un file allineato di 32.768 byte. La ricevuta indica l’intervallo esatto da copiare quando si dispongono i pesi per l’eseguibile. [Calibrazione per stadio](../../../src/quant/layer_stage.c) · [Verifica byte per byte](../../../tests/check_layer_quant.py)

### Cambiare la precisione di un modello compilato per stadi

Si possono confrontare due piani di bit prima di scaricare frammenti di pesi o avviare la calibrazione.

```sh
c2si lower-stages "$layout" "$manifest_sha" --plan-reuse "$old_sha:$old_plan" "$new_sha:$new_plan"
```

`reuse_decoder_prefix_layers` conta i layer consecutivi riutilizzabili a partire da zero. Se cambia la precisione di un esperto del layer 12, si possono conservare i primi 12 layer. Si avvia `quantize-layer` sul layer 12 passando la ricevuta salvata del layer 11, poi si usa ogni nuova ricevuta per il layer seguente. La quantizzazione a monte modifica lo stato residuo e può cambiare gli esperti selezionati a valle. Se cambia soltanto la precisione della proiezione finale, si conserva tutto il decoder e si ricalibra la proiezione sul suo stato BF16.

A `lower-stages --bits` si passano in ordine le ricevute conservate e quelle nuove. Anche la valutazione con `apply-layer --packed` può riprendere dallo stato salvato allo stesso confine, a parità di righe di ricerca, maschera e impostazioni PLE. Si rivalutano il suffisso modificato e la proiezione finale. Il piano indica la compatibilità delle precisioni. Prima del riuso il compilatore verifica anche sorgente, produttore, impostazioni di calibrazione, righe e integrità dei file. Le vecchie ricevute prive di digest del prefisso richiedono lo stesso hash del piano completo.

## 2. Adattare i dati prima di generare codice

Il compilatore tokenizza i corpora locali e misura il checkpoint originale su righe riservate al gate. Altre righe guidano la ricerca. Quelle di calibrazione espongono le attivazioni che entrano nelle proiezioni. Per Qwen denso, la sensibilità stima l’effetto di larghezze da 3 a 6 bit. `allocate_widths` usa le stime per distribuire un budget di spazio.

`--bits FILE` può fornire direttamente le larghezze. La ricerca densa guidata dalla qualità può tentare più piani. Su MoE serve un obiettivo di dimensione o un piano esplicito, con la possibilità di assegnare larghezze per esperto. [Scelte del compilatore](../../../src/compile.c) · [Valutazione](../../../src/eval/eval.c) · [Precisione mista](weights/mixed-precision.md) · [Esperti](weights/experts.md)

`quantize_model` raccoglie i secondi momenti degli ingressi e propaga nella calibrazione l’effetto dei pesi già quantizzati. Per la matrice query, il formato compatto ruota le righe, sceglie i codici interi con GPTQ e adatta scale e offset. Il runtime applicherà la rotazione corrispondente a ogni nuova attivazione. La stima di sensibilità, la scelta della larghezza e l’adattamento della matrice si possono fare in compilazione perché checkpoint e dati di calibrazione sono già disponibili. `quality_score` prova poi il candidato quantizzato in C sulle righe di ricerca. [Calibrazione](../../../src/quant/calibrate.c#L1486) · [GPTQ e correzione](../../../src/quant/quant.c) · [Punteggi](../../../src/eval/eval.c#L158)

## 3. Scrivere il driver e disporre gli operandi

`lower` aggiunge la matrice query impacchettata a `weights.bin` e mette offset in byte e larghezza nella tabella del layer. `schedule.h` contiene costanti come `MODEL_WIDTH`, `MODEL_HEAD_WIDTH` e `OPERAND_BYTES`, oltre alle tabelle degli operandi, ai dati di rotazione, al piano di prefetch e alle capacità disponibili. `write_forward` scrive C in `forward.h` seguendo l’ordine delle operazioni. Genera un ciclo per il blocco denso ripetuto e chiama le funzioni condivise `norm_tokens`, `attention_layer` e `ffn_layer`. La normalizzazione successiva può incorporare la scrittura sul residuo. Lo schema omette gli argomenti generati. [Lowering denso](../../../src/lower/lower.c#L591) · [Scrittura del forward](../../../src/lower/lower.c#L405)

```text
block_step
  per_token(step_embed)
  per ogni layer
    norm_tokens
    attention_layer -> quant_multiply_many(Q, K, V)
    norm_tokens
    ffn_layer
  norm_tokens
  readout_rows, se servono i logit
```

Il writer decide l’ordine delle operazioni in compilazione. I kernel condivisi ricevono operandi e dimensioni dal programma generato e scelgono il lavoro in base a numero di token, posizione e formato. Per Inkling, `lower_general` genera chiamate per tipo di blocco e una tabella `model_run` con riga dei pesi e indice di stato per ogni applicazione. Gli esperti occupano regioni allineate in `weights.bin.experts`, ordinate per favorire la residenza in memoria. [Lowering generale](../../../src/lower/general.c#L261) · [Scrittura degli esperti](../../../src/lower/lower.c#L108) · [Assembly e C](../hardware/assembly-and-c.md)

### Dove una matrice diventa un operando e una forma diventa codice

Considera una proiezione affine Q4 con 2.304 colonne. I codici a quattro bit, le scale e gli offset appresi rimangono nel payload. Con `MODELC_EMIT_Q4=1` il compilatore fissa nel C generato la larghezza dei gruppi, il passo delle tile e gli indirizzi relativi dei caricamenti. Clang traduce le intrinsics in istruzioni come `USDOT`: mentre genera un token, il processore carica i coefficienti dal payload e li moltiplica per l'attivazione corrente. Più matrici con lo stesso formato e la stessa larghezza possono chiamare quel corpo con offset diversi. Una matrice ternaria o un input con piano residuo segue il proprio percorso. [Generazione Q4](../../../src/lower/quant_emit.h) · [Confronto sul modello reale](../../measurements/evidence.md#retained-inkling-runtime-comparisons)

Il pass sul grafo precede l'assegnazione dei buffer. Tre controller con sorgenti indipendenti possono diventare una sola chiamata. Se il secondo legge l'uscita del primo, la dipendenza impone due passaggi distinti. Con `MODELC_MEMORY_PLAN=1` il compilatore calcola l'ultimo lettore di ogni riga temporanea e può assegnare lo stesso spazio all'operazione successiva. La KV e lo stato del loop hanno durata maggiore. Sul tiny Inkling il pool dei temporanei è sceso da 16 a 13 buffer con logits identici sul prompt e gli stessi token greedy dopo il riavvolgimento del contesto. [Pass del grafo](../../../src/lower/block_plan.c) · [Durata dei buffer](../../roadmap/compiler.md#cmp-memory-plan)

## 4. Collegare, misurare e verificare

`runtime_link` rende disponibili gli header generati ad Apple Clang, che compila `runtime/native.c` per macOS arm64. Il payload principale entra nel Mach-O in sola lettura, in `__MODEL,__weights`. Una build Metal compatibile incorpora anche la libreria degli shader in `__TEXT,__metallib`. Con `--target host`, dopo il primo link, `tune` misura le alternative idonee, per esempio numero di thread e soglie fra backend. Il compilatore aggiunge le impostazioni al piano e rifà il link. Un target nominale usa le impostazioni del profilo. La verifica nativa si svolge in locale e richiede hardware compatibile. La richiesta può ancora scegliere backend, cache o modalità di decode entro le capacità dell’eseguibile. [Linker](../../../src/emit/link.c#L93) · [Tuning](../../../src/lower/tune.c#L1424) · [Fasi del runtime](../runtime/decode-and-prefill.md)

Imposta `MODELC_TMPDIR` a una directory esistente per i file temporanei di C2Si. Gli strumenti Apple continuano a usare il `TMPDIR` ereditato. Se `xcrun --find metal` restituisce uno stub, imposta `MODELC_METAL` al percorso assoluto di un compilatore Metal installato e verificato. L’archivio offline usa gli strumenti della stessa toolchain. La cache del tuning verifica il contenuto della libreria passata al linker. Con gli stessi byte il riuso è possibile anche con una directory temporanea o un percorso del compilatore diversi. [Linker](../../../src/emit/link.c) · [Cache del tuning](../../../src/lower/tune.c)

Il punteggio nativo sulle righe di ricerca controlla l’accordo con il candidato C. Il gate nativo confronta poi elaborazione del prompt e decode a un token con il checkpoint originale. Controlla stato di uscita e report JSON. Se il gate di qualità fallisce, il compilatore può lasciare il binario su disco quando concorda col candidato C.

Se lo scarto supera la soglia di fedeltà, lo rimuove. Le compilazioni dense misurate hanno usato pannelli riservati distinti. [Verifiche del compilatore](../../../src/compile.c#L869) · [Protocollo di misura](../measurements/protocol.md) · [Risultati misurati](../measurements/results.md)

## Ispezionare i file

Esegui l’esempio dalla radice del repository con compilatore, checkpoint e corpora disponibili. `build/qwen-lowered` deve essere una directory nuova.

```sh
MODEL_DIR=data/models/qwen2.5-0.5b-instruct
build/c2si inspect "$MODEL_DIR"
build/c2si compile "$MODEL_DIR" -o build/qwen --target host --reduction 70 \
  --corpora data/corpora --keep-build build/qwen-lowered
build/qwen info
```

| File | Contenuto |
|---|---|
| `schedule.h` e `forward.h` | Costanti del modello e del target, offset, layout e chiamate generate. Si conservano con `--keep-build`. |
| `weights.bin` | Matrici impacchettate e operandi ausiliari, ad esempio bias e norme. Il payload esclude i buffer FP del compilatore e il contenitore safetensors originale. |
| `build/qwen` | Istruzioni native e payload principale mappato. Un MoE richiede anche `OUTPUT.experts`. I comandi a ID di token caricano il modello compilato senza il checkpoint principale. |
| `build/qwen.json` e copie del tokenizer | Larghezze, esiti di qualità, hash, tuning e misure disponibili. I file disponibili del tokenizer e del template vengono copiati accanto al binario se concorda col candidato C. La chat usa il tokenizer e i metadati corrispondenti. |

`build/c2si link build/qwen-lowered/schedule.h build/qwen-lowered/weights.bin build/qwen-relinked` riusa gli operandi già adattati per cambiare solo il runtime. Un checkpoint diverso o una nuova scelta di quantizzazione richiedono altro lavoro del compilatore. Il processo nativo continua a regolare lo stato che dipende dalla richiesta, comprese KV e slot degli esperti. [CLI e chat](../interfaces/cli-and-chat.md) · [Contesto e cache](../runtime/context-and-cache.md) · [Opzioni di compilazione](../../spec.md)

---

[Indice](../README.md) · [Prima · Il layer 8 di Inkling](../thesis/inkling.md) · [Dopo · Precisione mista](weights/mixed-precision.md)

## Che cosa riproduce un lowering dalla sola cache?

Sul M4, C2Si ha riusato il piano delle larghezze e la cache di calibrazione completa di Inkling, ha rigenerato gli header e ha collegato un nuovo eseguibile. Il core e il file degli esperti hanno gli stessi digest SHA-256 della build originale da 10,91 GB. Le visite restano 48. Il compilatore condivide dati in sola lettura fra visite ripetute e riduce da 48 a 36 le righe memorizzate nella tabella delle associazioni. Il lowering dalla sola cache è durato 195,63 s, di cui 118,2 s attribuiti alle letture dalla cache. Dopo aver convalidato i record ha saltato 7.903.641.600 byte di attivazioni di calibrazione salvate. Il link è durato 18,85 s, di cui 6,8 s nella fase del linker. Con il limite di 4 GiB, il picco di RSS campionato è stato di 1.949,58 MiB durante il link. Sono i tempi dei due comandi completi con quella cache. [Misure per fase](../../measurements/evidence.md#second-lowering-from-the-inkling-calibration-cache)

Il confronto usa un relink dagli header conservati (A) e l’eseguibile con gli header rigenerati (B). Il codice macchina in `__TEXT,__text` passa da 557.932 a 470.480 byte. La sezione azzerata `__bss` cresce da 242.031.960 a 250.420.584 byte e `__common` rimane a zero. Il file eseguibile si riduce di 82.016 byte. Sono dimensioni del pacchetto. Una prova separata a 6 GiB ha misurato i buffer effettivamente allocati dal runtime. In B, gli slot assegnati dal compilatore riducono il pool da 15 a 14 buffer (135 → 126 MiB), con chiamate dirette e con l’interprete. Da A a B il pool passa da 144 a 126 MiB. Il picco RSS del gruppo nel confronto tra i due pacchetti è di 5.417,45 MiB. [Mach-O, header e contatori di memoria](../../measurements/inkling-lowering-qualification.json)

Entrambi i relink hanno riprodotto cinque righe archiviate di prefill e cinque di decode passo per passo dell’eseguibile originale. Il gate completo riguarda l’originale. Sulla stessa continuazione breve, i due binari e le quattro combinazioni di dispatch e allocazione hanno dato gli stessi checksum dei logit. Nei due blocchi ABBA, B ha impiegato 76,11 e 20,45 ms in più nel prefill. Nel decode lo scarto ha cambiato segno (+8,69 e −6,04 ms). Anche i tempi di decode della matrice a quattro blocchi variano. La prova verifica codice macchina più piccolo, meno buffer allocati e parità degli output su questi input. Restano da misurare richieste lunghe ed energia. Dopo aver verificato le copie conservate, il runner ha eliminato file temporanei per 10.899.949.699 byte logici. [Gate di qualità](../../measurements/inkling-gate.json) · [Matrice e confronto dei pacchetti](../../measurements/evidence.md#second-lowering-from-the-inkling-calibration-cache)
