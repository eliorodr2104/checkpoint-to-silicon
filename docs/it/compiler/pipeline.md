# Dal checkpoint all’eseguibile

[English](../../en/compiler/pipeline.md) · **Italiano** · [Español VE](../../es-VE/compiler/pipeline.md)

C2Si specializza sia la **rappresentazione del checkpoint** sia il **programma che lo esegue**. La quantizzazione decide quali coefficienti conservare e in che formato. Il lowering traduce in C la sequenza delle operazioni, le dimensioni e le posizioni degli operandi. La toolchain di sistema compila quel C insieme ai kernel del runtime. Seguiamo la prima proiezione query di Qwen2.5-0.5B-Instruct lungo questo percorso.

## 1. Associare i tensori alle operazioni

Il checkpoint dichiara `model_type=qwen2`, 24 layer, larghezza 896 e 14 teste di attenzione per le query e due per chiavi e valori, da 64 elementi per testa. La matrice `model.layers.0.self_attn.q_proj.weight` ha 896 righe e 896 colonne. Le matrici di chiavi e valori hanno 128 righe ciascuna. Embedding e readout condividono i pesi. Puoi ispezionare questa struttura prima della calibrazione. Il test del modello verifica le forme, il BF16 del checkpoint e la condivisione del readout. [Test del checkpoint](../../../tests/test_model.c) · [Ricette](../../../src/frontend/recipes.c)

`main` chiama `compile_model`, che passa il checkpoint a `model_open`. Il loader mappa i safetensors in sola lettura. `compose` trova la ricetta `qwen2` e associa il nome della matrice alla posizione `SLOT_Q` dell’operazione `attn`. Il risultato contiene operazioni tipizzate e la lista ordinata delle applicazioni. Un blocco Qwen esegue normalizzazione, attenzione, scrittura sul residuo, normalizzazione, feed-forward e un’altra scrittura. In Inkling la lista può tornare allo stesso layer, con gli stessi pesi e uno stato distinto per attenzione o convoluzione. [CLI](../../../src/main.c) · [Compilatore](../../../src/compile.c#L592) · [Loader](../../../src/frontend/model.c#L250) · [Composizione](../../../src/frontend/compose.c#L318)

L’importatore sceglie la ricetta del checkpoint prima di aprire i tensori. Legge il file di configurazione una sola volta e usa lo stesso oggetto per costruire il grafo. La ricetta dichiara il layout dei pesi e la regola di normalizzazione dei pesi top-k del router. Il riferimento e gli operatori generati ereditano la stessa regola. Una nuova famiglia richiede ancora una ricetta per gli aspetti semantici che le forme dei tensori non permettono di ricostruire.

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
