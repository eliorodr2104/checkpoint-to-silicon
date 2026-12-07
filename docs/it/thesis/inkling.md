# Seguire il layer 8 di Inkling, dal checkpoint a un token

[English](../../en/thesis/inkling.md) · **Italiano** · [Español VE](../../es-VE/thesis/inkling.md) · [Tesi](README.md)

Consideriamo una domanda precisa. Il modello pubblicato contiene 128 esperti nel layer 8. Se il compilatore assegna tre livelli all’esperto 3 ed elimina l’esperto 31, quali byte trova il Mac quando deve generare la parola successiva? Possiamo rispondere seguendo le tabelle generate nella compilazione reale da 10,91 GB, prima del tuning finale. I numeri di layer e di esperto partono da zero.

## Prima della compressione esiste già un programma

`model_open` legge il checkpoint. La ricetta collega i tensori alle operazioni che li consumano. Il modello conserva 24 layer e applica i 12 centrali tre volte. Per token risultano `6 + 3 × 12 + 6 = 48` visite. Il riferimento del compilatore esegue questa composizione con i pesi pubblicati. Per gli esperti, il lettore decodifica NVFP4 o MXFP8 e separa le righe intercalate di gate e up. Il confronto parte quindi da un checkpoint che ha già una propria quantizzazione. [Apertura](../../../src/frontend/model.c#L250) · [Composizione](../../../src/frontend/compose.c) · [Lettore dei pesi](../../../src/frontend/nvfp4.c)

Dentro `compile_model`, il riferimento di qualità viene fissato prima di cambiare i pesi. Per questo MoE il compilatore usa la sensibilità misurata o recuperata dalla cache, assegna le larghezze e passa la scelta a `quantize_model`. I 12.800 token di calibrazione servono a osservare gli ingressi delle proiezioni.

I 90 esempi dei pannelli di ricerca servono a valutare il candidato completo. Valutare il modello sulle frasi usate per adattarlo risponderebbe a una domanda diversa. [Ordine delle chiamate](../../../src/compile.c#L632) · [Calibrazione delle visite](../../../src/quant/calibrate.c)

## Cinque vicini di tabella, cinque destini

`write_experts` emette `model_experts[layer][id]` in `schedule.h`. Ogni coppia contiene un offset nel file degli esperti e un identificatore di formato. Ecco cinque voci lette nella stessa riga generata.

| ID nel layer 8 | Offset nel file, byte | Formato | Cosa significa alla prossima richiesta |
|---:|---:|---|---|
| 0 | 7.531.134.976 | 4 bit | Il blocco contiene i dati per le tre proiezioni dell’esperto. |
| 2 | 4.648.402.944 | 3 bit | Stessa operazione, con un diverso numero di bit per coefficiente. |
| 3 | 7.678.214.144 | T1 | I coefficienti ternari occupano cinque trit per byte, oltre alle scale. |
| 26 | 9.896.607.744 | 2 bit | Il kernel riceve la rappresentazione affine a 2 bit. |
| 31 | 0 | P0 | Il formato zero esclude l’esperto. Nessun blocco di pesi gli è riservato. |

Si guarda il **formato** per riconoscere una potatura. Un esperto valido può iniziare al primo byte del file. Gli offset dipendono dall’ordine di collocamento scelto da questa build. Lo stesso ID continua a identificare lo stesso esperto per il router anche quando cambia la sua posizione su disco. [Scrittura del file e delle tabelle](../../../src/lower/lower.c#L108) · [Distribuzione completa dei formati](../../measurements/evidence.md#expert-widths-in-the-linked-inkling-build)

## Che cosa contiene il C generato?

`lower_general` attraversa le operazioni e i loro riferimenti ai pesi. Nel `forward.h` di questa build, `model_run` contiene 48 voci. Le tre visite al layer 8 indicano lo stesso layer e gli indici di stato dell’attenzione locale **7, 17 e 27**. Il kernel trova gli stessi coefficienti. Le chiavi, i valori e lo storico della convoluzione dipendono invece dalla visita. Fondere questi stati cambierebbe la predizione anche mantenendo identica ogni matrice. [Generatore dei blocchi](../../../src/lower/general.c#L261) · [Come funziona il riuso](../compiler/weights/matrix-reuse.md)

Il driver generato chiama funzioni come `attention_block` e `moe_block` con i riferimenti del layer e dello stato corrente. `runtime_link` compila il runtime con questi header e incorpora il payload principale nella sezione di sola lettura `__MODEL,__weights` del Mach-O. Gli esperti arrivano in un file adiacente con suffisso `.experts`.

Ciò che diventa istruzioni macchina è il programma che orchestra ed esegue le operazioni. Il numero appreso da una proiezione rimane un dato numerico, eventualmente ricodificato. [Linker e verifica della dimensione](../../../src/emit/link.c#L93) · [Istruzioni e operandi](../hardware/assembly-and-c.md)

Una chiamata generata per una delle visite successive al layer 8 rende visibile il confine.

```c
moe_block(&sliding_looped_o13, &w->o13_mlp, r->next, r->next_layer,
          r->layer, b[2], T, b[3], moe_hidden, moe_up, r->plan + 3);
```

Qui `r->layer` seleziona il layer memorizzato, `T` è il numero effettivo di righe di input e `w->o13_mlp` descrive gli operandi MoE. Il codice passa riferimenti e forme. I valori appresi si trovano nei dati a cui i riferimenti puntano. [Generatore di forward.h](../../../src/lower/general.c#L453)

## Cosa succede se il router sceglie l’esperto 3?

1. **Selezione.** `moe_select` calcola i punteggi sigmoidali e usa il bias per scegliere gli otto ID. Maschera l’esperto 31 prima della selezione. Per combinare le uscite normalizza i punteggi sigmoidali dei selezionati e applica la scala del routing. Gli ID effettivi cambiano con l’attivazione del token. [Codice del router](../../../runtime/tech/moe.c#L21)
2. **Lettura.** Se l’esperto 3 è selezionato e il suo contenuto non è già in uno slot, `read_slot` legge il blocco all’offset riportato sopra. `t1_unpack` espande gate, up e down dentro lo slot nella disposizione attesa dai kernel a 2 bit. L’espansione riguarda questa copia di lavoro. Il file conserva i trit. [Lettura ed espansione](../../../runtime/native.c#L2526)
3. **Calcolo.** `moe_block` coordina le proiezioni gate e up, l’attivazione, la proiezione down e l’accumulo pesato. Una proiezione ternaria esegue ancora un prodotto con l’attivazione corrente. L’esperto 31 non ha un blocco gate/up/down e resta escluso dalla somma. Sono ancora presenti la sua riga nel router, il bias e i metadati. Alla visita successiva il router decide nuovamente. [Esecuzione degli esperti](../../../runtime/tech/moe.c#L308)

## Quale affermazione regge alla verifica?

La tabella dimostra che la compilazione **ha davvero emesso** pesi ternari ed escluso esperti. La dimensione iniziale distribuibile è 955.933.600 byte di eseguibile più 9.951.903.744 di esperti. Questi numeri non misurano il danno sulla generazione. Sul candidato C il pannello codice ha dato **+5,531%** di perplessità contro una soglia di +5%.

Questo risultato aggrega le modifiche a tutto il modello. Per isolare il contributo del ternario servirebbe un confronto con gli stessi dati e budget cambiando la scelta in esame. [Prove per pannello](../../measurements/evidence.md#compilation-with-constrained-memory) · [Dal candidato al gate nativo](../measurements/protocol.md)

Con un output conservato tramite `--keep-build DIR`, leggi `DIR/schedule.h` per ricostruire offset e formati, e `DIR/forward.h` per verificare le visite. Per seguire la scelta di un singolo coefficiente, continua con [la calibrazione di una matrice](../compiler/weights/mixed-precision.md).

---

[Indice](../README.md) · [Prima · La tesi](README.md) · [Dopo · La compilazione](../compiler/pipeline.md)
