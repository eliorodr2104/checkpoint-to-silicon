# Quando conviene compilare un modello per un Mac?

[English](../../en/thesis/README.md) · **Italiano** · [Español VE](../../es-VE/thesis/README.md) · [Indice del manuale](../README.md)

Immagina di distribuire un modello in un’app. A ogni richiesta cambiano le parole del prompt, ma il numero di teste di attenzione, le dimensioni delle proiezioni e i coefficienti appresi sono gli stessi. **Quali decisioni possiamo prendere prima della prima richiesta, e come dimostriamo che ne vale la pena?** È la domanda della tesi.

C2Si tenta due interventi distinti. Cambia la rappresentazione numerica dei pesi per ridurre quanti byte occorre conservare e leggere. Poi genera un programma per quella composizione che chiama i kernel con l’ordine, le forme e i layout già determinati. Il primo intervento può cambiare le predizioni. Il secondo può introdurre un errore di implementazione anche quando i pesi sono giusti. Servono due confronti per distinguere le cause. [Dalla configurazione al binario](../compiler/pipeline.md) · [Come si confrontano le tre esecuzioni](../measurements/protocol.md)

## 1. Perché partire da un token?

In una proiezione densa, il decode calcola un prodotto matrice-vettore per il nuovo token. Se il peso viene letto dalla memoria, farlo passare da quattro a tre bit riduce la parte del trasferimento attribuibile ai codici. Bisogna comunque leggere scale e metadati, preparare l’attivazione, fare il prodotto e consegnare il risultato all’operazione successiva. Su memoria unificata CPU e GPU accedono alla stessa memoria fisica. Il lavoro per alimentare le rispettive unità di calcolo può essere molto diverso.

Su una precedente build mista di Inkling, il profiler attribuiva circa 2,56 GB di pesi a un token. Il tempo era 68,7 ms, di cui 49,3 nelle fasi dei worker e 19,4 fra le fasi. Dividere 2,56 GB per 0,0687 s dà circa 37 GB/s di traffico stimato sull’intero passo.

Accelerare un prodotto dentro un worker incide solo sulla sua parte di quei 49,3 ms. Il profilo spiega perché un microbenchmark di moltiplicazione, da solo, predice male la velocità della chat. [Profilo e condizioni](../../measurements/evidence.md#routed-weights-and-trained-loops)

Durante il **prefill** si conoscono già tutti i token del prompt. Le proiezioni possono lavorare su più righe insieme e riusare i pesi prima di passare alla matrice successiva. Diventano importanti la forma dei blocchi, la preparazione degli operandi e il costo di inviare e sincronizzare il lavoro. Ecco perché sullo stesso M4 conviene misurare separatamente il tempo fino al primo token e il tempo fra due token generati. [Dal prompt alla generazione](../runtime/decode-and-prefill.md) · [Quali istruzioni fanno il lavoro](../hardware/assembly-and-c.md)

## 2. Cosa possiamo togliere dal checkpoint?

| Decisione | Cosa cambia nel modello distribuito | Quale prova serve |
|---|---|---|
| Ridurre i bit di una matrice | I valori appresi diventano codici e scale. Il layout viene scelto per il kernel che li leggerà. | Misurare l’errore lungo le attivazioni realmente osservate, poi le predizioni su testo tenuto da parte. |
| Usare il ternario o potare un esperto | Il ternario conserva tre livelli. La potatura elimina il blocco dei pesi e cambia quali esperti possono ricevere quel token. | Misurare il danno locale e verificare insieme tutte le scelte sul modello intero. |
| Riutilizzare una matrice | Se il checkpoint condivide già i pesi, più operazioni possono puntare agli stessi dati. Imporre la condivisione a due pesi appresi separatamente modifica la funzione. | Verificare che ogni applicazione conservi il proprio stato oppure misurare il danno della sostituzione. |
| Generare la sequenza di calcolo | Il driver contiene chiamate e riferimenti ai pesi. Il router sceglie ancora gli esperti in funzione dell’input. | Confrontare l’eseguibile con il candidato numerico sugli stessi token. |

Il [caso Inkling, dal file a un token](inkling.md) segue tre di queste decisioni sullo stesso layer. I capitoli su [precisione mista](../compiler/weights/mixed-precision.md), [esperti](../compiler/weights/experts.md) e [riuso delle matrici](../compiler/weights/matrix-reuse.md) spiegano come si prendono e cosa succede quando falliscono.

## 3. Quali esperimenti sostengono la tesi?

**La CPU può essere competitiva in decode.** Sul base M4, con Qwen2.5-0.5B residente e senza token proposti in anticipo, la build q70 ha generato 185–230 token/s. Ollama su GPU si collocava intorno a 168–172. Il payload q70 era di 296 MB e il Q4_K_M di Ollama di 397 MB. Il confronto misura le due configurazioni complete. Per attribuire la differenza al compilatore a parità di qualità manca la valutazione di Ollama sugli stessi pannelli.

**Il risultato cambia con la fase e con la grandezza del prompt.** A 128 token, il prefill SME ha raggiunto 2.312 token/s contro i 2.125 di Ollama GPU. A 512, i valori erano 2.617 e 3.104. Nella stessa campagna SME richiedeva 2,7 mJ per token di prompt a 512 posizioni, contro 4,5 per Metal nel nostro binario. Il confronto energetico riguarda questi due percorsi e i canali misurati. [Dati e condizioni](../measurements/results.md) · [Come leggere i joule](../hardware/memory-and-energy.md)

**La generalità si mette alla prova cambiando checkpoint.** Lo stesso compilatore ha prodotto un Qwen2.5-1.5B da 926 MB: a 512 token di prompt, 555 token/s di prefill e 98 di decode, con perplessità nativa +1,24% EN e +2,85% IT rispetto al checkpoint. Dimostra che la compilazione e il controllo di qualità hanno funzionato su una seconda taglia. Un confronto di velocità con Ollama su quella taglia richiede una misura dedicata.

Con Qwen3-30B-A3B la build da 12,61 GB ha superato i cinque pannelli nativi in decode e ha raggiunto +5,23% sul codice in prefill, oltre il limite di +5%. Su Qwen2.5-0.5B forzare la condivisione fra layer adiacenti ha peggiorato la perplessità dell’81% in inglese e del 217% in italiano anche dopo la distillazione provata. Sono due modi diversi di smentire una versione troppo ampia della tesi. [Registro sperimentale](../../measurements/evidence.md) · [Condivisione e fattorizzazione](../compiler/weights/matrix-reuse.md)

## 4. Quando si ripaga la compilazione?

Per un’app che usa spesso lo stesso modello, il costo iniziale si può confrontare con il tempo risparmiato per richiesta. A parità di qualità e di lavoro, se il vantaggio misurato è positivo, il punto di pareggio in richieste è circa `tempo di compilazione / tempo risparmiato per richiesta`.

Il denominatore deve comprendere prefill e decode nelle proporzioni del carico reale. Un editor che completa poche parole dopo un prefisso già noto ha esigenze diverse da un lettore che riassume ogni volta un documento nuovo.

Cambiare i pesi o la composizione richiede nuovi artefatti. Un modello a esperti richiede anche il file laterale. Un aumento del contesto può togliere spazio agli esperti residenti e spostare il costo verso l’I/O. Le misure pubblicate riguardano il Mac provato e le ricette che il compilatore sa ricostruire. [Contesto e residenza](../runtime/context-and-cache.md) · [Copertura dei modelli](../support/matrix.md)

**Continua con il [caso Inkling](inkling.md)** per vedere nel prodotto reale che cosa occupa byte, che cosa diventa C e quale confronto resta da superare.

---

[Indice](../README.md) · [Dopo · Il layer 8 di Inkling](inkling.md)
