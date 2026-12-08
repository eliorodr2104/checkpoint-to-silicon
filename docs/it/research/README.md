# Domande e risultati della ricerca

[English](../../en/research/README.md) · **Italiano** · [Español VE](../../es-VE/research/README.md)

Gli esperimenti chiedono quali risparmi restano quando dal checkpoint originale si passa a un eseguibile più piccolo su Apple Silicon. Per leggere un risultato, individua cosa cambia, cosa resta fisso e quale osservazione potrebbe smentire la conclusione. Errore di una proiezione, accordo fra nativo e C, perplessità su dati riservati e tempo trascorso rispondono a domande diverse. [Tesi](../thesis/README.md) · [Protocollo di misura](../measurements/protocol.md) · [Dettagli delle prove](../../measurements/evidence.md)

## Quanto errore sui pesi può assorbire la calibrazione?

GPTQ usa statistiche di calibrazione per propagare l’effetto dell’arrotondamento ai coefficienti ancora da adattare. C2Si assegna le larghezze con stime di sensibilità e verifica il candidato nativo su pannelli riservati. Le due build Qwen dense misurate sono passate in inglese e in italiano. Sul quarto di esperti meno usato di un layer Inkling, il ternario e i 2 bit hanno dato KL simile, mentre la potatura ha alzato l’errore.

Nel Qwen3 MoE completo misurato, il codice in prefill ha invece mancato la soglia. Una prova promettente su un layer richiede un candidato completo a parità di byte impacchettati e il gate nativo su tutti i pannelli serviti. [Articolo GPTQ](https://arxiv.org/abs/2210.17323) · [Opzioni per gli esperti](../compiler/weights/experts.md) · [Risultati sui modelli](../measurements/results.md)

Le sonde strutturali rispondono a una domanda più ristretta. `structure_measure` azzera le proiezioni di uscita dell’attenzione e di down per simulare il salto di un layer. In una seconda prova azzera i canali FFN più deboli secondo la loro norma pesata dalle attivazioni. Si misura la divergenza in uscita mantenendo le forme del riferimento. `structure_ratios` confronta il KL stimato per byte risparmiato con quello di togliere un bit al piano corrente. [Sonda strutturale](../../../src/analysis/sensitivity.c#L384)

Le sonde per rango basso e delta usano un rapporto fra errori locali di proiezione, con un denominatore diverso. La stima a rango basso mette in conto due fattori FP16 nei byte risparmiati e misura la coda dei valori singolari del residuo. La prova delta quantizza il residuo. Nel conto finale occorre aggiungere i due byte di scala per riga. [Stima a rango basso](../../../src/analysis/sensitivity.c#L239) · [Prova delta](../../../src/analysis/sensitivity.c#L190) · [Rapporti del report](../../../src/compile.c#L341)

Il numero totale dei pesi da solo non dice quanta calibrazione serve. Il secondo momento costruito su 4.096 osservazioni ha rango al massimo 4.096 prima dello smorzamento, meno delle 4.864 dimensioni dell’ingresso di down in Qwen2.5-0.5B. Nella misura registrata, l’errore di quella proiezione sui dati riservati era da 1,8 a 5,7 volte quello di calibrazione. [Scelta delle righe di calibrazione](../../../src/compile.c#L36)

Un esperto vede solo i token che gli vengono instradati. Un loop addestrato può fornire più visite agli stessi pesi. Il rapporto fra token e parametri totali nasconde entrambi gli effetti. Adattare codici o una piccola correzione richiede dati diversi dal riaddestramento di layer per condividere i pesi.

I tentativi misurati di condivisione e fattorizzazione sul denso hanno perso a parità di byte. Una nuova trasformazione strutturale avrebbe evidenza favorevole se il binario ottenuto superasse il piano a precisione mista di pari dimensione su righe indipendenti. [Calibrazione per applicazione](../../../src/quant/calibrate.c) · [Risultati strutturali](../../measurements/evidence.md#what-did-not-transfer-to-the-runtime)

## Dove si perde tempo quando Inkling ripete un layer?

oMLX conserva gli esperti in slot di memoria riutilizzabili tra le visite allo stesso layer. Nella prova su M4 Pro, tenere in RAM metà degli esperti ha permesso di elaborare un prompt da 14.800 token. Sul prompt corto, però, la generazione è scesa da 48,4 a 20,4 tok/s. È una misura del ramo sperimentale dell’autore. Su M4 Air con tutti gli esperti di Mini già in RAM, streamlx ha ridotto del 44% il numero di lanci dei kernel e ha misurato un passaggio da 17,81 a 18,61 tok/s in decode. [Cache di oMLX](https://github.com/jundot/omlx/pull/5657) · [Fusioni misurate da streamlx](https://github.com/srcterm/streamlx/pull/20)

Per C2Si questo suggerisce due prove diverse. Con gli stessi pesi e lo stesso routing, contiamo per ogni visita quanti byte l’eseguibile richiede e quanto aspetta il token. Poi, a memoria fissata, confrontiamo il piano di precisione più piccolo con il riferimento originale su tutti e cinque i domini. Il costo di un kernel si può isolare mantenendo uguali pesi, cache e token. [Confronto fra implementazioni e condizioni di prova, in inglese](../../en/research/loop-serving.md) · [Misure locali](../../measurements/inkling-loop.json)

Sul nostro M4, con tre passate, un prompt di 1.024 token e un limite di 4 GiB, il decode ha passato circa il 79% del tempo ad aspettare i pesi degli esperti. Abbiamo anche fuso la convoluzione dopo il blocco MLP con la somma residua. Su 154 passi sintetici ogni byte di output e di storia è risultato identico. Su otto misure alternate la mediana è stata 1,396 µs per le due operazioni attuali e 1,446 µs per quella fusa. Il confronto indica dove concentrare il prossimo esperimento. Vogliamo tenere in RAM gli esperti selezionati più volte. [Contatori nativi e misure sulla fusione](../../measurements/inkling-loop.json)

## Quale hardware conviene per ogni fase?

Nel carico Qwen denso provato, decode CPU e prefill GPU hanno prevalso in parti diverse del confronto. Su tiny Inkling, il test ibrido confronta i punteggi per riga a formati KV fissati e controlla invii e tempi effettivi su Metal. Gli offload selezionati hanno dato gli stessi punteggi del percorso CPU equivalente sulle righe provate. La combinazione era più lenta contando invii e attese.

Un kernel più rapido o un punteggio coincidente è evidenza per un’operazione. Per misurare il modello intero servono tempi a parità di input e qualità. Il confronto energetico include entrambi i canali registrati. [Unità di esecuzione](../hardware/execution-units.md) · [Test ibrido](../../../tests/check_hybrid.py) · [Contabilità dell’energia](../hardware/memory-and-energy.md)

Le sonde Core ML inseriscono operazioni dense sintetiche in un programma Core ML. Il risultato int8 per canale riguarda un solo prodotto matriciale a 256 posizioni. Il test dei formati usa più FFN sintetici e legge dal piano di calcolo l’unità preferita per le convoluzioni. Nei formati provati a gruppi di 64, il lavoro è ricaduto su CPU.

Un prodotto supportato dimostra una forma e un layout. Per misurare un’inferenza su ANE servono collocazione delle operazioni e tempi del resto del grafo, compresi attenzione, stato, routing e sincronizzazione. Il runtime nativo di C2Si usa CPU e Metal. [Prova dei formati Core ML](../../../bench/ane/ane_formats.py#L46) · [Misure ANE](../../measurements/evidence.md#what-did-not-transfer-to-the-runtime)

## Come cambia la memoria al crescere del contesto?

L’articolo KIVI quantizza le chiavi per canale e i valori per token con uno schema asimmetrico a 2 bit. C2Si riprende la separazione fra layout con un’aritmetica propria. `kivi_pack` usa chiavi int8 simmetriche, con una scala per canale su un gruppo completo di norma da 128 posizioni. Il formato 4 conserva la cache FP16 e aggiunge questi codici sopra la soglia configurata. Il formato 5 conserva chiavi complete e valori in int8, con scale dei valori per riga e le chiavi recenti in un ring FP16.

I ring separati dell’attenzione locale restano FP16. I vantaggi riportati dall’articolo valgono per la sua implementazione. Qui il formato 4 può aumentare la memoria residente anche quando la lettura dei codici accelera il decode. [Articolo KIVI](https://arxiv.org/abs/2402.02750) · [Impacchettamento delle chiavi](../../../runtime/native.c#L673) · [Scrittura del formato compatto](../../../runtime/native.c#L714) · [Contesto e cache](../runtime/context-and-cache.md)

Il riavvolgimento può cadere in un gruppo parziale o oltre una finestra conservata. `restart_position` controlla il punto da cui ripartire. I test confrontano gli ID greedy di richieste ripetute e riavvolte con quelli di richieste nuove nei vari formati KV. Una differenza a parità di opzioni smentirebbe la validità di quel riuso anche se fosse più veloce.

A contesto lungo vanno confrontati perdita nativa, tempi e memoria effettivamente mappata o residente rispetto a FP16. Byte letti per gli esperti ed eventi di memoria virtuale aiutano a capire se parte del costo si è spostata sulle letture. [Calcolo del riavvio](../../../runtime/native.c#L2998) · [Test nativo di riavvolgimento](../../../tests/test_inkling_native.c#L139) · [Protocollo di memoria](../measurements/protocol.md)

## Quando le proposte riducono il lavoro?

Il prompt lookup copia i token che seguono una precedente occorrenza dello stesso suffisso di ID. Il test con un prompt ripetuto richiede almeno una proposta accettata e gli stessi ID greedy della generazione senza proposte. La fixture di DSpark usa un sidecar BF16 controllato per verificare proposte accettate e rifiutate, due richieste `serve` e il fallback se manca il sidecar.

Sono prove della verifica del modello principale e del ripristino dello stato. La velocità del drafter ufficiale su testo vario resta da misurare. [Articolo sul decode speculativo](https://arxiv.org/abs/2211.17192) · [Prompt lookup](../../../runtime/native.c#L3195) · [Test del prompt ripetuto](../../../tests/test_inkling_native.c#L348) · [Test DSpark](../../../tests/test_dspark_schema.py#L110)

Lo strumento di replay stima il punto di pareggio dai costi di verifica e da un tasso di accettazione ipotizzato. Nella misura reale contano anche il lavoro per produrre le proposte, i suffissi scartati e gli esperti letti da un blocco di verifica più lungo. Con i pesi reali di DSpark, il primo confronto è sugli ID greedy rispetto a `MODEL_DRAFT=0`.

Poi si misurano token accettati e tempo di decode su input non ripetuti a pari memoria. Anche un drafter corretto può rallentare se questi costi superano il lavoro risparmiato. [Replay e stima dei costi](../../../tools/replay.py) · [Scelta della profondità](../../../runtime/native.c#L3256) · [Verifica nel runtime](../runtime/decode-and-prefill.md)

## Quanto lavoro si può riusare fra compilazioni?

La calibrazione dipende dallo stato lasciato dalle operazioni già quantizzate. Un segmento di cache compatibile recupera sia i codici impacchettati sia lo stato delle attivazioni che ne risulta. Il confronto tiny ha controllato il candidato recuperato. La build reale di Inkling a memoria limitata ha ripristinato tutti i 24 layer calibrati prima della ricerca C. Il tempo della ripresa misura il lavoro rimasto.

L’equivalenza con una build a freddo si può verificare confrontando payload e punteggi a parità di input e opzioni. Per confrontare due tempi a freddo occorre indicare anche il lavoro di riferimento, sensibilità, calibrazione, tuning e gate effettivamente eseguito. [Cache di calibrazione](../../../src/quant/calibrate.c) · [Pipeline](../compiler/pipeline.md) · [Misure a freddo e in ripresa](../../measurements/evidence.md#compilation-with-constrained-memory)

## Qual è il rapporto con gli altri compilatori?

MLC LLM compila una libreria per il modello e per un target come Metal. Llamafile distribuisce l’inferenza in un unico file. Su Apple Silicon, C2Si studia l’effetto congiunto della precisione calibrata, del piano specifico del modello e dell’unità di calcolo su latenza, energia ed errore di previsione. Il confronto numerico con Ollama copre i carichi M4 indicati. Manca la verifica di qualità di Ollama sugli stessi token riservati. [MLC LLM](https://github.com/mlc-ai/mlc-llm/blob/main/docs/compilation/compile_models.rst) · [Llamafile](https://github.com/mozilla-ai/llamafile) · [Carico misurato](../measurements/results.md)

---

[Indice](../README.md) · [Prima · Risultati](../measurements/results.md) · [Dopo · Modelli supportati](../support/matrix.md)
