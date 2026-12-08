# Matrice di supporto

[English](../../en/support/matrix.md) · **Italiano** · [Español VE](../../es-VE/support/matrix.md)

La ricetta riconosce i tensori del checkpoint e costruisce le operazioni. Il riferimento C le esegue per la calibrazione e la valutazione. Il lowering genera il piano nativo, il driver di forward e gli operandi impacchettati. La presenza di una ricetta, la prova di un singolo kernel e la qualifica di un modello intero attestano cose diverse. Parti da `build/c2si inspect MODEL_DIR`. Per un eseguibile già compilato, `"$BIN" info` mostra le sue capacità. [Ricette](../../../src/frontend/recipes.c) · [Lowering](../../../src/lower/lower.c) · [Capacità native](../../../runtime/native.c)

| Modello o tecnologia | Ricetta e riferimento C | Lowering e prove sul nativo |
| --- | --- | --- |
| Qwen2 / Qwen2.5 denso | Ricetta Qwen2 e riferimento per modelli densi. | Prove di link e Metal su tiny Qwen2. Compilazioni e gate nativi storici su Qwen2.5-0.5B-Instruct e 1.5B-Instruct. |
| Qwen3 denso | Ricetta Qwen3 con normalizzazione di Q e K quando presente. | Prove di funzionalità su tiny Qwen3. Il driver Metal per i modelli densi rifiuta le normalizzazioni di Q e K. |
| Qwen3 MoE | Ricetta Qwen3 MoE e riferimento con routing degli esperti. | Prove di qualità e runtime su tiny. Qwen3-30B-A3B completo ha eseguito lo streaming degli esperti. Sulla build misurata sono passati tutti i cinque pannelli di decode. Il pannello di prefill sul codice ha superato la soglia. |
| Inkling 2 Mini | Ricetta con loop, residui per blocco, attenzione globale e locale, convoluzioni e routing sigmoidale. Il riferimento legge gli operandi NVFP4 e MXFP8 degli esperti nel checkpoint. | Driver CPU generale con file degli esperti impacchettati. Prove tiny di fedeltà nativa, contesto e offload Metal selettivo. Sulla build reale uniforme c’è un confronto breve fra nativo e C. L’eseguibile misto originale da 10,91 GB ha superato il gate indipendente sui cinque domini in entrambe le modalità. Il relink a pesi invariati ha verifiche di parità separate. [Risultati del gate](../../measurements/evidence.md#full-held-out-inkling-gate) |
| Llama, Mistral, Qwen2 MoE, Mixtral | Ricette per configurazione e tensori e operazioni di riferimento condivise per le forme supportate. | Il lowering comune copre le composizioni compatibili. La pagina delle misure identifica le prove effettive sui checkpoint completi. |
| Decoder testuale Qwen4 | Il riferimento C compone DeltaNet, attenzione gated, hyper-connections, esperti instradati e condivisi e lettura delle righe PLE tramite hash. | Sul checkpoint sintetico a quattro layer, lo scarto massimo sugli 8 × 320 logits di prefill è 1,04 × 10⁻⁷ rispetto al riferimento del fornitore. La stessa fixture gira anche come eseguibile nativo con pesi a bit misti. Restano da qualificare i pesi reali. |

La fixture conserva i pesi BF16 in due shard. PyTorch 2.15.0 e Transformers 5.26.0 eseguono il riferimento su CPU in FP32 partendo da quei valori. Il programma registra i logits di prefill, quelli del decode con cache e lo stato dopo ciascun layer. Il riferimento C di C2Si ricalcola ogni prefisso causale. Lo scarto massimo rispetto al decode con cache del fornitore è 1,79 × 10⁻⁷. [PyTorch](../../../tools/make_tiny_qwen4.py) · [C2Si](../../../tests/check_bound_text_reference.py)

Dopo il lowering e il link del core, degli esperti e della tabella PLE, l’eseguibile ha eseguito sia prefill sia decode incrementale. Sulla sequenza di otto token ha scelto lo stesso token del riferimento C con i pesi quantizzati in tutte e otto le posizioni. Con i pesi BF16 del fornitore l’accordo è stato di sei su otto. Sulle sette predizioni la NLL è aumentata di 0,00698 nat per token rispetto al fornitore. Ripetendo una richiesta con un suffisso diverso si ottengono gli stessi token greedy di un processo appena avviato. Velocità e RAM sul 35B restano da misurare. [Risultati del test nativo](../../measurements/qwen4-tiny-native.json)

Una fixture separata con limite di 512 posizioni ha completato la ricerca del normale comando di compilazione. Il nativo e il riferimento C con gli stessi pesi impacchettati hanno valutato 90 righe sintetiche su cinque domini. Il prefill DeltaNet a blocchi, usato di default, è uscito dalla tolleranza della fixture rispetto alla valutazione token per token. La scansione diretta, abilitata esplicitamente, ha prodotto gli stessi punteggi del percorso token per token. [Confronto di compilazione](../../measurements/qwen4-tiny-compile.json)

Sulla fixture tiny da 512 posizioni, il lowering per stadi ha riprodotto byte per byte il driver, lo schedule, il nucleo, gli esperti e la PLE del lowering ordinario. La valutazione C per stadi ha riprodotto il risultato C ordinario sugli stessi pesi impacchettati per 27.594 predizioni, su righe sintetiche di search indipendenti dalla calibrazione. Un insieme separato per il gate ha coperto codice, matematica e ragionamento. Dopo lo spostamento del pacchetto e la rimozione del checkpoint della fixture e dei file di build, il gate con il riferimento esportato ha dato lo stesso esito e le stesse metriche del gate ordinario. Il gate ha contato 122.640 target fra prefill e decode. Resta da qualificare il checkpoint completo da 35B. [Test del replay per stadi](../../../tests/check_layer_quant.py) · [Test di spostamento e gate](../../../tests/check_link_staged.py) · [Ricevuta della prova](../../measurements/qwen4-tiny-staged.json)

### Quale checkpoint usare

Per la prima qualifica sul 35B usa i safetensors BF16 ufficiali. Il percorso testuale attuale legge gli esperti impilati e le righe PLE in BF16. La calibrazione parte dai pesi pubblicati e il riferimento usa quegli stessi valori originali per misurare la qualità. Si evita così di applicare la quantizzazione C2Si a pesi già compressi. La versione ufficiale separata in FP8 occupa 60,17 GB di safetensors. Salva gli esperti instradati come matrici separate con scale FP32 per blocco e la PLE come righe FP8 con una scala BF16. [BF16 ufficiale](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/e45bb9529f2e6c3f4c2c91984926a3e1619f296d) · [Qwen FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/96ea0a8503cae69ab63ba4710bce595e50d2998e)

Il 9B sperimentale della community è un GGUF da 3,27 GB con 48 esperti per layer e una tabella n-gram ridotta. Il GGUF IQ2_XS di Bartowski conserva il modello grande, include MTP e occupa 23,59 GB. Entrambi usano un formato di ingresso diverso da quello del compilatore. I pesi previsti per il profilo testuale C2Si sommano circa 60,57 GB prima dell’allineamento finale del nucleo. Anche comprimendo tutti gli esperti resterebbero i 41,04 GB della tabella BF16. Per valutare una tabella più compatta occorre confrontare la distribuzione completa e la qualità su dati indipendenti. [9B preview](https://huggingface.co/AGofficial/Qwen4-9b-Preview) · [IQ2_XS](https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF)

Per scaricare il checkpoint pubblicato servono 113,68 GB. Per il decoder testuale con proiezioni ed esperti a quattro bit stimiamo 2,25 GB per il nucleo, 17,28 GB per gli esperti instradati e 41,04 GB per la tabella PLE in BF16 con il suo indice. Durante il lowering coesistono i pesi appena quantizzati e i file in uscita. Su un unico volume APFS la stima di spazio libero prima del download è di 208,65 GB, inclusi 15 GB di margine per il sistema. Il calcolo usa le intestazioni dei 33 file. [Calcolo dello spazio](../../measurements/qwen4-storage-plan.json)

Il compilatore può leggere una sola volta ciascuno dei 33 file dei pesi BF16. Per il primo modello testuale a quattro bit, dai tensori richiesti per ogni strato si stimano 102,78 GB liberi su disco all’avvio e 113,65 GB di trasferimenti. Con 98,29 GB liberi è possibile scaricare una seconda volta i file del decoder e portare il totale dei trasferimenti a 188,89 GB. Entrambe le stime includono 15 GB per il sistema e 2 GB per i file di lavoro. Il picco effettivo dipende dalle allocazioni del filesystem e da eventuali nuovi tentativi. [Stima della compilazione per strati](../../measurements/qwen4-storage-plan.json)

[Prove di funzionalità](../../../tests/features.sh) · [MoE tiny](../../../tests/test_moe_native.c) · [Inkling tiny](../../../tests/test_inkling_native.c) · [Test delle tecnologie](../../../tests/test_tech.c) · [Checkpoint misurati](../measurements/results.md) · [Roadmap Qwen4](../../roadmap/models.md#model-qwen4)

## Cosa può fare il binario

| Funzione | Condizioni |
| --- | --- |
| Generazione e analisi | `generate` supporta il decode greedy e con campionamento. `serve` resta caricato per richieste greedy o di benchmark. `score` e `logits` ricevono ID di token per la valutazione. |
| Contesto e riuso | `info` elenca i formati KV posizionali. Inkling con loop mantiene anche ring locali FP16 e stato convolutivo per applicazione. Il riuso del prompt dipende dallo stato conservato, dalla posizione di riavvio e dal backend. |
| Proposte di token | La ricerca nel prompt su CPU funziona senza un checkpoint per le proposte. DSpark richiede un binario Inkling compatibile, il readout BF16 originale, il file MTP e KV in FP16. Le prove tiny coprono verifica e fallback. Servono ancora misure di parità e velocità sui pesi reali. |
| Backend | CPU e NEON costituiscono il percorso comune. SME richiede hardware e forme compatibili. Il prefill Metal integrale o diviso è riservato ai piani densi compatibili. Il Metal ibrido è facoltativo e delega alcune operazioni lasciando lo stato alla CPU. Le prove ANE sono isolate. |
| Integrazione con agenti | Un chiamante locale può avviare la CLI o scambiare richieste e risposte con `serve` tramite i flussi standard. Il client Python gestisce tokenizer e template di chat. HTTP, MCP e l’esecuzione di tool esulano da questa interfaccia. |

[Protocollo del runtime](../interfaces/cli-and-chat.md) · [Contesto e cache](../runtime/context-and-cache.md) · [Unità di esecuzione](../hardware/execution-units.md) · [Prove DSpark](../../../tests/test_inkling_native.c)

## Che percorso deve superare una nuova composizione?

`model_open` apre i metadati e i tensori. In `compose`, `recipe_of` cerca la ricetta per il tipo dichiarato, `make_op` costruisce operazioni parametrizzate e i binding associano i nomi dei tensori ai rispettivi ruoli. `check_op` controlla forme e vincoli. Un tipo riconosciuto è solo il primo passaggio: una forma incompatibile impedisce di usare quella composizione. [Lettore del checkpoint](../../../src/frontend/model.c#L250) · [Composizione e controlli](../../../src/frontend/compose.c#L244)

Il riferimento deve saper eseguire le operazioni e il lowering deve poterle tradurre in un driver. `lower_general_kind` distingue le composizioni con loop o residui particolari dal percorso comune. `emit_gpu_rule` verifica separatamente se è disponibile un percorso Metal per il piano.

Quindi un checkpoint può arrivare a un eseguibile CPU e avere una copertura GPU diversa. Per aggiungere una riga alla matrice di supporto occorre indicare fino a quale di questi punti è arrivato il test e su quale checkpoint. [Scelta del lowering](../../../src/lower/lower.c#L589) · [Regola GPU](../../../src/lower/lower.c#L287) · [Caso Inkling](../thesis/inkling.md)

---

[Indice](../README.md) · [Prima · Domande di ricerca](../research/README.md) · [Dopo · CLI e chat](../interfaces/cli-and-chat.md)
