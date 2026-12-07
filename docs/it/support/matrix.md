# Matrice di supporto

[English](../../en/support/matrix.md) · **Italiano** · [Español VE](../../es-VE/support/matrix.md)

La ricetta riconosce i tensori del checkpoint e costruisce le operazioni. Il riferimento C le esegue per la calibrazione e la valutazione. Il lowering genera il piano nativo, il driver di forward e gli operandi impacchettati. La presenza di una ricetta, la prova di un singolo kernel e la qualifica di un modello intero attestano cose diverse. Parti da `build/c2si inspect MODEL_DIR`. Per un eseguibile già compilato, `"$BIN" info` mostra le sue capacità. [Ricette](../../../src/frontend/recipes.c) · [Lowering](../../../src/lower/lower.c) · [Capacità native](../../../runtime/native.c)

| Modello o tecnologia | Ricetta e riferimento C | Lowering e prove sul nativo |
| --- | --- | --- |
| Qwen2 / Qwen2.5 denso | Ricetta Qwen2 e riferimento per modelli densi. | Prove di link e Metal su tiny Qwen2. Compilazioni e gate nativi storici su Qwen2.5-0.5B-Instruct e 1.5B-Instruct. |
| Qwen3 denso | Ricetta Qwen3 con normalizzazione di Q e K quando presente. | Prove di funzionalità su tiny Qwen3. Il driver Metal per i modelli densi rifiuta le normalizzazioni di Q e K. |
| Qwen3 MoE | Ricetta Qwen3 MoE e riferimento con routing degli esperti. | Prove di qualità e runtime su tiny. Qwen3-30B-A3B completo ha eseguito lo streaming degli esperti. Sulla build misurata sono passati tutti i cinque pannelli di decode. Il pannello di prefill sul codice ha superato la soglia. |
| Inkling 2 Mini | Ricetta con loop, residui per blocco, attenzione globale e locale, convoluzioni e routing sigmoidale. Il riferimento legge gli operandi NVFP4 e MXFP8 degli esperti nel checkpoint. | Driver CPU generale con file degli esperti impacchettati. Prove tiny di fedeltà nativa, contesto e offload Metal selettivo. Sulla build reale uniforme c’è un confronto breve fra nativo e C. Sulla build mista storica ci sono i risultati della ricerca C e il gate nativo è stato rimandato. |
| Llama, Mistral, Qwen2 MoE, Mixtral | Ricette per configurazione e tensori e operazioni di riferimento condivise per le forme supportate. | Il lowering comune copre le composizioni compatibili. La pagina delle misure identifica le prove effettive sui checkpoint completi. |
| Gated DeltaNet, hyper-connections, embedding n-gram con hash | Primitive di riferimento provate con input sintetici. | Test isolati coprono parti di queste tecnologie. La composizione di un checkpoint Qwen4 e il relativo gate nativo sono in programma. |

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
