# Domande e risultati della ricerca

[English](../../en/research/README.md) · **Italiano** · [Español VE](../../es-VE/research/README.md)

Per misurare i compromessi del compilatore occorre fissare la sequenza di input e il criterio di qualità, poi indicare lo stadio e l’hardware usati. Il capitolo delle misure riporta i numeri e il loro ambito. Gli articoli pubblicati spiegano le scelte di metodo e le prove del progetto mostrano come si comporta questa implementazione. [Protocollo di misura](../measurements/protocol.md) · [Risultati misurati](../measurements/results.md) · [Dettagli delle prove](../../measurements/evidence.md)

## Quanto errore sui pesi può assorbire la calibrazione?

GPTQ usa statistiche di calibrazione per propagare l’effetto dell’arrotondamento sui coefficienti ancora da adattare. C2Si combina GPTQ con un’allocazione fra più larghezze e confronta prefill e decode nativi con il checkpoint originale. Le due build Qwen dense misurate sono passate in inglese e in italiano. Le opzioni più aggressive per gli esperti richiedono prove mirate. Su un layer di Inkling, il ternario era competitivo con i 2 bit per gli esperti meno usati. La potatura alzava l’errore locale. Sul modello intero, la build Qwen3 MoE misurata ha mancato il limite sul codice in prefill. Anche la condivisione spinta fra layer e i fattori FP16 hanno risparmiato byte sul modello denso provato, con un forte aumento della perplessità. [Articolo GPTQ](https://arxiv.org/abs/2210.17323) · [Opzioni per gli esperti](../compiler/weights/experts.md) · [Risultati misurati](../measurements/results.md) · [Dettagli delle prove](../../measurements/evidence.md)

## Quale hardware conviene per ogni fase?

Nella prova su Qwen denso, il decode CPU e il prefill GPU hanno prevalso in parti diverse del carico. Su tiny Inkling, le operazioni Metal selezionate hanno dato gli stessi punteggi del percorso CPU equivalente sulle righe provate, ma l’invio del lavoro e la sincronizzazione hanno rallentato l’ibrido. La prova separata con Core ML ha eseguito int8 per canale su ANE. I formati a gruppi di 64 esaminati sono ricaduti su CPU. Queste prove stabiliscono quali operazioni siano state eseguite. Nel confronto sul modello intero entrano anche il costo dello spostamento dei dati e l’energia di entrambi i canali rilevati. [Unità di esecuzione](../hardware/execution-units.md) · [Energia](../hardware/memory-and-energy.md) · [Prova di integrazione ibrida](../../../tests/check_hybrid.py) · [Prova ANE](../../../bench/ane/ane_formats.py)

## Come cambia la memoria al crescere del contesto?

Lo studio KIVI motiva layout diversi per chiavi e valori quantizzati. C2Si usa chiavi int8 a gruppi nei formati della cache posizionale e finestre FP16 separate per l’attenzione locale. Le prove di riavvio mostrano un altro costo della compressione. I confini dei gruppi compatti e le finestre sovrascritte limitano i punti da cui ripartire. Una richiesta ripetuta può riusare il lavoro finché resta valido lo stato corrispondente. Sul MoE il contesto concorre con gli esperti per la RAM, perciò i byte letti dal file e i contatori di memoria virtuale indicano costi di latenza diversi. [Articolo KIVI](https://arxiv.org/abs/2402.02750) · [Contesto e riuso](../runtime/context-and-cache.md) · [Verifiche native](../../../tests/features.sh)

## Quando le proposte riducono il lavoro?

Il decode speculativo fa verificare più token proposti al modello principale. Il prompt lookup ricava proposte dal testo ripetuto e funziona senza un checkpoint aggiuntivo. Su un carico MoE reale, una verifica più lunga può attivare più esperti e cambiare il rapporto fra calcolo e letture. I test tiny di DSpark coprono accettazione, rigetto e fallback con pesi sintetici. Restano da misurare l’accettazione e la velocità end-to-end con i pesi reali del drafter e input non ripetitivi. [Articolo sul decode speculativo](https://arxiv.org/abs/2211.17192) · [Verifica nel runtime](../runtime/decode-and-prefill.md) · [Test nativo di Inkling](../../../tests/test_inkling_native.c)

## Quanto lavoro si può riusare fra compilazioni?

La calibrazione dipende dalle uscite delle operazioni già adattate. I segmenti compatibili in cache ripristinano insieme i codici impacchettati e lo stato delle attivazioni al termine del segmento. Le prove tiny hanno verificato che il candidato si conserva al ripristino. Nella build reale di Inkling con memoria limitata sono stati recuperati tutti i 24 layer calibrati. A cache fredda resta da sostenere il costo del riferimento, della sensibilità, della calibrazione e della verifica nativa richiesti. Ogni misura ha bisogno dello stato e dell’esito di qualità dello stadio osservato. [Pipeline del compilatore](../compiler/pipeline.md) · [Cache di calibrazione](../../../src/quant/calibrate.c) · [Dettagli delle prove](../../measurements/evidence.md)

## Qual è il rapporto con gli altri compilatori?

MLC LLM compila una libreria per il modello e per un target come Metal. Llamafile distribuisce l’inferenza in un unico file. Su Apple Silicon C2Si pone una domanda sperimentale più circoscritta: come cambiano latenza, energia ed errore di previsione quando si combinano precisione calibrata dei pesi, piano di esecuzione specifico del modello e scelta dell’unità di calcolo? Il confronto numerico disponibile qui usa Ollama con i carichi di lavoro indicati su M4. [MLC LLM](https://github.com/mlc-ai/mlc-llm/blob/main/docs/compilation/compile_models.rst) · [llamafile](https://github.com/mozilla-ai/llamafile)
