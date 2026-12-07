# Un compilatore per un modello e una macchina

[English](../../en/thesis/README.md) · **Italiano** · [Español VE](../../es-VE/thesis/README.md)

## Tesi

Nell’inferenza di un solo flusso su Apple Silicon, il compilatore può rendere competitiva la CPU nella generazione riducendo il traffico dei pesi entro un limite di qualità misurato. Prefill e decode fanno lavorare lo stesso modello su forme diverse. La scelta dell’unità dipende dal carico e dal checkpoint. La verifica della tesi deve coprire lo spazio occupato dai file, la latenza per fase, l’errore di previsione, l’energia e il costo per produrre il binario.

## Perché la specializzazione può servire

Un decoder denso legge gran parte dei pesi per produrre un token. I byte effettivamente trasferiti, divisi per la banda sostenuta, danno il tempo di trasferimento. La latenza del token comprende anche attenzione, sincronizzazione e operazioni brevi. Nel prefill, un blocco di token del prompt usa insieme la stessa matrice e si divide il costo di lettura. SME e Metal possono allora sfruttare la capacità di calcolo delle matrici, entro il costo di preparazione degli operandi e di sincronizzazione. In un MoE contano i token, gli esperti residenti e quante volte il piano li visita. Un loop addestrato mantiene una copia della matrice ed esegue un prodotto a ogni visita. [Fasi del runtime](../runtime/decode-and-prefill.md) · [Scelta dell’hardware](../hardware/execution-units.md) · [Contesto e residenza](../runtime/context-and-cache.md)

Il compilatore sfrutta queste differenze in due punti. La calibrazione riserva più bit dove l’errore sui pesi incide sulle previsioni. Il lowering fissa ordine delle operazioni, layout e dimensioni, così i kernel condivisi consumano i formati scelti. I coefficienti impacchettati e le istruzioni generate hanno ruoli distinti. La compressione può cambiare le previsioni, perciò la qualità va confrontata con il checkpoint su token riservati. Il confronto tra nativo e candidato C verifica separatamente che il binario esegua lo stesso calcolo. [Pipeline del compilatore](../compiler/pipeline.md) · [Trasformazioni dei pesi](../compiler/weights/mixed-precision.md) · [Protocollo di qualità](../measurements/protocol.md)

## Cosa sostiene l’evidenza

Nel confronto su M4 con Qwen2.5-0.5B, il decode CPU senza proposte ha superato la configurazione Ollama su GPU provata. Ollama è stato più veloce in prefill a 512 token. Nel confronto energetico tra i nostri backend, a quella lunghezza SME ha consumato meno per token di prompt di Metal. Anche la build densa 1.5B ha superato le verifiche di qualità native in inglese e in italiano. Le prove stabiliscono un punto di funzionamento sulla macchina usata. Resta aperto il confronto con Ollama a parità di qualità su entrambe le taglie. [Risultati misurati](../measurements/results.md) · [Contabilità dell’energia](../hardware/memory-and-energy.md)

I risultati sui MoE reali circoscrivono la tesi. Nella build misurata, Qwen3-30B-A3B ha passato tutti e cinque i pannelli di decode e ha mancato il limite sul codice in prefill. Inkling mostra che la dimensione totale dei file e l’insieme di lavoro possono divergere, e che le visite ripetute del loop possono rendere costoso un token anche con pesi compatti. Il campione nativo e la valutazione del candidato C coprono controlli diversi. Un modello può rientrare nel budget dei pesi e comunque mancare la soglia su un pannello o richiedere più tempo per leggere gli esperti. [Prove sui modelli](../measurements/results.md) · [Allocazione degli esperti](../compiler/weights/experts.md) · [Limiti di supporto](../support/matrix.md)

## Capitoli

1. [Compilatore e formati](../compiler/pipeline.md) segue il checkpoint dalla misura di riferimento al link. [Precisione mista](../compiler/weights/mixed-precision.md) ed [esperti](../compiler/weights/experts.md) spiegano come cambiano gli operandi.
2. [Fasi del runtime](../runtime/decode-and-prefill.md), [cache](../runtime/context-and-cache.md), [unità di esecuzione](../hardware/execution-units.md) e [assembly e C](../hardware/assembly-and-c.md) collegano il piano generato alle operazioni eseguite.
3. [Memoria ed energia](../hardware/memory-and-energy.md), [protocollo](../measurements/protocol.md) e [risultati](../measurements/results.md) definiscono e riportano le misure. La [ricerca](../research/README.md) espone i limiti riscontrati nei metodi provati.
