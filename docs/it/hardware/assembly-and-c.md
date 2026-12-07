# Assembly e C

[English](../../en/hardware/assembly-and-c.md) · **Italiano** · [Español VE](../../es-VE/hardware/assembly-and-c.md)

Il lowering genera tabelle e un driver di forward in C. Le tabelle descrivono offset, forme e formati dei pesi. Il linker incorpora i pesi come operandi in sola lettura. Le istruzioni macchina provengono dal driver e dai kernel condivisi. La larghezza in bit determina il layout dei dati e il kernel selezionato. [Driver generato](../../../src/lower/lower.c), [lowering generale](../../../src/lower/general.c), [linker](../../../src/emit/link.c)

## Dove contano le istruzioni

- **Intrinseche NEON per il ciclo interno.** `quant_tile` usa l’istruzione `USDOT` tramite `vusdotq_laneq_s32` con codici senza segno e byte di attivazione con segno. Il formato a tabella usa `TBL` per trovare i livelli con segno, poi `SDOT`. Il C gestisce scale, offset e accumulo del risultato. Le intrinseche esprimono le istruzioni e lasciano al compilatore registri e chiamate. [Prodotti in formato compatto](../../../runtime/native.c#L1084), [prodotti a tabella](../../../runtime/tech/table.c)
- **Intrinseche SME e annotazioni per la modalità streaming.** I kernel fusi eseguono `SMOPA` con operandi int8 o int16. Nel percorso a tabella a 4 bit compatibile, `LUTI4` espande i codici nel ciclo. La logica in C sceglie tra pannelli e kernel fusi in base a forma, impostazioni e memoria. [Kernel SME fusi](../../../runtime/tech/sme_fused.c), [dispatch del prefill](../../../runtime/native.c)
- **Assembly inline per operazioni mirate.** `prfm` anticipa il flusso di pesi della fase successiva e `yield` si usa nelle attese brevi. L’esperimento facoltativo `MODEL_POOL_WFET=1` usa un’attesa con durata limitata. Le atomiche C pubblicano il lavoro e il suo completamento. [Pool di worker](../../../runtime/native.c), [misure a basso livello](../../measurements/evidence.md)

Il caso BF16 mostra perché conta anche la precisione degli operandi. Con peso 1 e input FP32 `1 + 2^-8`, arrotondare l’attivazione a BF16 dà 1 perché è un caso a metà. Il prodotto FP32 con il peso esteso conserva l’input. Il kernel esatto tiene l’attivazione FP32 e usa FMA o prodotti esterni FP32. Il throughput di `bench/smebench.c` riguarda il solo kernel. Nel modello completo si aggiungono impacchettamento, sincronizzazione, attenzione e spostamento dei dati. [Kernel BF16](../../../runtime/tech/bf16.c), [benchmark SME](../../../bench/smebench.c)

## Cosa coordinano le funzioni C

- `quant_prepare` prepara un blocco di attivazioni prima delle proiezioni impacchettate. `quant_multiply_many` può riusare le attivazioni ruotate in int8 e le relative scale di gruppo fra proiezioni con lo stesso input. La preparazione comune mantiene coerenti l’arrotondamento e i dati per le correzioni. [Preparazione](../../../runtime/native.c#L1046), [gruppo di proiezioni](../../../runtime/native.c#L2150)
- `run_pool` avvia una fase di calcolo. Assegna intervalli al thread principale e ai worker, pubblica il lavoro con le atomiche C e attende il completamento. Nelle fasi di matrice adatte adegua le quote successive al lavoro svolto, così un solo pool può servire core con velocità diverse. [Avvio della fase](../../../runtime/native.c#L1611)
- Il driver MoE generato chiama `moe_block` per il routing, il raggruppamento dei token per esperto e l’avvio delle letture entro il limite degli slot. Il gruppo riusa i pesi dell’esperto fra i propri token. Il codice C aspetta anche le letture pendenti e conclude il lavoro del gruppo prima che un nuovo lotto possa riusare gli slot. [Chiamata generata](../../../src/lower/general.c#L547), [fase MoE](../../../runtime/tech/moe.c#L308)
