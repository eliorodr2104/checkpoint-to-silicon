# Assembly e C

[English](../../en/hardware/assembly-and-c.md) · **Italiano** · [Español VE](../../es-VE/hardware/assembly-and-c.md)

Nel [capitolo sul compilatore](../compiler/pipeline.md), la prima matrice query di Qwen2.5-0.5B finisce in `weights.bin` e il suo offset in `schedule.h`. Il C generato dice quando serve quella matrice e quali altre proiezioni condividono l’ingresso. Il **kernel condiviso** decide come leggere il formato e quale istruzione Arm consuma ciascun vettore. Clang compila driver e kernel insieme avendo a disposizione forme e layout.

## Dai codici a quattro risultati su NEON

Prendi quattro righe della matrice query e 64 colonne di ingresso. Nel formato compatto, le quattro righe condividono un tile che inizia con quattro unità di riga FP16. Ogni gruppo di 64 colonne contiene quattro byte di scala, quattro di offset e i codici dei pesi interlacciati.

Dopo l’estrazione, un vettore da 16 byte copre quattro colonne adiacenti di tutte e quattro le righe. Nel caso a 4 bit i codici a disco sono semibyte senza segno. Scala e offset legano il codice al valore del peso. [Layout del tile](../../../src/quant/quant.h) · [Estrazione e prodotto scalare](../../../runtime/native.c#L1084)

`attention_layer` passa Q, K e V a `quant_multiply_many` con lo stesso input normalizzato. Su NEON, `quant_prepare` applica la rotazione Hadamard corrispondente e prepara le attivazioni int8 con segno e le scale di gruppo una volta per tutte e tre le proiezioni. `quant_tile` usa `vusdotq_laneq_s32`, l’intrinseca Arm I8MM per `USDOT`. Ogni lane accumula quattro prodotti fra codici senza segno e attivazioni con segno in una somma int32 per riga. L’epilogo C applica scale, offset e correzioni e accumula la proiezione in FP32. Interlacciare le righe permette a un caricamento vettoriale di alimentare quattro uscite senza una riduzione orizzontale fra loro. [Chiamata Q/K/V](../../../runtime/tech/attention.c#L681) · [Preparazione delle attivazioni](../../../runtime/native.c#L1046) · [Proiezione condivisa](../../../runtime/native.c#L2150)

Il formato a tabella usa una griglia di valori con segno condivisa da tutta la matrice e una scala per riga. Il kernel NEON espande i codici con `TBL`, poi usa `SDOT` con segno. `MODELC_TABLE=1` offre questo formato alle matrici dense idonee durante l’allocazione. Il piano finale stabilisce quali matrici lo usano. [Formato a tabella](../../../src/quant/quant.h) · [Kernel a tabella](../../../runtime/tech/table.c)

## Cosa cambia con SME su Apple M4

Con forme compatibili e abbastanza token, `quant_multiply_many` può scegliere il prefill SME. Gli operandi dei pannelli sono int8 o int16 con segno. `SMOPA` somma in int32 nell’accumulatore matriciale ZA mentre un pannello di 32 righe lavora su più posizioni del prompt. Restano conversione e scale.

Il percorso fuso prepara una porzione del pannello, la moltiplica e accumula le somme riscalate in memoria temporanea per worker. `MODEL_SME_FUSED=0` seleziona il percorso a pannelli separati su una build compatibile. [Dispatch SME](../../../runtime/native.c#L2062) · [Kernel SME fusi](../../../runtime/tech/sme_fused.c)

Nel percorso fuso a tabella a 4 bit con operandi int8, `LUTI4` può espandere i codici usando i livelli della matrice in ZT0. Un tile compatto ha header per riga e gruppo. Una tabella unica non basta per convertirne direttamente gli operandi. Con `MODEL_SME_LUTI=0` il percorso a tabella usa l’espansione ordinaria.

Per input brevi o forme non compatibili, la proiezione comune può usare NEON. I coefficienti su disco restano quelli del piano compilato quando un flag del runtime cambia il percorso. [Implementazione LUTI4](../../../runtime/tech/sme_fused.c) · [Controlli di forma](../../../runtime/native.c#L2150)

Le proiezioni BF16 di Inkling mostrano un altro vincolo. Il percorso esatto estende i pesi BF16, conserva le attivazioni FP32 e usa FMA FP32 su NEON o prodotti esterni FP32 su SME. Con peso 1 e attivazione `1 + 2^-8`, l’arrotondamento a BF16 darebbe 1. Il prodotto FP32 conserva l’ingresso.

È un caso in cui la semantica aritmetica determina l’istruzione utile. Anche il readout ha un dispatch dedicato. L’ingresso SME per prodotti impacchettati esclude `INPUT_READOUT`. [Kernel BF16](../../../runtime/tech/bf16.c) · [Vincolo sul readout](../../../runtime/native.c#L2150)

## Dove servono C e assembly inline

- `quant_multiply_many` sceglie il percorso e forma unità di lavoro sulle righe di uscita. Le fasi brevi a un token possono restare sul thread principale. Il pool ammortizza l’invio del lavoro per fasi più grandi. [Dispatch delle proiezioni](../../../runtime/native.c#L2150)
- `run_pool` assegna intervalli e usa le atomiche C per pubblicare il lavoro e osservarne il completamento. I worker inattivi consultano il `model_plan` generato per anticipare le matrici già note. L’assembly inline `prfm` chiede il prefetch e `yield` si usa nelle attese brevi. `MODEL_POOL_WFET=1` abilita la prova di attesa limitata su hardware con WFxT. [Pool e prefetch](../../../runtime/native.c#L1611) · [Configurazione dell’attesa](../../../runtime/native.c)
- `moe_block` ha bisogno del routing per conoscere gli operandi. Raggruppa i token per esperto scelto, avvia le letture e attende gli slot ancora in caricamento. Conclude il lavoro del gruppo prima che il lotto successivo possa riusare quegli slot. [Pianificazione degli esperti](../../../runtime/tech/moe.c#L308) · [Letture](../../../runtime/native.c#L2676)

Il runtime controlla Arm I8MM all’avvio. I target M2 e M3 compatibili possono usare NEON. Il percorso SME2 richiede hardware come M4. Un piano denso idoneo può usare Metal per il prefill completo o diviso. Una matrice di layer in formato a tabella o la normalizzazione di Q e K possono escludere quel driver.

Su Inkling idoneo, `MODELC_METAL_HYBRID=1` al link e `MODEL_PREFILL=hybrid` con `MODEL_HYBRID_OPS` diverso da zero attivano alcune operazioni. La CPU mantiene lo stato. `info` espone le capacità compilate. Il benchmark isolato misura istruzione e layout. Il modello intero paga anche attenzione, trasferimenti e sincronizzazione. [Regole CPU e Metal](../../../src/lower/lower.c#L248) · [Unità di esecuzione](execution-units.md) · [Benchmark del kernel](../../../bench/smebench.c)

---

[Indice](../README.md) · [Prima · Unità di esecuzione](execution-units.md) · [Dopo · Memoria ed energia](memory-and-energy.md)
