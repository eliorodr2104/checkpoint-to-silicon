# Prefill e decode

[English](../../en/runtime/decode-and-prefill.md) · **Italiano** · [Español VE](../../es-VE/runtime/decode-and-prefill.md)

Il binario generato riceve ID di token. Per una richiesta di generazione, `run_tokens` elabora il prompt e ottiene i logit con cui scegliere il **primo** token nuovo. Il decode passa quel token al modello per ottenere i logit del successivo. Il driver CPU generato, `block_step`, serve entrambe le fasi. Riceve il numero di token `T`, la posizione iniziale e l’indicazione di produrre i logit per tutti gli ingressi o solo per l’ultimo. [Ciclo della richiesta](../../../runtime/native.c#L4003) · [Generazione del driver](../compiler/pipeline.md)

## Il prefill costruisce lo stato

`prefill` può usare il driver Metal denso per una richiesta compatibile o dividerla tra CPU e GPU. Su CPU, suddivide l’ingresso in blocchi da al massimo `BLOCK` token. Il driver di Qwen trasforma gli ID in embedding e visita i layer in ordine per ciascun blocco. In `attention_layer`, la proiezione condivisa calcola Q/K/V dallo stesso input e `kv_store` conserva chiavi e valori. La causalità limita le posizioni visibili a ciascuna query. La generazione chiede i logit dopo l’ultimo token del prompt. In Inkling la lista delle applicazioni aggiorna anche i ring locali e lo storico delle convoluzioni. [Prefill](../../../runtime/native.c#L3450) · [Attenzione Qwen](../../../runtime/tech/attention.c#L681) · [Stato e formati](context-and-cache.md)

Con più token, ogni passaggio può usare un pannello di pesi per diverse posizioni. Le proiezioni compatibili possono sfruttare SME, secondo forma, allineamento e precisione. L’attenzione continua a leggere il contesto precedente. Il routing decide quanti token arrivano al singolo esperto. Anche con un prompt lungo, un esperto può riceverne pochi. [Percorsi dei kernel](../hardware/assembly-and-c.md) · [Blocco degli esperti](../../../runtime/tech/moe.c#L308)

Un layer DeltaNet con gate conserva una matrice di stato da un token al successivo. Con `MODEL_DELTANET_DIRECT_TOKENS=N`, nei blocchi di prefill fino a N token il runtime aggiorna la matrice un token alla volta, nello stesso ordine del decode. Per i blocchi più lunghi usa la scansione a blocchi. Le due forme calcolano la stessa ricorrenza, ma raggruppano diversamente le operazioni in virgola mobile. La soglia predefinita è 1. Per sceglierla conviene misurare la larghezza delle teste e le lunghezze dei blocchi effettivamente usate. [Confronto fra le scansioni](../../measurements/qwen4-tiny-compile.json)

## Interruttori del prefill, spenti di default

Ognuno si misura contro il default con `tools/final_test.sh`; quelli che sommano in un ordine diverso possono cambiare gli ultimi bit delle attivazioni, e raramente un token vicino a un pareggio, gli altri cambiano solo i tempi: `--steps link,check` confronta i primi token dopo un prompt di 512 token, `--steps link,kernels` esegue il profilo e il braccio di prefill in ordine ABBA, e `--steps link,numerics` confronta i logit dell’ultima posizione del prompt (`MODEL_DUMP_LOGITS=FILE` li accoda dopo ogni prefill: interruttore di debug, spento di default) di dieci prompt da 512 e 2.000 token dai cinque corpora di test del gate di qualità tra il default, il prefill NEON e ogni interruttore: differenza assoluta massima, divergenza KL, accordo sul top-1 e rango. Il NEON è la scala di quanto distano due percorsi numericamente equivalenti, e il report dice se un interruttore è più vicino al default del NEON, vicino quanto lui o più lontano.

- `MODEL_SME_HYPER=1`: i tre prodotti BF16 di ogni lettura hyper-connection (down e inject sullo stesso ingresso, poi up) usano prodotti esterni FP32 su SME nei passaggi da `SME_TOKENS` token in su, con i pesi allargati esattamente, al posto dei prodotti scalari NEON. Le matrici si dividono bene in tile: down è 256 righe per 8.192 colonne (otto pannelli da 32 righe), up è 8.192 righe per 256 colonne. Il decode non cambia. [Driver](../../../runtime/tech/hyper_driver.c) · [Prodotto BF16 su SME](../../../runtime/tech/bf16.c)
- `MODEL_SME_SHARED=1`: i quattro prodotti BF16 dell’esperto condiviso (gate, up, il gate di miscelazione e down; 1,0 s di un prefill da 2.000 token su NEON) girano come prodotti esterni FP32 su SME nei passaggi da `SME_TOKENS` token in su, con i pesi allargati esattamente, invece dei prodotti scalari NEON. I prodotti key e value del PLE non sono inclusi: `ple_inject` li emette a blocchi da 16 token, sotto `SME_TOKENS` (32) e sotto i 32 token di un tile SME. Il decode non cambia. [MoE](../../../runtime/tech/moe.c) · [Prodotto BF16 SME](../../../runtime/tech/bf16.c)
- `MODEL_ELEMENTWISE=0` (l’unico interruttore qui acceso di default): spegne il pool per i passi elementwise del prefill, quindi il riporto delle hyper-connection (expand, norm, mid, read, write), la convoluzione, i gate e la norma con gate di DeltaNet, e il raccogliere e sommare le righe di token di ogni esperto SME, girano solo sul thread principale, e lo scan DeltaNet ha un’unità per thread invece di una per testa di valore. Ognuno di questi passi lavora su token indipendenti (la convoluzione su canali indipendenti), quindi il default dà gli stessi bit di questo interruttore; serve a misurare `linear_prep`, `hyper_mix` e `linear_core` prima e dopo (`--steps link,kernels`, braccio `e`) e a escludere il pool se un risultato sembra sbagliato. I passi sotto i 16 token, e il decode, girano sempre sul principale. [Pool](../../../runtime/native.c) · [Hyper](../../../runtime/tech/hyper_driver.c) · [DeltaNet](../../../runtime/tech/deltanet_driver.c) · [Test](../../../tests/test_hyper_native.c)
- `MODEL_DELTANET_HEAD_UNITS=0` (acceso di default): lo scan DeltaNet diretto (`MODEL_DELTANET_DIRECT_TOKENS`, che sulle build QSA vale per default la dimensione del blocco, quindi è lo scan del prefill misurato) torna a un’unità per thread, con una testa in meno per 32 teste di valore su 10 thread. Di default ha un’unità per testa di valore, come lo scan a chunk, così i thread che finiscono prima prendono più teste. I token di ogni testa girano comunque in ordine dentro la sua unità e le teste non condividono nulla, quindi i byte sono gli stessi; l’interruttore serve a misurare `linear_core` (braccio `d`) e a escludere la modifica. Solo blocchi di prefill da 16 token in su, con `MODEL_ELEMENTWISE` acceso. [DeltaNet](../../../runtime/tech/deltanet_driver.c) · [Test](../../../tests/test_deltanet_native.c)

## Il decode esegue lo stesso programma un token alla volta

Con le proposte disattivate, il ciclo CPU chiama di norma lo stesso forward con `T=1`. Le posizioni avanzano. KV e convoluzione recuperano lo stato prodotto dai token precedenti. Le proiezioni dense leggono di nuovo i pesi impacchettati. Alcune proiezioni brevi e parte dell’attenzione rimangono sul thread principale per evitare un giro di sincronizzazione. Le fasi maggiori usano il pool.

In decode la CPU usa soprattutto prodotti NEON. L’attenzione con chiavi int8 compatibili può usare SME per i punteggi. Le build dense idonee possono selezionare esplicitamente il decode Metal. La scelta del prefill a più token è indipendente. [Dispatch delle proiezioni](../../../runtime/native.c#L2150) · [Punteggi int8 su SME](../../../runtime/tech/sme_attention.c) · [Unità di esecuzione](../hardware/execution-units.md)

## Inkling dal router all’uscita degli esperti

1. Il driver generale chiama `moe_block` a ogni applicazione MoE. Per un token, `route_token` ottiene i logit del router e `moe_select` sceglie gli esperti. Inkling ordina 128 punteggi sigmoidali con un bias di selezione. Normalizza e riscala **i punteggi senza bias** dei suoi otto esperti selezionati. Un Qwen MoE ordinario usa il softmax previsto dalla ricetta. [Chiamata generata](../../../src/lower/general.c#L547) · [Selezione](../../../runtime/tech/moe.c#L21)
2. Il runtime conta e raggruppa i token per esperto. Gli esperti più usati possono già trovarsi nel prefisso mappato del sidecar. Fuori dal prefisso, `issue_experts` controlla gli slot riutilizzabili e avvia le letture dei miss. I kernel attendono gli slot che usano. In decode a un token, il router dell’applicazione successiva può stimare cosa leggere in anticipo. La stima riguarda la residenza. La scelta effettiva usa le attivazioni dell’applicazione successiva. [Letture degli esperti](../../../runtime/native.c#L2676) · [Prefetch](../../../runtime/tech/moe.c)
3. Ogni esperto calcola gate e up, li combina e applica la proiezione down. L’attivazione ordinaria è `SiLU(gate) × up`. Inkling applica anche i softcap configurati a gate e up. Il runtime aggiunge ogni uscita di down moltiplicata per il peso di routing, in ordine di ID dell’esperto. In prefill, molti token nello stesso gruppo possono raggiungere la soglia SME di quell’esperto. In decode, selezione, attesa e calcolo si ripetono per ogni applicazione. Inkling 2 Mini ha 24 layer salvati e 48 applicazioni per token. Una sola copia dell’esperto riduce i byte del file. Una nuova visita richiede ancora calcolo e, in caso di miss, una lettura. [Calcolo e pianificazione MoE](../../../runtime/tech/moe.c#L308) · [Misure su Inkling](../../measurements/evidence.md)

Con tutti gli esperti selezionati attivi, lo streaming cambia la provenienza degli operandi. `MODEL_SKIP` abilita una modalità approssimata in decode. Può saltare un esperto non residente con peso basso e rinormalizzare gli altri. Potatura e ternario sono scelte di compilazione distinte. [Allocazione degli esperti](../compiler/weights/experts.md) · [Budget del runtime](context-and-cache.md)

## Quale esperto conviene leggere adesso?

Il compilatore sa quando il programma tornerà su un layer memorizzato. In Inkling i dodici layer centrali vengono visitati tre volte per token. Alla visita successiva un esperto ancora in RAM può servire di nuovo. La scelta precisa dipende però dalle attivazioni che il router riceverà in quel momento.

Con `MODEL_EXPERT_SCHEDULER=1` il runtime stima la durata della lettura e quanto lavoro potrà eseguire prima che servano i pesi. Se leggere un esperto richiede 3 ms e il calcolo offre 1 ms di anticipo, anche una previsione perfetta può nascondere al massimo 1 ms di attesa. Nella decisione pesa anche il costo di espellere un esperto che potrebbe servire a breve. Le letture richieste dal calcolo hanno priorità. Una lettura già avviata sul dispositivo può ancora contendere la banda.

La tabella emessa dal lowering collega ciascuna operazione di routing al gruppo di pesi e alla sua visita successiva, anche nel token seguente. `"$BIN" info` espone `expert_schedule_available`. Durante il decode il runtime misura l’intervallo tra le visite e registra quanto spesso il primo, il secondo o un altro candidato del previsore entra davvero nel top-k successivo. Lo fa separatamente per il router e per la previsione basata sulla storia. Due esperti della stessa dimensione possono quindi ricevere stime di affidabilità diverse. [Generazione della tabella](../../../src/lower/expert_schedule.c) · [Decisione e riscontro](../../../runtime/tech/moe.c)

Ogni lettura candidata compete con l’esperto che occupa lo slot. Il runtime pesa il tempo che può sovrapporre al calcolo con la probabilità di usare l’esperto. Sottrae il costo di un trasferimento inutile, la parte che rischia di finire dopo il consumo previsto e il costo stimato di ricaricare la vittima. Un saldo positivo rende la lettura ammissibile. Una richiesta urgente può comunque impedirla. La posizione della prossima visita a un layer condiviso è nota alla compilazione. Il suo istante e gli esperti selezionati restano stime.

Per confrontare le politiche si usa un unico eseguibile prodotto con il nuovo lowering. `IDS` contiene una riga di token nel formato nativo con prompt e continuazione fissa. `PROMPT` è il numero di token del prompt. Per ogni blocco ABBA il rapporto mostra la differenza di attesa degli esperti in millisecondi per passo di decode. Va letta insieme al tempo totale di decode, ai byte letti e al checksum dei logit. [ABBA](../../../tools/bench_ablation.py) · [RUN-EXPERT-SCHEDULER](../../roadmap/runtime.md#run-expert-scheduler)

```sh
python3 tools/bench_compare.py ablate --baseline "$BIN" --experts "$BIN.experts" \
  --mode teacher-forced --input "$IDS" --prompt "$PROMPT" --threads 2 --memory 4G \
  --control MODEL_EXPERT_SCHEDULER=0 --change MODEL_EXPERT_SCHEDULER=1
```

Il percorso sperimentale si applica al decode esatto di un token alla volta, con una tabella di visite compatibile e slot di streaming disponibili. Può avviare una lettura speculativa alla volta. `expert_scheduler.considered` conta i candidati valutati che richiedono I/O, `read_bytes` i byte delle letture speculative avviate e `cancelled_for_demand` le letture ancora in coda annullate all’arrivo della domanda. `decode_experts.wait_ms` misura l’attesa del thread principale per **tutte** le letture degli esperti. Serve una continuazione abbastanza lunga da incontrare ripetutamente esperti assenti dalla cache. Se lo scheduler attivo non prende decisioni, il confronto segnala che manca evidenza.

## Richieste, proposte e misure

`serve` tiene aperto il processo e può riusare il prefisso conservato per richieste compatibili. Il nuovo ID si sceglie in modo greedy o con campionamento. Il decode speculativo può proporre token dal prompt, oppure usare DSpark su Inkling idoneo con `MODEL_MTP_DIR=DIR` e KV FP16 (`MODEL_KV=0`). Il modello principale verifica le proposte in un passaggio. Per la velocità contano costo delle proposte, letture degli esperti e numero di token accettati. `MODEL_DRAFT=0` dà una base di generazione a un token per passo. [Ciclo di verifica](../../../runtime/native.c#L4003) · [Stato DSpark](../../../runtime/tech/mtp.c)

Imposta `BIN` su un eseguibile compilato. Questa prova breve elabora quattro token di prompt e passa due token forniti in ingresso attraverso il decode. Input e backend restano fissi per confrontare i cambiamenti numerici o di prestazioni.

**Come leggere l’input.** Il primo numero, `6`, conta i sei ID che lo seguono.

```sh
"$BIN" info
printf '6 11 12 13 14 15 16\n' |
  MODEL_KV=0 MODEL_PREFILL=neon MODEL_DECODE=cpu "$BIN" bench 4
```

Leggi `prefill_ms`, `decode_ms`, `decode_steps` e `reused_tokens` in `METRICS`. Il `bench` ordinario usa una continuazione imposta e un prompt nuovo. Usa la generazione con `serve` per provare riuso e accettazione delle proposte, separandola dallo scoring a token imposti. `MODEL_PROFILE=detail` aggiunge i tempi delle fasi CPU su stderr. Nel profilo registrato su Inkling reale, dei 68,7 ms per token, 49,3 ms erano nel pool e 19,4 ms tra le fasi.

Il profiler attribuiva alle operazioni circa 2,56 GB di traffico dei pesi per token. La prova usava decode greedy, proposte disattivate e `MODEL_MEMORY=8` dopo un prompt di 26 token. Contano sia i byte letti sia il tempo seriale, anche con una buona unità matriciale. [Protocollo di misura](../measurements/protocol.md) · [Misure su Inkling](../../measurements/evidence.md)

---

[Indice](../README.md) · [Prima · Riuso delle matrici](../compiler/weights/matrix-reuse.md) · [Dopo · Contesto e cache](context-and-cache.md)
