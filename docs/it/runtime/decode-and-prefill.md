# Prefill e decode

[English](../../en/runtime/decode-and-prefill.md) · **Italiano** · [Español VE](../../es-VE/runtime/decode-and-prefill.md)

Il binario generato riceve ID di token. Per una richiesta di generazione, `run_tokens` elabora il prompt e ottiene i logit con cui scegliere il **primo** token nuovo. Il decode passa quel token al modello per ottenere i logit del successivo. Il driver CPU generato, `block_step`, serve entrambe le fasi. Riceve il numero di token `T`, la posizione iniziale e l’indicazione di produrre i logit per tutti gli ingressi o solo per l’ultimo. [Ciclo della richiesta](../../../runtime/native.c#L4003) · [Generazione del driver](../compiler/pipeline.md)

## Il prefill costruisce lo stato

`prefill` può usare il driver Metal denso per una richiesta compatibile o dividerla tra CPU e GPU. Su CPU, suddivide l’ingresso in blocchi da al massimo `BLOCK` token. Il driver di Qwen trasforma gli ID in embedding e visita i layer in ordine per ciascun blocco. In `attention_layer`, la proiezione condivisa calcola Q/K/V dallo stesso input e `kv_store` conserva chiavi e valori. La causalità limita le posizioni visibili a ciascuna query. La generazione chiede i logit dopo l’ultimo token del prompt. In Inkling la lista delle applicazioni aggiorna anche i ring locali e lo storico delle convoluzioni. [Prefill](../../../runtime/native.c#L3450) · [Attenzione Qwen](../../../runtime/tech/attention.c#L681) · [Stato e formati](context-and-cache.md)

Con più token, ogni passaggio può usare un pannello di pesi per diverse posizioni. Le proiezioni compatibili possono sfruttare SME, secondo forma, allineamento e precisione. L’attenzione continua a leggere il contesto precedente. Il routing decide quanti token arrivano al singolo esperto. Anche con un prompt lungo, un esperto può riceverne pochi. [Percorsi dei kernel](../hardware/assembly-and-c.md) · [Blocco degli esperti](../../../runtime/tech/moe.c#L308)

Un layer DeltaNet con gate conserva una matrice di stato da un token al successivo. Con `MODEL_DELTANET_DIRECT_TOKENS=N`, nei blocchi di prefill fino a N token il runtime aggiorna la matrice un token alla volta, nello stesso ordine del decode. Per i blocchi più lunghi usa la scansione a blocchi. Le due forme calcolano la stessa ricorrenza, ma raggruppano diversamente le operazioni in virgola mobile. La soglia predefinita è 1. Per sceglierla conviene misurare la larghezza delle teste e le lunghezze dei blocchi effettivamente usate. [Confronto fra le scansioni](../../measurements/qwen4-tiny-compile.json)

## Il decode esegue lo stesso programma un token alla volta

Con le proposte disattivate, il ciclo CPU chiama di norma lo stesso forward con `T=1`. Le posizioni avanzano. KV e convoluzione recuperano lo stato prodotto dai token precedenti. Le proiezioni dense leggono di nuovo i pesi impacchettati. Alcune proiezioni brevi e parte dell’attenzione rimangono sul thread principale per evitare un giro di sincronizzazione. Le fasi maggiori usano il pool.

In decode la CPU usa soprattutto prodotti NEON. L’attenzione con chiavi int8 compatibili può usare SME per i punteggi. Le build dense idonee possono selezionare esplicitamente il decode Metal. La scelta del prefill a più token è indipendente. [Dispatch delle proiezioni](../../../runtime/native.c#L2150) · [Punteggi int8 su SME](../../../runtime/tech/sme_attention.c) · [Unità di esecuzione](../hardware/execution-units.md)

## Inkling dal router all’uscita degli esperti

1. Il driver generale chiama `moe_block` a ogni applicazione MoE. Per un token, `route_token` ottiene i logit del router e `moe_select` sceglie gli esperti. Inkling ordina 128 punteggi sigmoidali con un bias di selezione. Normalizza e riscala **i punteggi senza bias** dei suoi otto esperti selezionati. Un Qwen MoE ordinario usa il softmax previsto dalla ricetta. [Chiamata generata](../../../src/lower/general.c#L547) · [Selezione](../../../runtime/tech/moe.c#L21)
2. Il runtime conta e raggruppa i token per esperto. Gli esperti più usati possono già trovarsi nel prefisso mappato del sidecar. Fuori dal prefisso, `issue_experts` controlla gli slot riutilizzabili e avvia le letture dei miss. I kernel attendono gli slot che usano. In decode a un token, il router dell’applicazione successiva può stimare cosa leggere in anticipo. La stima riguarda la residenza. La scelta effettiva usa le attivazioni dell’applicazione successiva. [Letture degli esperti](../../../runtime/native.c#L2676) · [Prefetch](../../../runtime/tech/moe.c)
3. Ogni esperto calcola gate e up, li combina e applica la proiezione down. L’attivazione ordinaria è `SiLU(gate) × up`. Inkling applica anche i softcap configurati a gate e up. Il runtime aggiunge ogni uscita di down moltiplicata per il peso di routing, in ordine di ID dell’esperto. In prefill, molti token nello stesso gruppo possono raggiungere la soglia SME di quell’esperto. In decode, selezione, attesa e calcolo si ripetono per ogni applicazione. Inkling 2 Mini ha 24 layer salvati e 48 applicazioni per token. Una sola copia dell’esperto riduce i byte del file. Una nuova visita richiede ancora calcolo e, in caso di miss, una lettura. [Calcolo e pianificazione MoE](../../../runtime/tech/moe.c#L308) · [Misure su Inkling](../../measurements/evidence.md)

Con tutti gli esperti selezionati attivi, lo streaming cambia la provenienza degli operandi. `MODEL_SKIP` abilita una modalità approssimata in decode. Può saltare un esperto non residente con peso basso e rinormalizzare gli altri. Potatura e ternario sono scelte di compilazione distinte. [Allocazione degli esperti](../compiler/weights/experts.md) · [Budget del runtime](context-and-cache.md)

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
