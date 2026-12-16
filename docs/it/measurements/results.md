# Risultati misurati su Apple M4

[English](../../en/measurements/results.md) · **Italiano** · [Español VE](../../es-VE/measurements/results.md)

Le prove usano un Apple M4 base con 16 GB di memoria unificata. Ogni risultato indica checkpoint, carico e output misurato. Le build storiche e i fixture piccoli verificano aspetti diversi della tesi. [Tesi](../thesis/README.md) · [Protocollo di misura](protocol.md) · [Registro delle prove](../../measurements/evidence.md)

## Il compilatore riesce a comprimere ed eseguire due checkpoint densi?

Le due compilazioni storiche di Qwen2.5 miravano a ridurre del 70% il peso rispetto ai file FP16. Entrambe hanno rispettato il limite nativo di +5% di perplessità sui testi inglesi e italiani valutati. Il prefill usa input da 512 token. I tempi includono il lavoro del compilatore in ciascuna prova. [Prove sui modelli densi](../../measurements/evidence.md#dense-models) · [Pipeline del compilatore](../compiler/pipeline.md)

| Modello | Pesi | ΔPPL nativa EN / IT | Prefill | Decode | Build |
|---|---:|---|---:|---:|---:|
| Qwen2.5-0.5B-Instruct | 296 MB | +3,26% / +3,72% | 2.691 tok/s | 259 tok/s | 24 min |
| Qwen2.5-1.5B-Instruct | 926 MB | +1,24% / +2,85% | 555 tok/s | 98 tok/s | 83 min |

Per lo 0.5B il candidato C era a +3,28% EN e +3,19% IT. Lo scarto NLL riportato tra nativo e C era di 0,0052 nat/token. L’accordo col candidato C misura la fedeltà dell’implementazione. La colonna della perplessità nativa misura la perdita rispetto al checkpoint. I tempi riguardano checkpoint diversi e sono osservazioni singole.

## Dove cambia il vantaggio tra CPU e GPU?

Una prova distinta con lo 0.5B residente, sotto carico variabile, ha confrontato il q70 da 296 MB con il Q4_K_M di Ollama da 397 MB. Con le proposte speculative disattivate il decode CPU di q70 ha raggiunto 185–230 tok/s, contro circa 168–172 su Ollama GPU. Il decode Metal di q70 ha raggiunto 138 tok/s.

Su un altro carico di otto prompt il greedy con proposte speculative ha raggiunto 280 tok/s. La velocità con proposte dipende dall’accettazione e dalla sequenza generata. [Confronto a modello residente](../../measurements/evidence.md#resident-prefill-and-ollama) · [Strumento di confronto](../../../tools/bench_compare.py)

| Token del prompt | Prefill q70 SME, tok/s | Prefill q70 Metal, tok/s | Prefill Ollama GPU, tok/s | q70 SME / Metal / NEON, mJ/token di prompt |
|---:|---:|---:|---:|---|
| 128 | 2.312 | 2.026 | 2.125 | 2,6 / 3,1 / 12,2 |
| 512 | 2.617 | 2.862 | 3.104 | 2,7 / 4,5 / 15,2 |
| 1.024 | 2.510 | 2.953 | 3.204 | 3,0 / 4,9 / 18,2 |

SME è in vantaggio a 128 token. Ollama GPU è davanti a 512 e 1.024. Le colonne energetiche coprono solo processo e GPU per q70. In questa campagna la perplessità nativa di q70 è aumentata del +4,13% EN e +4,23% IT. Resta da misurare la qualità di Ollama sugli stessi token. [Contatori di energia](../hardware/memory-and-energy.md)

## Come cambiano i risultati con esperti e loop appresi?

Il Qwen3-30B-A3B a larghezze miste da 12,61 GB, prima del tuning host, ha ottenuto 147–186 tok/s in prefill EN di 1.024 token e 29,0–29,7 tok/s in decode EN con continuazione imposta, con un budget di 6 GiB per gli esperti. Tutti e cinque i pannelli nativi di decode hanno rispettato il limite. Il prefill di codice è arrivato a +5,23% PPL, oltre il limite di +5%. La qualificazione richiede entrambe le modalità. [Prove sui modelli con esperti](../../measurements/evidence.md#routed-weights-and-trained-loops)

Un’altra prova con Qwen3-30B-A3B uniforme a 4 bit (15,50 GB di esperti e 846,6 MB di eseguibile) ha variato il budget degli esperti nell’ordine 6/8/10/10/8/6 GiB, mentre il carico di sistema oscillava fra 5 e 9,6. Con prompt di 1.024 token e 256 token di continuazione forniti, il decode EN è passato da 20,1–20,2 tok/s a 6 GiB a 29,3–33,1 a 8 GiB.

A 10 GiB è sceso a 10,6–13,4 con quel carico concorrente. Il budget da 10 GiB ha dato il 99,4% di hit degli esperti, ma con pressione sulle pagine mappate. Eseguibile e KV si sommano al budget degli esperti. [Memoria degli esperti](../compiler/weights/experts.md) · [Contesto e cache](../runtime/context-and-cache.md)

Inkling 2 Mini esegue 48 applicazioni per token su 24 layer memorizzati. La build uniforme a 4 bit da 13,99 GB ha misurato 21,5–27,4 tok/s in prefill da 1.024 token e 5,96 EN / 6,69 IT tok/s in decode greedy senza proposte, con 6 GiB di esperti e carico concorrente. Lo scarto nativo/C di +0,0055 nat/token copre otto righe EN/IT da 128 predizioni.

La build storica a precisione mista da 10,90 GB ha usato un prompt di 26 token e ne ha generati 127 in greedy, senza proposte e con `MODEL_MEMORY=8`. Ha raggiunto 14,5 tok/s, con 49,3 ms nelle fasi dei worker e 19,4 ms seriali per token.

Le misure della build uniforme e di quella mista storica differiscono per prompt, impostazioni di memoria e carico. L’eseguibile conservato da 10,91 GB ha un risultato separato sui testi riservati. [Gate completo](../../measurements/evidence.md#full-held-out-inkling-gate) · [Contatori del profilo](../../../runtime/native.c)

## Compilazione di Inkling reale entro 4 GiB

Questa campagna ha usato quattro worker del compilatore, un thread BLAS, 12.800 token di calibrazione e un budget pesi da 10,9 miliardi di byte. Il riferimento usa il checkpoint pubblicato, decodificato dai suoi formati. Ha richiesto 1 h 32 min 20 s per le 320 righe di gate e 34 min 28 s per le 90 righe di ricerca.

La sensibilità è stata riusata. Il guard RSS ha fermato due tentativi intorno a 4.000 MiB. Il primo ha preservato 20 layer calibrati su 24 e il secondo tutti e 24. [Prove a memoria vincolata](../../measurements/evidence.md#compilation-with-constrained-memory) · [Criteri di ripresa](../../roadmap/compiler.md#cmp-memory)

La ripresa ha caricato tutti i 24 layer in 162,74 s, valutato le 90 righe del candidato C in 26 min 44 s con picco RSS di 1,80 GiB, eseguito il lowering in 31,91 s e il primo link in 10,3 s. Pesi principali ed esperti dopo il lowering occupavano 10.899.679.488 byte. L’eseguibile iniziale con gli esperti occupava 10.907.837.344 byte. I tempi descrivono le fasi della ripresa. Le dimensioni distinguono il budget dei pesi da quanto si distribuisce.

| Ricerca, 9.198 predizioni per gruppo | EN | IT | Codice | Matematica | Ragionamento |
|---|---:|---:|---:|---:|---:|
| NLL checkpoint, nat/token | 2,168016 | 2,383075 | 1,028545 | 1,051392 | 1,547802 |
| NLL candidato C, nat/token | 2,193731 | 2,422514 | 1,082381 | 1,065706 | 1,544760 |
| ΔPPL | +2,605% | +4,023% | +5,531% | +1,442% | −0,304% |
| KL (primi 16 del riferimento + massa residua), nat/token | 0,030510 | 0,044794 | 0,045970 | 0,016482 | 0,015006 |

Il codice supera +5% nella ricerca C. La tabella copre il candidato prima della verifica nativa. Il record nativo separato descrive l’accordo col C e la copertura del confronto con il checkpoint. [Verifica nativa](../../roadmap/inkling.md#ink-gate)

Nella ricerca nativa il dominio codice ha registrato +5,46% di perplessità. Lo scarto massimo fra nativo e scorer C era 0,0016 nat/token. Su cinque righe riservate, il maggior aumento fra i domini è stato +3,133% in prefill e +3,001% in decode. In una chat greedy separata a 3 GiB, il primo token è arrivato dopo 2,659 s e i successivi 31 sono stati generati a 4,64 tok/s. Il modello ha esaurito i 32 token durante il ragionamento, prima di dare una risposta visibile. [Risultati per dominio e condizioni di misura](../../measurements/evidence.md#native-scores-and-free-generation-under-the-memory-cap)

## Come si è comportato l’eseguibile Inkling conservato sui testi riservati?

L’eseguibile originale da 10,91 GB ha superato il gate per tutti e cinque i domini in entrambe le modalità. Il prefill ha valutato 64 righe per dominio. Il decode ha seguito un token alla volta i testi di riferimento sulle stesse prime 16 righe. Ogni riga contribuisce 511 predizioni. Il totale è di 204.400 valutazioni su 163.520 posizioni distinte. Il picco di RSS complessivo campionato è stato di 7,14 GiB con un limite di 8 GiB. Le misure del relink sono riportate a parte. [Protocollo e identità dell’eseguibile](../../measurements/evidence.md#full-held-out-inkling-gate)

| Variazione della perplessità rispetto al checkpoint | EN | IT | Codice | Matematica | Ragionamento |
|---|---:|---:|---:|---:|---:|
| Prefill | +1,432% | +3,916% | +4,285% | +0,620% | −0,319% |
| Decode | +0,552% | +3,796% | +4,600% | +0,849% | −0,577% |

La soglia del +5% si applica alle stime puntuali. Per il codice, i limiti superiori unilaterali al 95% sono +5,043% in prefill e +6,978% in decode. Sulle stesse prime 16 righe di codice, il prefill era a +4,383% e il decode a +4,600% rispetto al checkpoint. Su quelle righe la perplessità del decode era più alta dello 0,207% rispetto al prefill. [Dati per riga](../../measurements/inkling-gate.json)

## Cos’è successo provando Inkling con llama.cpp a 8 GiB?

Su Apple M4, C2Si e llama.cpp con il GGUF Omko IQ2_XXS hanno eseguito una richiesta CPU ciascuno, con gli stessi 64 ID di input da Wikipedia e 32 token greedy in uscita. Gli ID generati differivano. Il primo token è arrivato dopo 1,62 s e 5,23 s. Gli altri 31 hanno richiesto 1,74 s e 2,44 s. Al secondo caricamento di llama.cpp, l’RSS campionato dell’albero di processi ha raggiunto 8.206,9 MiB. Il guard ha fermato il processo e il prompt di codice non è partito. La prova non ha completato alcun blocco ABBA. Manca una valutazione di qualità abbinata tra le due quantizzazioni. [Tempi, memoria ed energia](../../measurements/evidence.md#inkling-external-memory-stop)

## Ollama è riuscito a servire lo stesso prompt Inkling entro il budget di memoria?

Su Apple M4 con 16 GiB, Ollama 0.40.21 ha registrato il GGUF Omko IQ2_XXS da 10,15 GB in un archivio isolato. Una richiesta reale a `/api/generate` ha avviato il suo runner. Erano previsti 64 token di input e 32 di output, con un contesto di 2.048 token. Tutti e tre gli avvii si sono fermati durante l’inizializzazione, prima del primo token restituito.

| Configurazione CPU | Esito | Picco RSS / footprint del gruppo |
|---|---|---:|
| Riordino dei pesi predefinito | macOS ha segnalato pressione durante il caricamento. Il runner aveva richiesto un buffer di 5.003 MiB per riordinare i pesi. | 7,73 / 4,32 GiB |
| Riordino disattivato, batch 64 | Il caricamento dei tensori è riuscito. La creazione del contesto ha restituito HTTP 500 inizializzando Metal, anche con zero layer sulla GPU. | 7,46 / 0,37 GiB |
| Riordino disattivato, batch 64, GPU esclusa esplicitamente e offload KV disattivato | Durante la mappatura dei pesi il gruppo ha superato la soglia prudenziale RSS di 7,5 GiB. Il limite esterno era 8 GiB. | 7,53 / 0,36 GiB |

I contatori del Mac non hanno registrato nuove scritture in swap. La pressione è tornata normale e i processi dedicati si sono chiusi. La registrazione attesta che Ollama riconosce l’architettura. Per confrontare velocità, energia e qualità occorre una richiesta completata. In due prove precedenti sullo stesso input e con 6 GiB, C2Si ha raggiunto 25,87 tok/s in prefill e 11,43 in decode sul prompt Wiki, 21,61 e 7,97 sul codice. Il decode conta i 31 passi successivi al primo token. [Tracce di avvio e tempi nativi](../../measurements/inkling-ollama-comparison.json)

## Cosa hanno verificato le prove piccole?

- **Riuso nel compilatore.** In una prova accoppiata su tiny Inkling con target 3 MB, due worker, un thread BLAS e riferimento del gate già in cache, 127,74 s a freddo e 39,25 s a caldo. Gate e prove prestazionali sono stati eseguiti entrambe le volte. SHA-256 coincidenti per eseguibile finale, file esperti e file del lowering, con statistiche del gate identiche. Il confronto misura un fixture e condizioni di cache abbinate. [Requisiti delle cache](../../roadmap/compiler.md#cmp-cache)
- **Scoring limitato e gate completo.** Una distinta prova integrata su tiny ha richiesto 89,97 s col riferimento del gate in cache. Una prova con riferimento ricostruito ha richiesto 108,05 s. Stesso target e limite dei worker, pesi identici. La prova integrata ha passato tutti e cinque i pannelli con 64 righe di prefill e 16 di decode per gruppo, scarto nativo/C massimo di 0,003369 nat/token. I tempi includono più fasi e riguardano un fixture. [Prove sui fixture](../../measurements/evidence.md#small-fixtures-and-targeted-comparisons)
- **Offload GPU parziale.** Su tiny Inkling con cinque gruppi di operazioni in GPU, i punteggi per riga coincidevano nei formati KV 0, 4 e 5 con un budget di un byte per gli esperti. A 512 token le mediane accoppiate erano 35,24 ms su CPU e 150,83 ms in ibrido. A 1.037 token erano 70,45 e 297,41 ms. Il tempo complessivo include dispatch sul dispositivo e sincronizzazione. [Test ibrido](../../../tests/check_hybrid.py) · [Qualificazione del prefill](../../roadmap/inkling.md#ink-prefill)
- **Limite della finestra scorrevole.** Le righe native tiny da 509–512 token si sono ripetute identiche 20 volte con uno e quattro thread richiesti. Un test separato su tile da 252–255 posizioni ha trovato accordo entro 2e−5 rispetto all’oracolo FP32. Le prove coprono il confine del ring e i limiti della memoria di lavoro. [Regressione del ring](../../../tests/test_sme_ring.c)

## Dove ha perso un’ottimizzazione?

Sostituire layer adiacenti di Qwen2.5-0.5B con coppie condivise ha aumentato la perplessità dell’81% in inglese e del 217% in italiano dopo due milioni di token di distillazione. Anche le fattorizzazioni provate hanno perso contro la quantizzazione per matrice a parità di byte. Il checkpoint del confronto era stato addestrato con layer indipendenti. Il loop appreso di Inkling riusa i pesi nel modello originale. [Trasformazioni dei pesi](../../design/weight-transforms.md)

Su ANE dell’M4, un prodotto di matrici a 256 posizioni ha raggiunto 11,8 TFLOP/s equivalenti con pesi int8 per canale. I formati provati a gruppi di 64 valori sono stati eseguiti su CPU. La misura qualifica un operatore e un layout. [Prove Core ML](../../../bench/ane/) · [Risultati di ricerca](../research/README.md)

---

[Indice](../README.md) · [Prima · Protocollo di misura](protocol.md) · [Dopo · Domande di ricerca](../research/README.md)

## Confronto breve sul runtime a pesi fissi

Il relink ha richiesto 13,73 s riutilizzando i pesi originali della build. Con 4 GiB e quattro thread CPU il prefill di 16 token da zero ha raggiunto circa 11 tok/s. Sulla continuazione fissa di 16 passi il kernel Q4 generato ha misurato 5,19 tok/s contro i 5,18 del generico. Lo scheduling concatenato dei controller ha misurato 4,43 tok/s contro 5,10 con la concatenazione disattivata. I checksum coincidevano. [Misure e condizioni](../../measurements/evidence.md#retained-inkling-runtime-comparisons)

## Perché il limite di RAM cambia la velocità di Inkling?

Sul binario M4 conservato, con gli stessi 16 token di prompt e 16 passi di continuazione, il decode passa da 5,19 tok/s a 4 GiB a 8,96 a 6 GiB e 15,02 a 8 GiB. Nel frattempo l’attesa degli esperti scende da 2,30 a 0,32 secondi. Il disassemblato identifica le chiamate di lettura e di attesa che collegano questi due risultati. [Istruzioni, contatori e riproduzione](inkling-runtime.md)

## Come si confronta il certificato di Qwen4-Mixed-16G con i punteggi di terzi?

Il certificato ha valutato la build compilata su sottoinsiemi con seed (1729, prompt chat, ragionamento disattivato, 8 GiB). Una corsa standard ha usato 100 esempi GSM8K, 100 IFEval e 140 MMLU-Pro. Una corsa estesa successiva è stata fermata dopo GSM8K e IFEval: MMLU-Pro ha perso circa tre ore di lavoro e non esiste un certificato pubblico. Il campione standard è contenuto in quello esteso. Non esiste una corsa BF16 sugli stessi esempi, quindi ogni confronto del certificato è `NO_REFERENCE`. L’originale da 106 GB non gira su questo Mac.

| Benchmark | Standard (n) | Esteso (n) | Originale BF16, terzi | Stesso modello a 4 bit, terzi |
|---|---|---|---|---|
| GSM8K strict | 97,0% (91,5–99,0), 100 | 96,2% (94,1–97,6), 500 | 93,3, 95,3, 97,2 | 96,9–97,1 |
| IFEval prompt-strict | 80,0% (71,1–86,7), 100 | 79,9% (76,3–83,0), 541 | 77,4, 79,3, 79,9 | non trovato |
| MMLU-Pro | 75,7% (69,3–82,1), 140 | interrotto | 73,2, 78,2, 81,9 | non trovato |

I valori di terzi vengono da schede della community e post di forum che differiscono per harness, shot, limite di token e campione, quindi indicano un intervallo e non una base di confronto. Le uniche coppie appaiate sono GSM8K su 1.319 esempi: 97,19% BF16 contro 97,12% NVFP4 e 96,89% INT4. [Valori e fonti](../../measurements/qwen4-certificate-vs-third-party-m4.json)

I tre punteggi stanno dentro l’intervallo riportato per l’originale. GSM8K a 500 esempi è 1,0 punti sotto il 97,2% del BF16 sul set completo, con un intervallo che lo include. Gli intervalli non escludono una perdita di circa tre punti su GSM8K, quattro su IFEval o nove su MMLU-Pro (l’ultimo dal piccolo campione standard). La misura diretta contro l’originale è il gate numerico: la perplessità varia da -0,2% a +3,2% su cinque domini, entro il limite del 5%, con KL 0,04–0,12 nat e accordo top-1 dell’82–93%. [Certificazione](certification.md)
