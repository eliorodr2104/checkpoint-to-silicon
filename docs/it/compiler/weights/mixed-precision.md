# Cosa succede a un peso?

[English](../../../en/compiler/weights/mixed-precision.md) · **Italiano** · [Español VE](../../../es-VE/compiler/weights/mixed-precision.md)

Seguiamo una riga di uscita di una proiezione. Il compilatore deve decidere quanti bit spendere, come codificarla e come il runtime potrà ricostruire il suo contributo a un token. Sono tre decisioni diverse.

## Che cosa sceglie il compilatore?

La ricetta identifica le matrici, i piccoli parametri appresi e i pesi condivisi nel checkpoint. L’allocazione automatica densa offre matrici compatte a 3, 4, 5 e 6 bit. Per un esperto instradato, di norma offre 2, 3 o 4 bit per tutte e tre le sue proiezioni insieme.

I 4 bit descrivono il codice di un coefficiente. Scale, offset, intestazioni di riga, allineamento degli esperti, altri parametri ed eseguibile contribuiscono alla dimensione totale. [Ricette](../../../../src/frontend/recipes.c) · [Formati impacchettati](../../../../src/quant/quant.h) · [Bit degli esperti](experts.md)

L’analisi di sensibilità densa misura quanto sostituire una matrice cambia le previsioni su dati riservati. Può stimare le altre larghezze a partire da un riferimento a 4 bit e dall’errore pesato in uscita. L’allocatore confronta il costo di qualità stimato più un prezzo per byte, aumenta il prezzo finché il piano rientra nel budget e usa i byte disponibili per i miglioramenti con il guadagno stimato più alto per byte. [Sensibilità e riferimento a 4 bit](../../../../src/analysis/sensitivity.c#L307) · [Allocazione](../../../../src/quant/quant.c#L1438)

Con `--bits` si indicano le larghezze. Il formato compatto supporta 2, 3, 4, 5, 6 e 8 bit per le forme compatibili. `MODELC_TABLE=1` offre anche tabelle a 3 e 4 bit all’allocazione automatica densa. I codici indicizzano una tabella di livelli appresi per matrice, moltiplicati per l’unità FP16 della riga. [Report e CLI](../../../../src/compile.c)

## Come viene adattata una proiezione?

1. **Raccoglie gli input.** `second_moment` calcola la media dei prodotti esterni `H = media(x xᵀ)`. L’errore `e` di una riga si valuta con `e H eᵀ`, cioè l’errore quadratico medio in uscita per quegli input. Nella calibrazione sequenziale, le operazioni successive ricevono gli output dei pesi già quantizzati. Il readout usa gli stati nascosti finali del riferimento. Un embedding separato usa la matrice identità come secondo momento, perché gli input originali sono one-hot. Embedding e readout legati condividono una sola matrice impacchettata. [Secondo momento](../../../../src/quant/quant.c#L1101) · [Calibrazione sequenziale e readout](../../../../src/quant/calibrate.c) · [Riuso dei pesi](matrix-reuse.md)
2. **Cambia base.** `rotation_make` crea una trasformazione di Hadamard normalizzata a blocchi con segni. Il quantizzatore ruota le righe dei pesi e il momento degli input. Il runtime trasforma gli input delle proiezioni nello stesso modo. In aritmetica esatta ruotare entrambi i lati conserva il prodotto. Arrotondare i pesi ruotati produce un’approssimazione diversa e distribuisce i coefficienti più grandi nel blocco. [Rotazione e preparazione](../../../../src/quant/quant.c#L21) · [Proiezione nel runtime](../../../../runtime/native.c)
3. **Sceglie i codici e rifinisce le griglie.** `gptq` usa il momento degli input con regolarizzazione per propagare l’errore di arrotondamento alle colonne ancora da trattare. `repair` rifinisce scale e offset a codici interi fissi e adotta la correzione solo se riduce l’errore dopo l’arrotondamento delle intestazioni. Il riferimento C quantizzato decodifica, inverte la rotazione dei pesi e arrotonda i valori a FP16. I prodotti nativi leggono i codici impacchettati. [GPTQ e correzione](../../../../src/quant/quant.c#L429) · [Decodifica del riferimento](../../../../src/quant/quant.c#L738)

## Come si ricava un numero dai byte?

Ogni gruppo compatto copre 64 colonne e il formato memorizza quattro righe per tassello. Ogni riga ha un’unità FP16. Per ogni gruppo, la riga ha un byte di scala senza segno e un byte di zero con segno. `pack_matrix` memorizza intestazioni e codici.

Il valore matematico nella base ruotata è `(codice − 0,5 × byte_zero) × (unità_fp16_riga × byte_scala)`. Con unità `1/64`, scala `8`, zero `3` e codice `5`, il valore è `(5 − 1,5) / 8 = 0,4375`. [Decodifica](../../../../src/quant/quant.c#L1215)

In un tassello a 4 bit, un gruppo di quattro righe contiene 128 byte di codici e 8 di intestazioni. Le quattro unità FP16 aggiungono 8 byte per l’intero tassello, condivisi fra i suoi gruppi di colonne. [Impacchettamento](../../../../src/quant/quant.c#L1141)

## Che cosa decidono il piano di esecuzione e le prove di qualità?

L’allocazione decide il formato da memorizzare. GPTQ lo adatta agli input. Il lowering registra offset e formati e genera il driver del forward. Il runtime può scegliere i percorsi compatibili NEON, SME o Metal e la precisione degli input. I coefficienti impacchettati restano nel blocco dati dei pesi. I formati KV e la precisione delle attivazioni o dell’accumulazione sono indipendenti dai bit dei coefficienti memorizzati. [Lowering](../../../../src/lower/general.c) · [Pipeline](../pipeline.md) · [Percorsi di esecuzione](../../runtime/decode-and-prefill.md)

Nei layer densi compatibili, la sensibilità può scegliere di incorporare i guadagni RMSNorm nelle proiezioni successive. Inkling conserva in BF16 le matrici dei prodotti del router e dei controller e in float norme, bias del router e coefficienti della convoluzione. I cicli appresi condividono i pesi delle visite allo stesso layer. Sostituzione e fattorizzazione fra layer restano esperimenti misurati.

La ricerca C valuta il candidato. Il gate nativo verifica il binario collegato sui pannelli serviti e riporta separatamente la copertura di prefill e decode. [Scelta dei guadagni da incorporare](../../../../src/compile.c#L222) · [Formato dei parametri Inkling](../../../../src/lower/general.c#L40) · [Riuso ed esperimenti](matrix-reuse.md) · [Protocollo di misura](../../measurements/protocol.md) · [Note tecniche](../../../design/weight-transforms.md)

---

[Indice](../../README.md) · [Prima · La compilazione](../pipeline.md) · [Dopo · Allocazione degli esperti](experts.md)
