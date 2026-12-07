# Cosa succede a un peso

[English](../../../en/compiler/weights/mixed-precision.md) · **Italiano** · [Español VE](../../../es-VE/compiler/weights/mixed-precision.md)

Un checkpoint contiene matrici, piccoli parametri appresi e una configurazione. La ricetta ne identifica il ruolo. Su un modello denso l’allocatore automatico può scegliere 3, 4, 5 o 6 bit per matrice. Su un esperto instradato sceglie di norma 2, 3 o 4 bit per l’insieme delle sue proiezioni. «4 bit» descrive i coefficienti memorizzati. Scale, offset, allineamento, altri parametri ed eseguibile occupano ulteriore spazio.

## Seguire una proiezione

1. La calibrazione misura gli input della proiezione. Un errore in una direzione che pesa molto sull’output può contare più di un errore numericamente simile altrove.
2. Sulle matrici idonee una trasformazione di Hadamard a blocchi con segni ruota le righe dei pesi. Il kernel applica all’input la trasformazione corrispondente. Il cambio di base distribuisce i coefficienti di grande ampiezza prima dell’arrotondamento.
3. GPTQ sceglie piccoli codici interi e propaga l’effetto dell’arrotondamento alle colonne ancora da adattare. A codici fissi il compilatore rifinisce scale e offset. Il formato compatto raggruppa 64 colonne e dispone quattro righe per tassello. Il kernel usa scale e offset mentre esegue il prodotto.
4. Il lowering registra posizione del blocco e kernel compatibile. Se embedding e proiezione di uscita condividono i pesi, condividono anche la matrice impacchettata. Un embedding separato usa una calibrazione adatta all’accesso per indice. Con `MODELC_TABLE=1`, le matrici dense idonee possono usare anche tabelle di livelli appresi.

## Quali trasformazioni entrano nel binario

Il compilatore può incorporare i guadagni di una RMSNorm densa nella proiezione successiva quando la misura lo giustifica. Su Inkling, i parametri appresi di router, convoluzione e controllo dei residui mantengono rappresentazioni BF16 o float dedicate. I layer che il modello ha imparato a ripetere occupano una sola copia. La sostituzione di matrici tra layer e la fattorizzazione a basso rango con residuo sono state provate nell’analisi di sensibilità. La fusione generica di esperti addestrati resta un’idea di ricerca. Piano di esecuzione e driver diventano istruzioni. I coefficienti impacchettati rimangono nel blocco dati dei pesi.

[Quantizzatore e formato](../../../../src/quant/quant.c) · [Calibrazione](../../../../src/quant/calibrate.c) · [Prove di sensibilità](../../../../src/analysis/sensitivity.c) · [Formati e manipolazione dei pesi](../../../design/weight-transforms.md)
