# Quali esperti perdono bit?

[English](../../../en/compiler/weights/experts.md) · **Italiano** · [Español VE](../../../es-VE/compiler/weights/experts.md)

Inkling 2 Mini distribuisce gli esperti di 20 layer in NVFP4 e di quattro in MXFP8. Il lettore decodifica i valori pubblicati con le scale di blocco e separa le proiezioni gate, up e down. Sono questi valori a definire il riferimento iniziale. Un checkpoint in piena precisione precedente alla pubblicazione costituirebbe un altro riferimento.

Il router attiva otto esperti su 128 per applicazione MoE. Il compilatore stima come l’errore sui pesi, a ciascuna larghezza, influisce sulle previsioni di un insieme riservato. Su un MoE ordinario la calibrazione può usare i token inviati al singolo esperto. Su Inkling le visite allo stesso layer condividono le statistiche di ingresso per gate e up. Per down si usa una matrice identità come stima del secondo momento. Anche un esperto usato poco può meritare più byte se è sensibile. Nel budget entrano gli allineamenti e le parti del modello a costo fisso.

| Opzione | Scelta ed effetto |
|---|---|
| 2/3/4 bit | La ricerca ordinaria assegna la stessa larghezza alle tre proiezioni di un esperto. Più precisione richiede più spazio. |
| P0, potatura | Se l’opzione è attiva e l’esperto è idoneo, l’allocatore può eliminarne i pesi. Il router lo esclude prima del top-K. Almeno i primi K esperti per frequenza sono protetti dalla potatura automatica. |
| T1, ternario | Un esperto poco residente e idoneo può usare tre valori: scala negativa, zero e scala positiva. Cinque cifre ternarie stanno in un byte. In lettura vengono espanse per il kernel a 2 bit. |
| Ricalibrazione del router | Usa i punteggi del router di riferimento per adattare quello candidato. È attiva di default sul MoE ordinario in streaming, facoltativa su Inkling con loop. |

Con `MODELC_MOE_LOW=3` l’allocatore può valutare P0 e T1. In una prova reale sul quarto di esperti meno usato del layer 8, la divergenza KL era circa 0,0027 a 2 bit, 0,0028 in ternario e 0,0038 con potatura. È una misura per quel layer. Per conoscere quanti esperti abbiano cambiato formato e l’effetto sulla qualità nativa dell’intero modello serve il report della relativa build. [Protocollo di misura](../../measurements/protocol.md) · [Dettagli delle prove](../../../measurements/evidence.md)

[Formati di origine](../../../../src/frontend/nvfp4.c) · [Idoneità e allocazione](../../../../src/analysis/moe.c) · [Calibrazione degli esperti](../../../../src/quant/experts.c) · [Routing nativo](../../../../runtime/tech/moe.c) · [Note sulle prove](../../../design/weight-transforms.md)
