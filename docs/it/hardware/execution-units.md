# Unità di esecuzione

[English](../../en/hardware/execution-units.md) · **Italiano** · [Español VE](../../es-VE/hardware/execution-units.md)

Il binario compilato richiede Arm I8MM per il percorso quantizzato con `USDOT`. Sceglie tra percorsi CPU e Metal in base alle operazioni e ai layout del piano generato, alle capacità della macchina e alla forma della richiesta. `"$BIN" info` mostra le capacità del binario. [Avvio e dispatch](../../../runtime/native.c), [compatibilità GPU](../../../src/lower/lower.c)

| Unità | Ruolo in C2Si |
| --- | --- |
| CPU e NEON | Prodotti di matrici impacchettate, decode, prefill corti e gestione dello stato. I core ad alte prestazioni e quelli ad alta efficienza partecipano tramite il pool di worker. |
| SME2 | Kernel di matrice e attenzione sulle build e sull’hardware compatibili. Con più token si riusano gli operandi tra le lane. Forma dei tile, precisione e costo di conversione determinano compatibilità e vantaggio. |
| GPU e Metal | Prefill con interi layer su GPU o diviso tra CPU e GPU per i piani densi compatibili. Altre build compatibili possono attivare il prefill ibrido per operazioni specifiche, con lo stato gestito dalla CPU. |
| Apple Neural Engine (ANE) | Esperimenti Core ML in `bench/ane`. Il runtime compilato usa al momento CPU e Metal. |

[Kernel CPU e SME](../../../runtime/tech/sme_fused.c), [host Metal](../../../runtime/metal.m), [esperimento ANE](../../../bench/ane/ane_formats.py)

Nelle prove su M4, tiny Qwen2 ha eseguito il prefill su GPU e quello diviso tra GPU e CPU. Su tiny Inkling sono state provate alcune operazioni ibride. Con cinque offload e 512 token, le mediane erano **35,24 ms su CPU** e **150,83 ms in ibrido**, con gli stessi punteggi sulle righe provate. La misura include dispatch e sincronizzazione. Il confronto su Inkling a dimensione reale resta aperto. [Risultati ibridi](../../measurements/evidence.md)

L’audit ANE ha misurato l’equivalente di 11,8 TFLOP/s per un singolo prodotto di matrici in Core ML, a 256 token con pesi int8 per canale. I formati a gruppi di 64 provati sono ricaduti su CPU. La prova riguarda la fattibilità dei layout dei pesi, mentre decode, attenzione e MoE end-to-end richiedono altre misure. [Misure ANE](../../measurements/evidence.md), [sorgente del benchmark FFN](../../../bench/ane/ane_ffn.py)
