# Unità di esecuzione

[English](../../en/hardware/execution-units.md) · **Italiano** · [Español VE](../../es-VE/hardware/execution-units.md)

Il binario compilato usa Arm I8MM per il percorso quantizzato con `USDOT`. Il piano del modello contiene dimensioni, operazioni e layout impacchettati per il runtime. Il dispatch usa queste informazioni insieme alle capacità della macchina e alla richiesta. `"$BIN" info` mostra capacità e impostazioni di tuning incorporate. [Piano generato](../../../src/lower/lower.c) · [Avvio e dispatch](../../../runtime/native.c)

| Unità | Ruolo in C2Si |
|---|---|
| CPU e NEON | Prodotti di matrici impacchettate, decode, prefill corti e gestione dello stato. Il pool può usare core ad alte prestazioni e core ad alta efficienza. |
| SME2 | Kernel di matrice e attenzione sulle build e macchine compatibili. Con più token si riusano gli operandi. Forma del tile, precisione e conversione influenzano la soglia rispetto a NEON. |
| GPU e Metal | Prefill con interi layer su GPU o diviso tra CPU e GPU per i piani densi compatibili. Le build looped compatibili possono attivare operazioni GPU selezionate con stato gestito dalla CPU. Il decode predefinito è su CPU. |
| Apple Neural Engine (ANE) | Esperimenti di fattibilità Core ML in `bench/ane`. Il runtime distribuito usa CPU e Metal. |

[Kernel CPU e SME](../../../runtime/tech/sme_fused.c) · [Host Metal](../../../runtime/metal.m) · [Layout ANE](../../../bench/ane/ane_formats.py)

## Dal profilo del target al dispatch della richiesta

1. **Profilo del target.** `--target host` chiama `target_probe`. Legge estensioni della CPU, numero di core, geometria di cache e pagine, memoria e informazioni GPU. Brevi microbenchmark misurano il prodotto scalare intero, la capacità SME dove disponibile e la banda di memoria. La prova SSD appartiene al comando autonomo `probe` e si può disabilitare con `--ssd off`. I target nominati e i profili JSON forniscono le capacità senza eseguire il benchmark dell’host. [Codice del target](../../../src/target/target.c)
2. **Misura sul modello.** La compilazione host esegue un link iniziale e prova l’eseguibile su sequenze di token fisse. Il tuner confronta thread, pool, layout KV compatibili, forme e precisioni SME e percorsi di prefill. Usa latenza, energia e controlli di qualità dove cambia l’aritmetica. Scrive soglie e impostazioni nel piano prima del link finale. Target nominati e profili salvati usano impostazioni di tuning predefinite. [Link del compilatore](../../../src/compile.c) · [Tuner host](../../../src/lower/tune.c)
3. **Scelta per richiesta.** `MODEL_PREFILL=auto` usa le soglie di velocità o energia secondo `MODEL_PREFER=speed|eco`. Una richiesta singola e un server persistente possono avere soglie GPU diverse, perché cambiano i costi di avvio e mappatura dei pesi. Il runtime controlla hardware, piano e layout KV e considera la dimensione del blocco. `MODEL_PREFILL=neon` fissa il percorso vettoriale CPU per il confronto. `MODEL_PREFILL=cpu` consente SME quando applicabile. La modalità ibrida si attiva esplicitamente nei binari compilati con quel supporto. [Fasi del runtime](../runtime/decode-and-prefill.md) · [Sorgente del dispatch](../../../runtime/native.c)

## Copertura delle prove hardware

Nella prova tiny Qwen2 sono stati esercitati il prefill interamente su Metal e quello diviso tra CPU e GPU. Tiny Inkling ha esercitato alcune operazioni ibride. Con cinque gruppi di operazioni GPU attivi e 512 token, le mediane erano **35,24 ms su CPU** e **150,83 ms in ibrido**, con gli stessi punteggi per le righe provate. Il tempo complessivo include dispatch e sincronizzazione. Resta aperto il confronto su Inkling a dimensione reale. [Test ibrido](../../../tests/check_hybrid.py) · [Risultati misurati](../measurements/results.md)

L’audit ANE ha misurato l’equivalente di 11,8 TFLOP/s per un prodotto di matrici Core ML a 256 token con pesi int8 per canale. I layout a gruppi di 64 provati sono ricaduti su CPU. La sonda copre un operatore e un layout. Decode, attenzione e MoE richiedono misure complete separate. [Misure ANE](../../measurements/evidence.md#what-did-not-transfer-to-the-runtime) · [Sorgente del benchmark FFN](../../../bench/ane/ane_ffn.py)

Vedi la [tesi](../thesis/README.md), [Assembly e C](assembly-and-c.md) e [Memoria ed energia](memory-and-energy.md).

---

[Indice](../README.md) · [Prima · Contesto e cache](../runtime/context-and-cache.md) · [Dopo · Assembly e C](assembly-and-c.md)
