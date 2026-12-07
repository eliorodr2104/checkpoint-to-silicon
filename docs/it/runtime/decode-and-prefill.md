# Prefill e decode

[English](../../en/runtime/decode-and-prefill.md) · **Italiano** · [Español VE](../../es-VE/runtime/decode-and-prefill.md)

Il **prefill** legge il prompt a blocchi, costruisce lo stato di attenzione e convoluzione e calcola i logit per il primo nuovo token. Il **decode** usa quello stato e aggiunge i token generati in ordine. Con `bench` la continuazione è già fornita, quindi due backend elaborano la stessa sequenza anche se i loro punteggi differiscono. `serve` tiene aperti pesi e stato di sessione tra le richieste. [Runtime nativo](../../../runtime/native.c), [mappa del runtime](../../design/runtime.md)

## Come cambia il carico di lavoro

- **Prefill.** Ogni matrice serve più token. Le letture dei pesi si distribuiscono tra i token e i tile di SME o i kernel Metal compatibili hanno più lavoro per le loro lane. Alla latenza contribuiscono anche attenzione, conversione degli operandi impacchettati, routing degli esperti e proiezione finale. [Dispatch SME](../../../runtime/native.c), [attenzione](../../../runtime/tech/attention.c), [shader Metal](../../../runtime/prefill.metal)
- **Decode.** Il passo a un token usa di norma kernel NEON per i prodotti di matrice e il pool di worker. Ogni passo deve accedere ai pesi e al contesto di attenzione e caricare gli esperti che mancano. A questa granularità pesano di più il dispatch del pool, le piccole proiezioni e la sincronizzazione. [Pool e misure dei tempi](../../../runtime/native.c), [routing degli esperti](../../../runtime/tech/moe.c)
- **Verifica speculativa.** Il modello principale può controllare più proposte in un passaggio. Il prompt lookup propone sequenze già presenti nel contesto. Le build Inkling compatibili possono usare il drafter DSpark con `MODEL_MTP_DIR=DIR` e `MODEL_KV=0`. Il modello principale verifica i token prima di accettarli. `MODEL_DRAFT=0` permette il confronto con un passo per token. [Generazione e verifica](../../../runtime/native.c), [stato DSpark](../../../runtime/tech/mtp.c)

## Come leggere un benchmark

Imposta `BIN` sul percorso di un eseguibile già compilato. Questo input contiene quattro token di prompt e due token di continuazione forzata.

```sh
"$BIN" info
printf '6 11 12 13 14 15 16\n' | MODEL_PREFILL=neon MODEL_DRAFT=0 "$BIN" bench 4
```

In `METRICS` leggi `prefill_ms`, `decode_ms`, `decode_steps` e `reused_tokens`. La richiesta breve verifica il protocollo. Per confrontare due percorsi, usa lo stesso binario, gli stessi ID, lo stesso formato di cache, lo stesso numero di thread e lo stesso budget di memoria. Misura separatamente prompt nuovi e prompt riusati. `MODEL_PROFILE=detail` aggiunge i tempi delle fasi di decode su stderr. [Protocollo e profiler](../../../runtime/native.c), [driver del benchmark](../../../src/eval/bench.c)

I 68,7 ms per token di Inkling risalgono a un decode su M4 dopo un prompt di 26 token, con 127 token generati e `MODEL_DRAFT=0 MODEL_MEMORY=8`. Circa 49,3 ms erano nelle fasi del pool e 19,4 ms tra le fasi. I 2,56 GB di pesi letti per token e i tempi seriali descrivono quella prova. Lo stesso profilo sulla build reale corrente resta da misurare. [Misure di Inkling](../../measurements/evidence.md)
