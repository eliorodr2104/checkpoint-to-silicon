# Checkpoint to Silicon — C2Si

[English](../en/README.md) · **Italiano** · [Español VE](../es-VE/README.md)

*“See to see”* · Edizione italiana

Su un Mac con memoria unificata, la CPU può competere nella generazione dei token tenendo sotto controllo dimensioni, errore di previsione ed energia? C2Si legge configurazione e tensori del checkpoint, adatta la precisione al modello e genera un piano di esecuzione nativo con pesi impacchettati. Su un modello denso i pesi principali sono inclusi nell’eseguibile. Un modello a esperti aggiunge un file che il runtime legge a richiesta. [Inizia dalla tesi](thesis/README.md)

## Come leggere il manuale

**Prima lettura?** Comincia dalla [tesi](thesis/README.md). Mette in relazione il costo di compilazione con il vantaggio durante l’uso e mostra in quali esperimenti quel vantaggio viene meno. Poi [segui il layer 8 di Inkling](thesis/inkling.md) da una coppia di numeri nel file generato alla lettura di un esperto sul Mac.

| Parte | Domanda | Capitoli in ordine di lettura |
|---|---|---|
| I. Rappresentare il modello | Quali decisioni si possono prendere prima che arrivi un prompt? | [Dal checkpoint al binario](compiler/pipeline.md) → [Adattare una matrice](compiler/weights/mixed-precision.md) → [Assegnare bit agli esperti](compiler/weights/experts.md) → [Condividere o sostituire una matrice](compiler/weights/matrix-reuse.md) |
| II. Eseguire una richiesta | Dove vanno il tempo e la memoria quando arriva un token? | [Prefill e decode](runtime/decode-and-prefill.md) → [Contesto, KV e riuso del prefisso](runtime/context-and-cache.md) → [Unità di esecuzione](hardware/execution-units.md) → [Assembly e C](hardware/assembly-and-c.md) → [Memoria ed energia](hardware/memory-and-energy.md) |
| III. Mettere alla prova la tesi | Quali confronti consentono davvero di sostenerla? | [Protocollo](measurements/protocol.md) → [Risultati e confronto con Ollama](measurements/results.md) → [Decisioni di ricerca](research/README.md) |
| IV. Usare o estendere C2Si | Quali composizioni e interfacce sono disponibili? | [Modelli e tecnologie supportati](support/matrix.md) → [CLI e chat](interfaces/cli-and-chat.md) → [Roadmap con le relative prove](roadmap/README.md) |

## Provare il compilatore locale

La repo si chiama `checkpoint-to-silicon`. Il comando del compilatore è `build/c2si`. Gli script esistenti possono usare `build/modelc`. Dalla radice del progetto, su Apple Silicon con la toolchain Apple installata, puoi ispezionare un checkpoint locale così:

```sh
make -j1
build/c2si inspect data/models/qwen2.5-0.5b-instruct
```

Per questa compilazione densa, prepara il checkpoint e i corpora EN/IT nei percorsi dell’esempio. Il client di chat richiede le dipendenze in [requirements](../../tools/requirements.txt).

```sh
build/c2si compile data/models/qwen2.5-0.5b-instruct -o build/qwen \
  --target host --reduction 70 --corpora data/corpora
build/qwen info
python3 frontend/chat/run.py --binary build/qwen --model data/models/qwen2.5-0.5b-instruct --chat --metrics
```

## Cosa mostrano le misure

Nel confronto su M4 con Qwen 0.5B, la CPU è risultata più veloce in decode e la GPU in prefill a 512 token di prompt. Le build Qwen dense hanno superato le verifiche di qualità native EN/IT. Per Qwen3-30B-A3B e Inkling i risultati sono parziali e seguono protocolli diversi. [Risultati e condizioni](measurements/results.md)

Su un prompt italiano di 29 token, Inkling ha generato gli stessi 32 token con limiti di RAM totale di 4, 6 e 8 GiB. Le prove mostrano quanto incidono i pesi degli esperti che restano in RAM e quante letture si possono evitare regolando il prefetch. [Velocità di Inkling e letture degli esperti](measurements/inkling-runtime.md)

## Struttura e test

Il compilatore è in `src/`. L’adattamento dei pesi è in `src/quant/` e `src/analysis/`. I piani generati chiamano i kernel di `runtime/`. Il client chat è in `frontend/chat/`. `tests/` contiene i controlli di parità e integrazione, `tools/` prepara e valuta i dati, `bench/` isola i singoli kernel. `make runtime-check` verifica la sintassi del runtime. `make test` e `make features` richiedono i rispettivi checkpoint e fixture locali. [Mappa dei sorgenti](compiler/pipeline.md) · [Requisiti per build e test](../../README.md#tests)
