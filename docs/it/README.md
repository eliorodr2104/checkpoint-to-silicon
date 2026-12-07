# Checkpoint to Silicon — C2Si

[English](../en/README.md) · **Italiano** · [Español VE](../es-VE/README.md)

*“See to see”* · Edizione italiana

Su un Mac con memoria unificata, la CPU può competere nella generazione dei token tenendo sotto controllo dimensioni, errore di previsione ed energia? C2Si legge configurazione e tensori del checkpoint, adatta la precisione al modello e genera un piano di esecuzione nativo con pesi impacchettati. Su un modello denso i pesi principali sono inclusi nell’eseguibile. Un modello a esperti aggiunge un file che il runtime legge a richiesta. [Inizia dalla tesi](thesis/README.md)

## Percorsi di lettura

- [Argomento e prove](thesis/README.md)
- [Come funziona la compilazione](compiler/pipeline.md)
- [Precisione mista e file dei pesi](compiler/weights/mixed-precision.md)
- [Esperti ternari e potatura](compiler/weights/experts.md)
- [Prefill, decode e verifica delle proposte](runtime/decode-and-prefill.md)
- [Contesto, KV e riuso del prefisso](runtime/context-and-cache.md)
- [Unità di esecuzione e criteri di scelta](hardware/execution-units.md)
- [Istruzioni assembly e funzioni C](hardware/assembly-and-c.md)
- [RAM, disco ed energia](hardware/memory-and-energy.md)
- [Modelli e tecnologie supportati](support/matrix.md)
- [CLI, protocollo dei token e chat](interfaces/cli-and-chat.md)
- [Come misuriamo](measurements/protocol.md)
- [Risultati misurati e confronto con Ollama](measurements/results.md)
- [Domande e risultati della ricerca](research/README.md)
- [Roadmap e lavoro concluso](roadmap/README.md)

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

## Struttura e test

Il compilatore è in `src/`. L’adattamento dei pesi è in `src/quant/` e `src/analysis/`. I piani generati chiamano i kernel di `runtime/`. Il client chat è in `frontend/chat/`. `tests/` contiene i controlli di parità e integrazione, `tools/` prepara e valuta i dati, `bench/` isola i singoli kernel. `make runtime-check` verifica la sintassi del runtime. `make test` e `make features` richiedono i rispettivi checkpoint e fixture locali. [Mappa dei sorgenti](compiler/pipeline.md) · [Requisiti per build e test](../../README.md#tests)
