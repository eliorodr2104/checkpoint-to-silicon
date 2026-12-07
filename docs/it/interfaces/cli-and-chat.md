# CLI del compilatore e chat

[English](../../en/interfaces/cli-and-chat.md) · **Italiano** · [Español VE](../../es-VE/interfaces/cli-and-chat.md)

`build/c2si` legge il checkpoint e produce un eseguibile. L’eseguibile riceve ID di token. Il client Python converte il testo in ID e riconverte l’output in testo. [CLI del compilatore](../../../src/main.c) · [Ingresso del runtime](../../../runtime/native.c) · [Client di chat](../../../frontend/chat/run.py)

## Compilare un checkpoint

Esegui l’esempio dalla radice del repository quando il compilatore, il checkpoint e i corpora sono disponibili.

```sh
MODEL_DIR=data/models/qwen2.5-0.5b-instruct
build/c2si inspect "$MODEL_DIR"
build/c2si compile "$MODEL_DIR" -o build/qwen --target host --reduction 70 --corpora data/corpora
build/qwen info
```

- `inspect` mostra la composizione riconosciuta. `tokenize` trasforma il testo in `COUNT ID ...`. Il comando `score` del compilatore valuta quegli ID con il riferimento C originale.
- `compile` cerca un candidato che rispetti la qualità richiesta per i modelli densi compatibili. Per MoE, specifica `--budget` o `--reduction`, oppure un piano di larghezze con `--bits FILE`. `--quality` imposta l’aumento di perplexity consentito. `--target host` misura su questo Mac le opzioni del runtime applicabili. Un profilo noto o salvato fornisce le impostazioni del target senza quella fase di tuning.
- `--memory GIB` assegna il budget a compilazione e valutazione nativa. `--cache DIR` riusa segmenti di calibrazione compatibili. `--sensitivity FILE` conserva le misure di sensibilità. Puoi usare gli stadi `bits`, `quantize`, `lower` e `link` separatamente. `--keep-build DIR` conserva `schedule.h`, `forward.h`, `weights.bin` e l’eventuale payload degli esperti per rifare il link. `gate` valuta un eseguibile esistente. `link` usa il piano e i pesi salvati per ricompilare il solo runtime.
- La build produce l’eseguibile, `OUTPUT.json` o il file indicato da `--report` e i file del tokenizer disponibili accanto al binario. MoE usa `OUTPUT.experts`. Controlla l’exit status e il report. L’eseguibile può rimanere anche quando il gate di qualità rispetto al checkpoint fallisce.

[Opzioni del compilatore](../../spec.md) · [Pipeline e output](../compiler/pipeline.md) · [Codice del report e del gate](../../../src/compile.c)

## Inviare direttamente gli ID

```sh
printf '4 11 12 13 14\n' | build/qwen generate 2
printf 'generate 2 4 11 12 13 14\n' | build/qwen serve
```

`generate MAX_TOKENS` emette righe `TOKEN ID` e termina con `METRICS` seguito da un oggetto JSON. Gli argomenti facoltativi per il campionamento sono `TEMPERATURE TOP_K TOP_P SEED`. Una richiesta a `serve` inizia con `generate MAX_TOKENS` o `bench PREFILL_TOKENS`, seguito da `COUNT ID ...`. Leggi fino alla riga delle metriche prima di inviare la richiesta successiva. `bench` esegue la continuazione fornita, mentre `score` valuta le sequenze ricevute. `logits PREFIX_TOKENS` scrive i punteggi grezzi FP32 sul vocabolario. [Codice del protocollo](../../../runtime/native.c) · [Prefill e decode](../runtime/decode-and-prefill.md)

## Chattare dal terminale

Installa le dipendenze Python elencate in `tools/requirements.txt`. L’esempio indica al client il binario compilato e i metadati del checkpoint corrispondente.

```sh
python3 frontend/chat/run.py --binary build/qwen --model "$MODEL_DIR" --chat --greedy --metrics
```

Indica la directory del checkpoint con `--model`. Il client cerca in quella directory i file del tokenizer senza prefisso. I file affiancati dal compilatore all’eseguibile hanno invece il nome del binario come prefisso.

Il client usa il tokenizer e il template di chat del checkpoint, mostra il testo man mano che arriva e mantiene un processo nativo per i turni greedy. Con il campionamento avvia un processo `generate` per turno. Usa `--prompt` per una risposta singola o `--max-tokens` per limitarla. Una riga vuota o Ctrl-D chiude il client. `/reset` svuota la conversazione. Le TUI del compilatore e della chat sono in programma. Le interfacce già disponibili sono la CLI e il client Python da terminale. [Opzioni del client](../../../frontend/chat/run.py) · [Interfacce](../../../frontend/README.md) · [Dipendenze](../../../tools/requirements.txt)
