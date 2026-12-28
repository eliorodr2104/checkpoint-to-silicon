# CLI del compilatore e chat

[English](../../en/interfaces/cli-and-chat.md) · **Italiano** · [Español VE](../../es-VE/interfaces/cli-and-chat.md)

`build/c2si` legge il checkpoint e produce un eseguibile. L’eseguibile riceve ID di token. Il client Python converte il testo in ID e riconverte l’output in testo. [CLI del compilatore](../../../src/main.c) · [Ingresso del runtime](../../../runtime/native.c) · [Client di chat](../../../frontend/chat/run.py)

## Chat da terminale

Con l’ambiente Python della chat attivo, esegui una volta `make install-cli` nella repo C2Si. Compila l’interfaccia ncurses e installa il comando `c2si` in `~/.local/bin`. Poi, dalla cartella di qualsiasi progetto, esegui

```sh
c2si
```

La chat si apre con il primo modello rilevato. Scrivi nel riquadro in basso, che cresce con il testo. La riga sopra mostra il modello, cosa sta facendo, la velocità, la memoria in uso e il contesto. `/status` spiega ogni numero e aggiunge il tempo fino al primo token, i token del prompt riusati, la cache degli esperti e la cache KV. Apri il selettore con Tab o `/model`. Scegli con ↑/↓ e premi Invio. Il cambio di modello apre una nuova sessione.

Apri Settings con Ctrl-S o `/settings`. Usa `/effort`, `/ram`, `/context` o `/output` per accedere direttamente a una voce. Per esempio, `/ram 4` imposta un budget di 4 GiB per il runtime e `/context 8192` richiede un limite di 8.192 token. Puoi arrivare fino al limite nativo del modello. La memoria residente misurata dal sistema operativo può differire dal budget del runtime. Le impostazioni valgono per la sessione e si applicano tra un turno e l’altro, mantenendo la cronologia e il testo in bozza. Il limite di contesto comprende prompt e risposta. Se la cronologia occupa già la finestra richiesta, la chat spiega il problema e conserva il limite corrente.

Il budget RAM parte da metà della memoria del Mac, e mai da meno dei pesi più 1 GiB. Un modello con un file `.experts` ne riceve di più, perché ogni esperto che resta in RAM è una lettura in meno dall’SSD a ogni token: tutta la memoria tranne 7 GiB, fino a quanto occupano tutti i suoi esperti. Se all’avvio della chat sono in uso più di 6 GiB, lascia quelli e 1 GiB in più, perché sotto pressione di memoria il runtime deve rinunciare a degli esperti. Per Qwen4 sono 9 GiB su un Mac da 16 GiB, o 8 GiB se ne sono in uso più di 6, 17 GiB su 24 GiB e 19 GiB su 32 GiB. `MODEL_MEMORY` o `QWEN_MEMORY` nella shell hanno la precedenza, e `/ram` lo cambia nella sessione.

Apri `/experiments` o premi Tab da Settings. Ogni voce spiega cosa offre il decoder selezionato. Usa ↑/↓ e Invio per cambiare impostazione tra un turno e l’altro. La conversazione viene conservata. Quando apri un’impostazione, la scelta evidenziata è descritta sotto l’elenco. Le funzioni che il decoder non ha sono nominate sotto «Not in this build».

- **KV cache** seleziona la cache compatta in RAM (`kv5`) oppure una cache calda in RAM con i gruppi freddi su disco (`disk5`). La cache calda arriva a 1 GiB. Quando la KV dell’intero contesto può superare quel limite o il budget RAM, la chat imposta `MODEL_KV_SPILL_RAM` a tre quarti di ciò che pesi, buffer di lavoro e 1 GiB di esperti lasciano nel budget. Su un decoder che supporta lo spill compatto su disco, `disk5` è il default se la chat si riprende solo da disco o se il contesto non entra in RAM. Gli altri decoder partono con `kv5`. Scegli qui un altro formato, passa `--no-kv-spill` o imposta `MODEL_KV` nella shell per tenere la KV in RAM. Impostare `MODEL_DRAFT` non cambia questa scelta. Con un drafter esterno (`MODEL_MTP_DIR`) la chat parte con `kv0`, l’unico formato con cui può verificare. **QSA index** controlla l’attenzione sparsa sui pacchetti con indice. I comandi `/kv disk5` e `/qsa on` agiscono indipendentemente.
- **Draft decoding** offre **Prompt lookup** per verificare fino a due token ricavati da sequenze ripetute. Su un Qwen compatibile scegli prima **KV cache → disk5**, poi **Draft decoding → Prompt lookup**. Confrontalo con il draft spento usando gli stessi prompt e budget RAM. **DSpark** richiede i pesi di draft compatibili in locale e KV FP16 in RAM. Su un pacchetto che integra DFlash (`dflash: true`) con `disk5_dflash_replay`, la chat attiva `/draft dflash2` di default (senza `MODEL_DRAFT`/`MODEL_DFLASH=0` ed entro il limite dinamico YaRN), con fino a 7 proposte adattive (`MODEL_DRAFT=7 MODEL_DRAFT_ADAPT=1 MODEL_DFLASH_CONF=1`) e riuso allineato su disk5. Disattiva prima la lettura anticipata PLE. `/draft off` torna alla CPU senza proposte (utile su prosa libera o italiano).
- **Thread.** La chat passa `MODEL_THREADS` al runtime solo se `C2SI_CHAT_THREADS=N` è impostata o se un file di una riga `BINARY.chat-threads` (accanto all’eseguibile) contiene un numero positivo; la variabile ha la precedenza. Senza nessuno dei due il runtime usa tutti i core (o il `MODEL_THREADS` che hai esportato tu).
- **Letture degli esperti.** Un profilo locale `BINARY.chat-no-prefetch` contiene il budget RAM misurato, per esempio `3G`. Con quel budget, disk5 ed esperimenti spenti la chat disattiva le letture anticipate. Una scelta esplicita di `MODEL_PREFETCH` ha la precedenza. Cambiare `/ram` ricalcola il profilo.
- **Expert borrowing** permette a Inkling di usare la memoria liberata dopo il prefill per tenere più esperti residenti. **Expert scheduler** anticipa le letture utili e tiene conto delle visite future per decidere chi mantenere in cache. **PLE read-ahead** avvia la lettura delle righe della tabella di embedding prima che il layer le richieda.

Il menu legge le capacità dell’eseguibile installato. [Gestione del contesto](../runtime/context-and-cache.md)

Con `/output 1024` imposti la lunghezza massima di ogni generazione. Ragionamento e testo visibile condividono il budget. Il valore iniziale è il minore tra 4.096 token e il contesto dell’eseguibile.

Quando la cronologia lascia poco spazio alla risposta, nei modelli compatibili la chat esclude prima dal prompt il ragionamento dei turni precedenti, poi i turni completi più vecchi. Cerca di lasciare disponibile il minore tra il limite di output e un quarto della finestra attiva. Se il turno corrente occupa più spazio, può usare i token rimasti. La domanda corrente, le chiamate ai tool e i relativi risultati restano insieme. Il terminale conserva la conversazione completa e ti avvisa quando parte della cronologia esce dal contesto del modello. Questa operazione non richiede un’altra inferenza. Le istruzioni del progetto, le skill e i risultati dei tool vengono accorciati per entrare in una finestra piccola. Un file tagliato indica da quale riga continuare la lettura.

Al limite di una generazione, la chat può proseguire automaticamente la stessa risposta usando gli stessi token della parte già generata. Il testo scorre in un’unica risposta e i tempi vengono sommati. Se il prefisso non entra più nel contesto, la chat può usare un estratto della domanda e la parte finale della risposta effettiva, con un avviso. Una chiamata a uno strumento già iniziata richiede il prefisso esatto. La chat esegue solo chiamate complete e convalidate, e ogni scrittura richiede ancora la tua approvazione.

La chat si ferma al token di fine, in assenza di progressi o quando esaurisce il budget di continuazione. Il massimo cumulativo di token aggiuntivi per turno è la dimensione della finestra attiva. Se il modello emette solo ragionamento, la chat continua sul prefisso esatto mentre avanza. In questa fase il budget aggiuntivo è pari a `/output`, con un minimo di 256 e un massimo di 4.096 token. Dopo due minuti senza nuovo testo visibile in questa fase non avvia altre richieste. Una richiesta già avviata può finire. Esc o Ctrl-C interrompono una risposta. La chat conserva il testo già scritto, la conversazione e la sessione. Il decoder riparte con la richiesta successiva, che quindi richiede più tempo. A riposo Ctrl-C cancella la bozza, che Ctrl-Y recupera, ed esce quando non ce n’è una. Dopo una risposta incompleta puoi scrivere «continua». Se si ferma durante il ragionamento, aumenta `/output` o riduci `/effort`, poi reinvia la domanda.

Digita `/` e le prime lettere del comando per filtrare l’elenco. Usa ↑/↓ per selezionare, Tab per completare, Invio per eseguire ed Esc per chiudere. Ctrl-G o `/help` mostra le scorciatoie e il percorso del progetto. `/new` inizia un’altra conversazione sul modello già caricato e conserva le impostazioni. `/compact` chiede al modello un riassunto e continua da lì, se è più corto della conversazione. PgUp e PgDn scorrono la cronologia o l’anteprima di un tool.

I tool operano nella cartella da cui hai lanciato il comando. Qwen4 e Inkling possono elencare una directory, leggere righe e proporre una modifica a un file. Quando compare il diff, premi `y` per approvare la scrittura o `n` per rifiutarla.

Nel turno Assistant compare `Thinking…` mentre il modello emette ragionamento. Ctrl-T o `/think` lo mostra o lo nasconde durante la generazione e a turno concluso. Il ragionamento appare nello stesso turno, in grigio sui terminali a 256 colori e in stile attenuato sugli altri. Per chiedere a Inkling un maggiore sforzo di ragionamento, usa `/effort low`.

Il contatore mostra i token usati e il limite in uso, o la percentuale su uno schermo stretto. Tra i token usati rientrano quelli del prompt effettivo, compresi la cronologia e i messaggi dei tool, e quelli generati nella richiesta corrente. Appare quando il backend comunica il limite.

A fine turno la cronologia può mostrare `Prefill` e `Decode` con il numero di token e la velocità. Il prefill conta i token di input effettivamente elaborati, escludendo il prefisso riusato. Il decode conta i token generati dopo il primo e comprende il token di stop se il runtime lo emette. La velocità appare quando la fase ha un tempo misurato e ha elaborato token. Se un turno usa più richieste native per chiamare i tool, la chat somma i token e i tempi nativi di ogni fase prima di calcolare le velocità. `Reused` conta i token del prompt già presenti in una cache e `First token` è l’attesa dopo l’invio del prompt. I tempi di esecuzione dei tool e di attesa della conferma restano fuori da queste misure. [Fasi di esecuzione del runtime](../runtime/decode-and-prefill.md)

Il selettore cerca in `data/builds/` e `build/` della repo C2Si. Per elencare i modelli in un’altra cartella fidata senza caricare i pesi, esegui

```sh
c2si chat --models-dir "/path/to/models" --list
```

## Compilare un checkpoint

Esegui l’esempio dalla radice del repository quando il compilatore, il checkpoint e i corpora sono disponibili.

```sh
MODEL_DIR=data/models/qwen2.5-0.5b-instruct
build/c2si inspect "$MODEL_DIR"
build/c2si compile "$MODEL_DIR" -o build/qwen --target host --reduction 70 --corpora data/corpora
build/qwen info
```

Usa `build/c2si inspect "$MODEL_DIR" --metadata-only` per controllare gli header safetensors e, nei checkpoint suddivisi, l’indice dei pesi. Il comando individua shard mancanti, header malformati e file troncati anche prima che sia disponibile una ricetta. Il risultato riguarda lo schema del checkpoint. Forward e lowering restano da verificare.

Se il checkpoint fornisce il tokenizer in una directory separata, indica quella directory. Ad esempio, `build/c2si tokenize "$MODEL_DIR/tokenizer-compat" --ordinary < input.txt` legge il `tokenizer.json` locale e tratta le stringhe dei token aggiunti come testo ordinario. L’export del tokenizer definisce gli ID di controllo dichiarati. Verifica a parte la codifica chat del fornitore.

Per un prompt già formattato usa `build/c2si tokenize TOKENIZER_DIR --segments segments.json`. Il file contiene un array di oggetti con una stringa `text` e un booleano `control`. Usa `true` per i delimitatori fidati e `false` per il contenuto dell’utente. Il tokenizer codifica ogni segmento separatamente e concatena gli ID.

Il comando accetta anche `--segments -` per leggere il JSON da stdin. Puoi passare direttamente il file `OUTPUT.tokenizer.json` salvato con il binario.

- `inspect` mostra la composizione riconosciuta. `tokenize` trasforma il testo in `COUNT ID ...`. Il comando `score` del compilatore valuta quegli ID con il riferimento C originale.
- `compile` cerca un candidato che rispetti la qualità richiesta per i modelli densi compatibili. Per MoE, specifica `--budget` o `--reduction`, oppure un piano di larghezze con `--bits FILE`. `--quality` imposta l’aumento di perplexity consentito. `--target host` misura su questo Mac le opzioni del runtime applicabili. Un profilo noto o salvato fornisce le impostazioni del target senza quella fase di tuning.
- `--memory GIB` assegna il budget a compilazione e valutazione nativa. `--cache DIR` riusa segmenti di calibrazione compatibili. `--sensitivity FILE` conserva le misure di sensibilità. Puoi usare gli stadi `bits`, `quantize`, `lower` e `link` separatamente. `--keep-build DIR` conserva `schedule.h`, `forward.h`, `weights.bin` e l’eventuale payload degli esperti per rifare il link. `gate` valuta un eseguibile esistente. `link` usa il piano e i pesi salvati per ricompilare il solo runtime.
- Usa `build/c2si link schedule.h weights.bin OUTPUT --target m4` per ripristinare il target CPU di una build M4 conservata. `link` accetta gli stessi target e profili JSON di `compile`. `--target host` identifica questo Mac e usa le impostazioni di tuning già salvate nello schedule. La forma con tre argomenti usa `-mcpu=native`.
- Per generare un nuovo schedule da una calibrazione già eseguita, usa `lower --bits FILE --cache DIR --cache-only on --reconstruct off`. Servono record compatibili per tutti i segmenti. Se un record manca o è danneggiato, il lowering si ferma prima di ricalibrare il segmento.
- Per proporre bit diversi per le proiezioni degli esperti da una tabella di sensibilità esistente, usa `bits --domain-alloc candidates --projection-candidates on --sensitivity FILE --require-pooled on`. Il compilatore controlla la tabella prima di eseguire il modello per la sensibilità. Può recuperare dalle righe di calibrazione gli errori mancanti per dominio. Il JSON contiene i piani da provare sui pannelli di ricerca.
- Con `--verification sample` il compilatore valuta una riga riservata per dominio sia in prefill sia in decode. Il report distingue il campione dal confronto nativo/C sulle righe di ricerca. La modalità a campione conserva il binario anche quando un dominio supera il limite e lascia `passed_quality_gate` a false. Il default `--verification full` esegue il gate completo.
- Usa `--verification search` per confrontare il binario nativo e il riferimento C quantizzato sulle sole righe di ricerca. Il compilatore salta sia il riferimento sia la valutazione nativa sui pannelli riservati. Il report registra l’accordo tra nativo e C e lascia il gate completo in sospeso.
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

Prima di tokenizzare, compilare o usare la chat con un checkpoint Qwen4-35B-A3B scaricato, prepara il codec locale.

```sh
python3 tools/stage_qwen4_tokenizer.py "$MODEL_DIR"
```

Lo script verifica gli asset della revisione `e45bb9529f2e6c3f4c2c91984926a3e1619f296d`. Controlla i 248.044 ranghi ordinari in byte, completa i 276 ID di controllo e crea `c2si-tokenizer/` e `tokenizer-source.json`. La dichiarazione esprime la politica di testo ordinario per i corpora. Le esecuzioni successive verificano e riusano gli stessi file. Lo script lascia intatti gli originali e usa solo dati locali. La chat nativa gestisce messaggi di testo e il livello di ragionamento.

Per la chat testuale Qwen4 il client riconosce `c2si_chat_protocol: qwen4-text-v1` oppure la classe `Qwen4Tokenizer` nel file di configurazione del tokenizer. I testi di sistema, sviluppatore, utente e assistente restano separati dai delimitatori del protocollo. Le modalità sono `--effort off|low|high|xhigh`, con `high` come valore predefinito. `--raw` codifica testo ordinario. La compilazione con un `tokenizer-source.json` esplicito conserva i file di configurazione del modello e della generazione accanto al binario. Passa la cartella a `--model` e conserva il report per la verifica degli hash.

Indica la directory del checkpoint con `--model`. Il client cerca in quella directory i file del tokenizer senza prefisso. I file affiancati dal compilatore all’eseguibile hanno invece il nome del binario come prefisso.

Il client usa il tokenizer e il template di chat del checkpoint, mostra il testo man mano che arriva e mantiene un processo nativo per i turni greedy. Con il campionamento avvia un processo `generate` per turno. Usa `--prompt` per una risposta singola o `--max-tokens` per limitarla.

Una riga vuota o Ctrl-D chiude il client. `/reset` svuota la conversazione. Per scegliere il modello, scorrere i turni e usare i tool di progetto, apri la chat ncurses descritta sopra. [Opzioni del client](../../../frontend/chat/run.py) · [Interfacce](../../../frontend/README.md) · [Dipendenze](../../../tools/requirements.txt)

## Seguire una frase dal terminale all’eseguibile

1. **Da messaggi a ID.** In `main`, la funzione interna `reply` applica il template del checkpoint, poi chiama il tokenizer con `add_special_tokens=False`: il template ha già scritto i marcatori di ruolo. Controlla che il prompt sia non vuoto, che gli ID rientrino nel vocabolario e che resti spazio nella finestra. Per questo lo stesso testo con un template diverso può produrre una richiesta numericamente diversa. [Preparazione della richiesta](../../../frontend/chat/run.py#L157)
2. **Da ID a predizioni.** `Engine.request` invia il numero di ID e gli ID stessi. Per il greedy tiene aperto `serve`. Per il campionamento avvia `generate` con i parametri della richiesta. Nel nativo `run_tokens` distingue il prompt da una continuazione imposta, decide il riuso e chiama prefill e decode. [Invio al processo](../../../frontend/chat/run.py#L41) · [Ingresso nel runtime](../../../runtime/native.c#L4003)
3. **Da predizioni a testo.** `Engine.stream` consuma una riga `TOKEN` per volta, attende il completamento delle sequenze UTF-8 e interpreta i marcatori di ragionamento e risposta. La riga `METRICS` chiude la richiesta greedy. Il client reinserisce nella cronologia la risposta visibile: il successivo prompt viene ricostruito dal template. [Lettura della risposta](../../../frontend/chat/run.py#L63) · [Perché il prefisso può essere riutilizzato](../runtime/context-and-cache.md)

---

[Indice](../README.md) · [Prima · Modelli supportati](../support/matrix.md) · [Dopo · Roadmap](../roadmap/README.md)

Se manca una risposta visibile, il client indica se il modello ha esaurito il budget di token o ha emesso un token di fine. La cronologia interattiva conserva i turni completati. Il ragionamento viene mostrato sul terminale tramite stderr. Per includerlo quando reindirizzi stderr usa `--show-reasoning`.
