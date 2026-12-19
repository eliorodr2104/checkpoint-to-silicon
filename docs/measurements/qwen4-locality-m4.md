# Qwen4 su M4 · Riuso in chat e disposizione fisica degli esperti

18 dicembre 2026. Seguito della [prima prova di località](qwen4-turn-cache-m4.md). Il [registro delle misure](qwen4-locality-m4.json) contiene gli hash dei pacchetti, degli input e degli output, gli slot effettivi e i tempi di ogni richiesta. Le modifiche riguardano il compilatore e i prossimi link. Il modello installato sul Mac conserva disk5 e il profilo precedente.

## Riuso del prefisso

La chat usa `MODEL_REUSE=aligned` con i nuovi binari che indicano `disk5_aligned_replay`, disk5 e draft spenti. Un solo checkpoint mantiene lo stato necessario a ripartire. Un prompt breve identico può riutilizzare tutto il prefill. Per un'estensione si riparte solo da un blocco completo. Il test di integrazione controlla che un'estensione da 126 a 144 ID riparta da zero e che due input con i primi 1.024 ID uguali riusino il blocco con gli stessi ID di uscita del controllo. La prova impone 3 MiB di cache calda e include modifiche della cronologia e riavvio a freddo. Il timeout del solo test lungo è stato portato da 60 a 180 secondi dopo una scadenza nel controllo a freddo durante il link.

Per ottenere un beneficio anche sotto i 1.024 ID con un nuovo messaggio si può provare `MODEL_REUSE=turn`. Questa modalità può cambiare gli arrotondamenti e il punto di quantizzazione delle chiavi. Il confronto usa `open_chat` con gli strumenti, 3 GiB, quattro ID di uscita nel primo turno e dodici nel secondo. Il secondo input contiene una risposta di riferimento fissata prima delle prove. L'ordine delle due modalità si inverte sul secondo dialogo.

| Secondo turno | ID riusati | Prefill completo, primo token | Riuso parziale, primo token |
|---|---:|---:|---:|
| Somma, poi aggiunta di 8 | 799 su 820 | 9,446 s | 1,241 s |
| Funzione Python, poi test | 798 su 826 | 9,420 s | 1,846 s |
| Capitale, poi altro paese | 795 su 817 | 9,274 s | 1,211 s |

La media passa da 9,380 a 1,433 s (−84,7%). I 36 ID del secondo turno coincidono con il controllo. Dopo il primo token il decode richiede 190,74 contro 194,43 ms/token. Queste estensioni brevi sono fuori dal caso di riuso della modalità prudente. Tre esempi non dimostrano equivalenza numerica generale.

## Link e controllo degli esperti

Il profilo deriva dalle righe 1, 33, 65 e 97 di calibration.ids. Le catture con `MODEL_BENCH_ROUTES` usano 144 ID e 128 di prefill, a 6 GiB con sei thread e `MODEL_DECAY=0`. La versione con drafter riusa il profilo di residenza e vocabolario della campagna precedente, che include anche la riga 129. La disposizione fisica è identica nelle due versioni riordinate.

Il linker verifica il digest del profilo e la corrispondenza con frequenze e formati. Riordina solo lo snapshot privato della collezione già ordinata per frequenza. Legge una fascia di otto ranghi alla volta e aggiorna gli offset e il record di identità del file. Il test indipendente ha confrontato tutte le parti utili dei 10.240 esperti contro il lower originale, incluse le matrici ternarie. 10.203 esperti si trovano a un nuovo offset. Il file misura 14.775.812.096 byte con il padding. Il payload centrale dei due link CPU ha lo stesso SHA-256. I due file degli esperti riordinati, con e senza drafter, hanno lo stesso SHA-256.

```sh
python3 -B tools/draft_routes.py --expert-order "$ORDER" "$LOWER" \
  "$IDS1" "$TRACE1" "$IDS33" "$TRACE33" "$IDS65" "$TRACE65" "$IDS97" "$TRACE97"
# Aggiungere al link-staged normale con ORDER assoluto
# --expert-order "$(shasum -a 256 "$ORDER" | cut -d' ' -f1):$ORDER"
python3 -B tests/check_expert_repack.py "$LOWER" "$ORDER" "$PACKAGE"
python3 -B tests/check_turn_cache.py "$PACKAGE/model" "$CODE_IDS" --memory 3G
```

## Misure

Tutte le sessioni usano CPU NEON, disk5, QSA e prefetch disattivati. Dopo il riscaldamento con otto ID e due uscite, ogni processo riceve due richieste da 48 ID e 20 uscite. I testi vengono da `tools/route_study/prompts.py`. Il primo giro usa codice e ragionamento (10, 20). Il secondo usa matematica e italiano (15, 5) e inverte l'ordine dei budget e delle configurazioni. Sono confronti appaiati per testo. I due giri coprono testi diversi. Non misurano la variabilità statistica sullo stesso input.

Il tempo di decode aggregato divide la somma dei millisecondi per le uscite effettive dopo il primo token. I GB indicano le richieste logiche di lettura degli esperti in decode. Il tempo al primo token è misurato dal client con il processo già avviato. Sono escluse le prove di correttezza eseguite durante il link. Non sono stati misurati i joule né il traffico fisico dell'SSD.

### Layout e slot

Ogni cella indica i millisecondi per token dopo il primo e, tra parentesi, il tempo medio al primo token in secondi. I quattro testi per configurazione producono gli stessi ID del rispettivo controllo.

| Budget | Originale | Riordinato | Riordinato e letture abbinate | Riordinato e slot automatici |
|---|---:|---:|---:|---:|
| 3 GiB | 132,52 (1,806) | 136,08 (1,921) | 139,15 (1,878) | 129,76 (1,968) |
| 6 GiB | 58,49 (1,585) | 58,00 (1,658) | 58,20 (1,626) | 55,48 (1,798) |
| 8 GiB | 56,16 (1,547) | 51,27 (1,453) | 46,23 (1,370) | 49,95 (1,425) |

Con `MODEL_SLOTS=auto`, se il budget degli esperti copre al massimo un terzo del file, il runtime lo dedica agli slot sostituibili. Un conteggio esplicito o una taratura di compilazione hanno precedenza. La soglia è un'ipotesi derivata dalla campagna precedente. Resta sperimentale.

| Budget | Slot originali → automatici | Letture originali → automatiche, GB | Coppie con MODEL_EXPERT_PAIR=1 |
|---|---:|---:|---:|
| 3 GiB | 339 → 451 | 21,626 → 20,027 | 3.654 |
| 6 GiB | 1.907 → 2.514 | 4,336 → 3,804 | 2.295 |
| 8 GiB | 2.968 → 2.968 | 2,097 → 2,085 | 1.507 |

Le coppie comprendono prefill e decode. Le letture abbinate e gli slot automatici sono due esperimenti distinti. A 8 GiB il criterio automatico lascia intatta la configurazione del link riordinato. I 49,95 e 51,27 ms/token sono quindi due misure della stessa configurazione. Il prefill più lento a 3 e 6 GiB annulla il beneficio degli slot nelle risposte brevi. Dividendo l'aumento del tempo al primo token per il risparmio medio su ciascun token successivo, il pareggio stimato è di circa 59 e 71 token dopo il primo. Sono estrapolazioni oltre le 20 uscite misurate.

### Replica a 8 GiB

Dopo le altre prove, sugli stessi quattro testi e invertendo l'ordine del confronto per ciascuna coppia, il controllo misura 52,72 ms/token e il layout con letture abbinate 70,93 ms/token. Nel primo giro erano 56,16 e 46,23 ms/token. Restano identici gli ID di uscita, i byte logici di decode di ciascuna configurazione e le 1.507 coppie di letture. I tempi di attesa degli esperti nella versione abbinata passano solo da 8,99 a 9,01 ms/token. Non si può attribuire la variazione alle sole letture. Il registro non rileva pressione di memoria, ma non misura contesa di CPU o variazioni di frequenza. Il primo vantaggio non si è ripetuto e le letture abbinate restano spente.

### DFlash2 dopo il riordino

Confronto sullo stesso pacchetto con DFlash2 ternario integrato e testa Q4 condivisa riordinata. Entrambe le modalità propongono fino a due token. Il controllo diretto lascia il drafter inattivo, quindi include il suo peso in memoria. Tutti usano `MODEL_SLOTS=auto` e i testi 10 e 20. Si misurano millisecondi per token e, tra parentesi, GB letti per i due decode.

| Budget | Diretto | Profondità per confidenza | Adattivo con sonde CPU |
|---|---:|---:|---:|
| 3 GiB | 146,34 (11,605) | 153,53 (13,582) | 154,51 (13,288) |
| 6 GiB | 55,35 (1,593) | 59,03 (2,205) | 61,36 (2,140) |
| 8 GiB | 50,28 (0,877) | 51,59 (1,264) | 63,07 (1,447) |

Entrambe le modalità riproducono tutti gli ID dei rispettivi controlli. Con la confidenza si accettano 16, 18 e 16 proposte nei tre budget. Le verifiche aumentano le letture logiche rispettivamente del 17%, 38% e 44%. Il costo medio del decode aumenta a ogni budget. In più, a 3 GiB il link con il drafter dispone di 320 slot contro i 451 del link CPU riordinato con lo stesso criterio. DFlash resta un'opzione esplicita.
