# Qwen4 su M4 · Accorpamento delle letture quasi simultanee

18 dicembre 2026. Seguito della [prova di attesa su più esperti](qwen4-expert-any-m4.md).
Il [registro](qwen4-expert-coalesce-m4.json) conserva i digest di input, output e pesi,
i parametri della chat e le misure di ogni richiesta.

## Ipotesi

Il coordinatore esegue subito gli esperti residenti. Con `MODEL_EXPERT_READY=2` può poi
ripartire al completamento di qualunque lettura utile. Questo riduce il blocco sul primo
slot, ma frammenta il lavoro. Ogni gruppo non vuoto esegue una fase gate/up e una down.
Si può evitare un avvio se due completamenti ravvicinati alimentano lo stesso gruppo.

La variante `MODEL_EXPERT_COALESCE_US` aggiunge una finestra di attesa attiva dopo
la scansione degli slot in sospeso. Si apre solo quando è pronto un singolo esperto
con una riga di lavoro ed esistono altre letture in corso nello stesso gruppo. Il
coordinatore legge i flag atomici fuori dal mutex, così il lettore può completare la
scrittura. La finestra termina alla prima scansione che trova altri esperti o quando
scade il budget. Il tempo effettivo può superare il limite se il thread viene sospeso.
L'addizione finale dei contributi segue ancora l'ordine degli ID.

La metrica `merged` conta le finestre in cui arriva almeno un altro esperto. Una
finestra riuscita non garantisce di aver evitato un intero avvio. Per questo il
runtime conta anche i gruppi non vuoti, inclusi quelli residenti e finali. La metrica
precedente `expert_ready_batches` conta solo i gruppi avviati con altre letture pendenti.
`coalesce_ms` è già incluso in `wait_ms`. Parte dell'attesa si sovrappone alle letture.

## Metodo

Un solo link CPU temporaneo di Qwen4 con gli stessi pesi del pacchetto della TUI.
Tutte le configurazioni usano disk5 a 3 GiB, prefill NEON, decode CPU, prefisso
allineato automatico, testa Q4 compatta, QSA e prefetch spenti, senza drafter.
I quattro bracci usano rispettivamente le coppie di valori di `MODEL_EXPERT_READY`
e `MODEL_EXPERT_COALESCE_US` (1, 0), (2, 0), (2, 4), (2, 12). Il secondo giro
inverte l'ordine delle configurazioni. Il riferimento TUI usa le impostazioni
della chat sullo stesso eseguibile sperimentale.

Ogni processo `serve` riceve nello stesso ordine i quattro prompt con strumenti
della prova precedente. Si generano 24 ID per ciascuna richiesta. I prompt hanno
799, 800, 796 e 799 ID. Il primo salva il prefisso e gli altri tre riusano 768 ID.
Il tempo di risposta va dall'invio degli ID alla ricezione delle metriche.
Le medie del decode escludono il primo token e usano 184 passi per configurazione.

## Risultati e decisione

| Scheduler | Gruppi per token | Attesa decode ms/token | Decode ms/token | Primo token iniziale s | Primo token sui riusi s | Risposta media s |
|---|---:|---:|---:|---:|---:|---:|
| TUI, modalità 1 | 203,22 | 126,42 | 172,04 | 10,906 | 1,602 | 7,885 |
| Modalità 2 | 295,47 | 125,77 | 172,27 | 11,102 | 1,595 | 7,933 |
| Modalità 2 con 4 µs | 294,64 | 124,64 | 172,34 | 11,920 | 1,594 | 8,139 |
| Modalità 2 con 12 µs | 293,15 | 121,92 | 175,59 | 11,489 | 1,631 | 8,134 |

Il tempo per token della modalità 2 con finestra varia del +0,04% a 4 µs e del +1,93%
a 12 µs rispetto alla stessa modalità senza attesa aggiuntiva. Nei due giri separati
si passa da 173,00 a 173,11 e 177,10 ms/token, poi da 171,55 a 171,56 e 174,08.
Il carico a un minuto è variato fra 6,00 e 8,80. Ci sono solo due primi avvii per
configurazione. Non attribuiamo le differenze del primo token alla sola finestra.

| Finestra | Accorpamenti in decode | Quota | Tempo di polling per token | Gruppi in meno su 184 token | Accorpamenti in prefill |
|---|---:|---:|---:|---:|---:|
| 4 µs | 173 / 41.281 | 0,42% | 0,91 ms | 153 su 54.367 | 96 / 9.545 |
| 12 µs | 388 / 41.064 | 0,94% | 2,71 ms | 428 su 54.367 | 320 / 9.065 |

Le finestre riducono i gruppi di decode dello 0,28% e dello 0,79%. Le letture logiche
sono identiche in tutti i bracci, 58.240.237.568 byte nel prefill e 74.733.486.080
nel decode per braccio. L'attesa attiva occupa il coordinatore e non ha prodotto
un miglioramento del tempo per token. La finestra rimane disattivata. Il modello
installato nella TUI mantiene `MODEL_EXPERT_READY=1` e disk5.

Le 32 richieste hanno prodotto 768 token complessivi, con identici digest per i
quattro input rispetto alla replica della prova precedente. Nessuna richiesta ha
segnalato pressione di memoria. Il picco RSS massimo rilevato è 3.045 MiB.

## Costo delle fasi di calcolo

Prova separata con `MODEL_PROFILE=kernels` sui primi 144 ID del prompt di codice,
24 uscite, una richiesta per braccio. Il profilo somma il tempo a parete di tutte
le precisioni per `expert_gate_up` ed `expert_down` nei 23 passi di decode.
Questi tempi includono il lavoro sulle matrici. Il profilo non isola il solo costo
di avvio. Le uscite coincidono fra i quattro bracci.

| Scheduler | Gruppi totali | Gate/up ms/token | Down ms/token | Totale ms/token |
|---|---:|---:|---:|---:|
| TUI | 4.443 | 9,44 | 3,29 | 12,73 |
| Modalità 2 | 5.709 | 9,60 | 3,36 | 12,96 |
| Modalità 2 con 4 µs | 5.694 | 10,55 | 3,72 | 14,27 |
| Modalità 2 con 12 µs | 5.667 | 9,86 | 3,33 | 13,19 |

In questa prova passare dalla modalità 2 alla finestra da 12 µs evita 42 gruppi
su 5.709. Restano da eseguire le stesse proiezioni. A fronte di 46,79 ms di polling
sulla risposta, le due fasi di calcolo non mostrano un risparmio misurabile.

## Controlli

Superati `runtime-check`, `test_expert_io`, `test_expert_unpack`, `test_metal_groups`
e 43 test della sessione chat. Il controllo Metal usa un simulatore delle chiamate.
I test degli esperti coprono la raccolta fuori ordine, il mantenimento degli slot
pendenti, la scadenza, i gruppi già pronti, gli esperti con più righe e il confronto
dei risultati con i pesi residenti.

Con QSA spenta e accesa ho confrontato il modello installato senza riuso e il link
temporaneo in modalità 2 con 12 µs, prefisso automatico e 3 MiB di cache calda disk5.
Su due richieste da 144 e 148 ID con sei uscite ciascuna il candidato riusa prima zero
e poi 128 posizioni. Le uscite e i file dei logits FP32 di fine prompt coincidono
byte per byte in entrambi i confronti (1.986.576 byte per file). Il runtime ha
rifiutato correttamente una finestra positiva con la modalità 1 e un limite di 33 µs.
Nessuna misura di energia o di prestazioni a 6 e 8 GiB in questa prova.
