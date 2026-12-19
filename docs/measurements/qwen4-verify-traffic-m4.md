# Qwen4 su M4 · Costo delle verifiche e impostazioni della chat

18 dicembre 2026. Seguito della [prova con DFlash e riuso disk5](qwen4-dflash-reuse-m4.md).
Il [registro](qwen4-verify-traffic-m4.json) riporta i digest dei pacchetti, gli hash delle
sequenze complete, l'ordine delle richieste, i tempi e i contatori. I GB indicano byte logici
richiesti dal runtime. La cache del sistema operativo può evitare accessi fisici all'SSD.

## Verifiche speculative

Ho confrontato il predittore `MODEL_DFLASH_AUTO=2` con due varianti successive. Il primo
tentativo confrontava i byte per token emesso con la media CPU recente. Dopo due tentativi,
se le letture superavano il riferimento del 10% senza risparmiare oltre il 10% del tempo,
lo scheduler provava una sola proposta prima di sospendere il drafter. A 6 GiB le letture
sono salite da 23,873 a 24,449 GB e gli ID accettati sono scesi da 69 a 62. A 8 GiB
il controllo non è intervenuto sul costo delle letture. Ho scartato questa variante.
È la modalità `reads` del gruppo `pilot` nel registro.

La modalità finale `MODEL_DFLASH_AUTO=3` stima il costo delle righe scartate. Prima delle
letture di ciascun layer assegna una sola volta ogni esperto non residente alla prima riga
che lo richiede. Gli esperti già necessari alla riga iniziale o al prefisso accettato non
sono spreco. Le biforcazioni parallele sono escluse dalla stima. Con almeno due prove,
se la quota stimata degli scarti supera il 10% e il vantaggio stimato di tempo per token
non supera il 10%, il modello principale esegue da solo i 16 passi successivi.
Il limite delle proposte riserva l'ultima posizione al token già calcolato dal verificatore.

| RAM | Scheduler finale | Decode ms/token | Attesa ms/token | Letture decode GB | Accettati/proposti | Tempo medio richiesta s |
|---|---|---:|---:|---:|---:|---:|
| 6 GiB | Predittivo | 91,15 | 36,24 | 24,016 | 69/93 | 8,902 |
| 6 GiB | Con controllo delle letture | 97,09 | 37,49 | 23,872 | 39/54 | 8,839 |
| 8 GiB | Predittivo | 156,24 | 9,27 | 13,665 | 70/93 | 13,665 |
| 8 GiB | Con controllo delle letture | 176,77 | 8,46 | 13,261 | 70/93 | 14,646 |

A 6 GiB il controllo ha attribuito agli scarti 1,854 dei 10,914 GB stimati nelle verifiche
e ha sospeso il drafter sei volte per questo motivo. A 8 GiB sono 1,540 di 10,173 GB
e tre sospensioni. Per ogni budget ha tagliato due proposte a fine risposta.
Il traffico complessivo è calato dello 0,6% e del 3,0%, ma i tempi per token sono aumentati
del 6,5% e del 13,1%. Il nuovo controllo resta sperimentale. Un solo giro per budget e
il carico variabile del Mac limitano il confronto dei tempi.

### Metodo

Stessi quattro input della [prova del prefill](qwen4-aligned-auto-m4.md), 799, 800, 796
e 799 ID con strumenti, massimo 48 token per risposta. Un processo `serve` per configurazione.
Il primo prefill parte da zero, poi il target e, se presente, il drafter riusano 768 posizioni.
Ogni gruppo produce 36, 48, 34 e 48 token. Le medie di decode dividono il tempo complessivo
per 162 token, escluso il primo di ciascuna risposta. I digest delle uscite coincidono
per ciascun input su tutte le 40 richieste, incluse le otto CPU. I casi distinti sono quattro.

Il primo giro esegue CPU, predittore e variante a 6 GiB, poi l'ordine opposto a 8 GiB.
Il giro finale esegue predittore e variante a 8 GiB, poi l'ordine opposto a 6 GiB.
I due link incorporano il drafter ternario e lo stesso profilo del test precedente.
I digest di payload, esperti, PLE e profilo coincidono. I parametri nel registro
sono variabili con prefisso `MODEL_`. Aggiungere `MODEL_MEMORY` secondo il budget e
`MODEL_KV_SPILL` con una cartella temporanea. La verifica di integrazione a 3 GiB
è passata con `python3 -B tests/check_verify_batch.py "$BIN" "$CODE_IDS" --memory 3G --disk-only`.

## TUI a 3 GiB

Ho usato l'ambiente di `open_chat` e richieste `generate` sul server nativo. Il tempo
parte dall'invio degli ID. Sono esclusi la tokenizzazione e il disegno del terminale.
Impostazioni comuni a tutte le prove della chat sono disk5, CPU NEON, profilo
`model.chat-no-prefetch` a 3 GiB, QSA e draft spenti. Nessun parametro di thread manuale.

Sul Qwen già installato la chat ora abilita `MODEL_EXPERT_READY=1`. I worker possono
elaborare i lotti di esperti pronti mentre terminano le altre letture. Su un input di
codice di 96 ID con 24 uscite, dopo un riscaldamento escluso, l'ordine è spento, acceso,
acceso, spento. Il prefill medio scende da 2,364 a 2,246 s e il decode da 133,07 a
129,26 ms/token. Le quattro risposte coincidono. Le letture logiche restano identiche.

Il secondo confronto usa un link temporaneo CPU senza drafter. I digest dei pesi del
modello, degli esperti, della PLE, del tokenizer e della ricevuta di lowering coincidono
con quelli dell'installato. Sulla stessa richiesta e con gli esperti pronti attivi ho
alternato la testa Q4 con massimo locale in ordine acceso, spento, spento, acceso, dopo
un riscaldamento escluso. I 24 token coincidono con il modello installato.
Il decode passa da 126,86 a 126,54 ms/token. La differenza dello 0,25% è troppo piccola
per concludere che la testa da sola acceleri il decode a questo budget. Il vantaggio
[misurato in precedenza](qwen4-draft-head-m4.md) riguarda un carico diverso.

Infine, sullo stesso link CPU con testa Q4 compatta ho confrontato `MODEL_REUSE=0`
con la configurazione automatica della chat. I quattro prompt con strumenti hanno un
limite di otto uscite ciascuno. I 32 ID coincidono tra le due prove e con il riferimento
precedente. La chat ripristina 768 ID su tre richieste. Salvare il primo checkpoint
richiede un passaggio aggiuntivo della testa. Il costo iniziale si recupera già alla
seconda richiesta in questa sequenza.

| Configurazione | Primo token iniziale s | Primo token medio sugli altri tre s | Letture prefill degli altri tre GB | Tempo medio per risposta s | Decode ms/token |
|---|---:|---:|---:|---:|---:|
| Senza riuso | 8,92 | 8,56 | 36,014 | 9,906 | 179,64 |
| Prefisso automatico | 11,95 | 1,60 | 13,199 | 5,437 | 178,26 |

Il tempo al primo token sui riusi scende dell'81,3%. Il tempo medio complessivo,
incluso il primo salvataggio, scende del 45,1%. È una singola sequenza con prefisso
condiviso, non una stima per prompt indipendenti o per tutta la durata di una chat.
I binari precedenti privi di `disk5_auto_prefix` e `compact_greedy_q4` richiedono un
nuovo link per usare questi due percorsi. La TUI lascia DFlash spento.

La prova mirata `check_compact_head` in `tests/check_turn_cache.py` è passata con QSA
spenta e accesa a 3 GiB. Il dump dei logits disabilita la riduzione compatta. I token
coincidono anche dopo il ripristino di 128 posizioni del prefisso.

## Attivazione locale nella TUI

Il pacchetto CPU `Qwen4-Mixed-16G` è stato aggiornato nello stesso percorso. Il nuovo
eseguibile coincide con `default_package` nel registro. Rispetto al vecchio pacchetto
cambia la ricevuta dell'indice QSA, mentre le sezioni dei pesi incorporate nei due
eseguibili hanno lo stesso SHA-256. Restano disk5, 3 GiB e prefetch spento. La chat
attiva automaticamente gli esperti pronti, la testa Q4 compatta e il prefisso allineato.

Prima dello scambio, i quattro prompt con strumenti hanno restituito i 32 ID attesi.
Dopo lo scambio, `c2si chat --list` ha elencato una sola voce Qwen4. Con `open_chat`
e il motore della sessione installata i primi due prompt hanno restituito gli stessi
16 ID del riferimento. Il primo token è arrivato dopo 12,288 s a freddo e 1,638 s
al secondo prompt con 768 ID riusati. Sono due verifiche funzionali su input diversi.
