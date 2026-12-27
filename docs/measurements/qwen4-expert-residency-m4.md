# Qwen4 su M4 · Residenza degli esperti e attesa SSD

27 dicembre 2026, M4 con 16 GiB. [Registro delle esecuzioni](qwen4-expert-residency-m4.json) ·
[Politiche di cache precedenti](qwen4-cache-policy-m4.md) · [Attesa nel decode](qwen4-decode-expert-wait-m4.json).
Pacchetto misto con hyper e testa condivisa compatti, `MODEL_KV=5 MODEL_REUSE=0`, impostazioni predefinite per il resto.
Confronto con la revisione `62d1b76` nella stessa sessione. I token generati sono identici in ogni coppia.

## Decisione

Il budget degli esperti va tutto agli slot sostituibili. Il prefisso fisso scelto dalla calibrazione occupava un quarto
del budget. A 8 GiB, con gli stessi byte in slot, i miss scendono del 21%. Le modifiche, una dopo l'altra:

| Modifica | Miss per token a 8 GiB | Perché |
|---|---:|---|
| `62d1b76` | 13,99 | |
| Tutto il budget in slot, sfratto consapevole del passo a blocchi | 11,09 | Nel prefill gli esperti dei layer non ancora visitati venivano sfrattati per primi |
| Tabella di embedding fuori dal lock e dal conto | 9,88 | 258 MiB letti una riga per token |
| Aree di lavoro mai toccate prestate agli esperti | 9,38 | Dimensionate per 1.024 righe, circa 124 MiB intatti con 256 token |

I conteggi sono deterministici, medie dei tre prompt con 48 token generati.

## Tempi

Finestra più tranquilla, tre ripetizioni speculari per variante, circa un core occupato da altri:

| Prompt e token generati | Budget | tok/s | ms/token | Attesa SSD, ms/token | Prefill, tok/s |
|---|---:|---:|---:|---:|---:|
| noti, 48 token | 8 GiB | 24,83 → **28,17** | 40,27 → 35,50 | 8,48 → 6,31 | 82,5 → 95,8 |
| noti, 48 token | 9 GiB | 28,00 → **31,22** | 35,72 → 32,03 | 5,33 → 3,67 | 87,7 → 104,7 |
| noti, 96 token | 8 GiB | 25,67 → **28,47** | 38,96 → 35,13 | 7,64 → 5,62 | 81,8 → 96,6 |
| noti, 96 token | 9 GiB | 25,27 → **27,86** | 39,58 → 35,90 | 4,38 → 3,57 | 84,1 → 101,6 |

Tutte le esecuzioni, comprese quelle qui sopra:

| Prompt e token generati | Budget | Ripetizioni | tok/s, mediana | tok/s, media | Miss per token | Gruppi di letture | Prefill, tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| noti, 48 token | 8 GiB | 7 | 25,16 → **27,61** | 24,62 → 27,57 | 13,99 → 9,38 | 10,65 → 7,75 | 81,7 → 94,7 |
| noti, 48 token | 9 GiB | 7 | 27,15 → **27,56** | 27,00 → 28,31 | 8,53 → 5,75 | 7,28 → 5,12 | 87,2 → 98,7 |
| noti, 96 token | 8 GiB | 11 | 24,71 → **26,96** | 23,92 → 24,89 | 13,35 → 8,98 | 10,31 → 7,43 | 80,2 → 92,2 |
| noti, 96 token | 9 GiB | 7 | 25,82 → **28,76** | 25,27 → 28,59 | 8,10 → 5,34 | 6,86 → 4,75 | 84,0 → 101,0 |
| mai visti, 48 token | 8 GiB | 2 | 20,85 → **22,51** | 20,85 → 22,51 | 20,81 → 13,04 | 15,26 → 10,60 | 78,5 → 85,7 |
| mai visti, 48 token | 9 GiB | 2 | 24,95 → **28,00** | 24,95 → 28,00 | 12,86 → 8,81 | 10,39 → 7,60 | 81,0 → 99,1 |
| da 48 token, 48 token | 8 GiB | 2 | 20,80 → **22,44** | 20,80 → 22,44 | 20,96 → 18,36 | 15,35 → 13,94 | 31,1 → 37,2 |
| da 48 token, 48 token | 9 GiB | 11 | 24,71 → **25,26** | 23,93 → 21,47 | 15,56 → 14,32 | 12,23 → 11,49 | 35,3 → 40,7 |

«Noti» sono i tre prompt da 256 token usati durante lo sviluppo, «mai visti» altri tre da 256. Ogni esecuzione apre un
nuovo `serve` e i tre prompt si susseguono nello stesso processo. La residenza massima è 7,99 GiB a 8 GiB e 9,00 a 9 GiB.

Il Mac non era a riposo: altri processi occupavano in media da 0,4 a 2,7 core. Tre avvii del nuovo runtime sono caduti
sotto 4–8 core estranei, uno a 8 GiB con 96 token e due a 9 GiB con prompt corti. Nel secondo caso portano la media sotto
la base. Ho ripetuto quel caso per altre cinque coppie registrando i processi attivi: 38,3 ms/token contro 40,2 e nessun
avvio lento. Una serie precedente, che ripeteva le esecuzioni disturbate, è stata interrotta e non è nel registro:
27,57 → 30,18 tok/s a 9 GiB e 25,26 → 24,65 a 8 GiB su due ripetizioni. I conteggi di miss e gruppi di letture non
risentono del carico.

## Dove finiva l'attesa

- Una lettura da 1,44 MB richiede circa 0,6 ms, 2,4 GB/s, vicino al limite del disco. Accodamento e risveglio costano
  circa 0,02 ms. Dividere le letture è più lento e tenere sveglio l'SSD non aiuta. Restano solo i miss da evitare.
- La sonda del router per il layer successivo costava 0,92 ms per token e quasi mai produceva una lettura. Ora si spegne
  per 1.024 occasioni dopo 128 previsioni di fila senza letture.
- La scelta dei top-8 rileggeva il massimo a ogni confronto. Ora impiega 66 µs per token invece di 315, a parità di bit.

## Limite di memoria

Il precipizio a 10 GiB viene dal limite di sistema sulla memoria bloccata (`vm.user_wire_limit`, 13,06 GB, che conta
anche quella degli altri processi). Un solo `mlock` di tutti gli slot falliva per intero e gli slot finivano nel
compressore, mentre `memory_pressure` restava normale. L'esito del lock è il segnale affidabile. Ora procede a blocchi di
64 MiB e il runtime rinuncia agli slot non bloccabili, più 256 MiB di margine. Misure con altri processi attivi, 1,8–5
core occupati, una ripetizione per la base e due per il nuovo runtime:

| Budget | `62d1b76` | Nuovo |
|---|---:|---:|
| 9,5 GiB | 22,85 tok/s, 15.144 pagine scambiate su disco | 26,01 tok/s, 320 |
| 10 GiB | 7,83 tok/s, 593.452 | 24,74 tok/s, 19.520 |

A 10 GiB il runtime usa 5.413 slot invece di 5.754. Oltre 9 GiB i miss calano ancora, ma il resto del sistema
finisce in compressione e nessuna misura mostra un guadagno di velocità. Queste misure non sono nel registro.

## Prove scartate

| Prova | Esito |
|---|---|
| Decadimento 0,90–0,99, LRU, due scale temporali, peso per dimensione | Entro ±1% dei miss, o peggio |
| Previsione dal token in ingresso o dalla sonda del router | Precisione massima 28%, costa più di quanto risparmia |
| `MODEL_PLE_PREFETCH=1` | Neutro |
| `MODEL_HEAD_GREEDY=1` | Risultati discordi tra le sessioni, nessun guadagno confermato |
| `MODEL_SPIN_US=1000` | Più lento |

## Verifica

`score` su otto prompt da 256 token e i logit FP32 grezzi di `logits` coincidono byte per byte con `62d1b76`. I token
coincidono in tutte le 294 generazioni del registro.

## Limiti

Un prompt con più di 1.024 token distinti può superare di pochi MiB il budget fino alla richiesta successiva: con 2.000
token distinti il picco a 8 GiB è stato 8,016 GiB. Con Metal attivo la tabella di embedding torna nel conto per intero.
