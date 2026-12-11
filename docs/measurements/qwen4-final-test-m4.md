# Test finale su Qwen4-Mixed-16G (M4, 16 GB)

Tre corse dello script `tools/final_test.sh` l'11 dicembre 2026: profilo, energia, cattura delle rotte e analisi offline (commit d76859d); matrice di slot e MTP (97e7cc6); controllo dei token e prefill NEON (321e349). Dati grezzi della matrice in [qwen4-final-test-matrix-m4.jsonl](qwen4-final-test-matrix-m4.jsonl). A 10 GiB le corse sono rumorose (alcune molto più lente delle altre, due con crescita dello swap): usale solo come indicazione.

## Esito in breve

- Tre quarti del budget in slot invece di metà: +8,5% a 8 GiB e +9,8% a 6 GiB. Gli slot di taglia variabile aggiungono +1,4% e +2,2%. In tutto +10,0% e +12,2%, con token identici in ogni layout.
- MTP: a parità di token (D contro E) perde il 5,6% a 8 GiB e l'11% a 6 GiB; a 10 GiB, sulle corse senza intoppi, è neutro (26,4 contro 26,2 tok/s). Non conviene accenderlo a nessuna delle tre memorie.
- Il prefill NEON cambia il testo generato (primo token diverso al terzo), e il +8% di velocità osservato con NEON viene da meno miss sul nuovo testo (13,9 contro 17,8 per token), non da codice più veloce. Il default SME non è lento.
- Prefisso scelto da una traccia e cache per layer: non valgono il lavoro.

# Parte 1: matrice (97e7cc6)


## Matrice: slot e prefisso, taglia variabile, MTP (4 richieste da 128 token per corsa; tok/s sulle ultime 3, cache calda)

### 8G  (budget 6.04 GB, meta = 1788 slot di 1.69 MB)

| configurazione | tok/s | vs vecchio | miss/token | attesa SSD ms/token | slot | prefisso GB | picco RSS GB | corse rumorose |
|---|---|---|---|---|---|---|---|---|
| A vecchio: meta slot, slot fissi | 20.07 (±0.40) | +0.0% | 24.8 | 16.2 | 1788 | 3.02 | 7.9 | 0/2 |
| B 3/4 slot, slot fissi | 21.78 (±0.11) | +8.5% | 20.1 | 13.0 | 2682 | 1.51 | 7.9 | 0/2 |
| C 3/4 slot, taglia variabile (nuovo default) | 22.09 (±0.31) | +10.0% | 17.8 | 11.9 | 2949 | 1.51 | 7.9 | 0/2 |
| E C con le impostazioni MTP, senza bozze (controllo) | 22.95 (±0.87) | +14.3% | 13.9 | 9.1 | 2949 | 1.51 | 7.9 | 0/2 |
| D C + MTP, 1 bozza | 21.67 (±0.08) | +8.0% | 21.0 | 11.4 | 2949 | 1.51 | 8.4 | 0/2 |

Token identici: A=B=C=E False; D=E True. "vs vecchio" confronta con A; D va confrontata con E (stesse impostazioni).

### 6G  (budget 3.89 GB, meta = 1152 slot di 1.69 MB)

| configurazione | tok/s | vs vecchio | miss/token | attesa SSD ms/token | slot | prefisso GB | picco RSS GB | corse rumorose |
|---|---|---|---|---|---|---|---|---|
| A vecchio: meta slot, slot fissi | 15.21 (±0.21) | +0.0% | 51.8 | 31.3 | 1152 | 1.94 | 5.9 | 0/2 |
| B 3/4 slot, slot fissi | 16.69 (±0.02) | +9.8% | 42.4 | 26.4 | 1728 | 0.97 | 5.9 | 0/2 |
| C 3/4 slot, taglia variabile (nuovo default) | 17.06 (±0.13) | +12.2% | 39.9 | 25.4 | 1889 | 0.97 | 5.9 | 0/2 |
| E C con le impostazioni MTP, senza bozze (controllo) | 17.42 (±0.03) | +14.6% | 35.2 | 23.4 | 1889 | 0.97 | 5.9 | 0/2 |
| D C + MTP, 1 bozza | 15.49 (±0.10) | +1.8% | 58.2 | 29.9 | 1889 | 0.97 | 6.8 | 0/2 |

Token identici: A=B=C=E False; D=E True. "vs vecchio" confronta con A; D va confrontata con E (stesse impostazioni).

### 10G  (budget 8.18 GB, meta = 2424 slot di 1.69 MB)

| configurazione | tok/s | vs vecchio | miss/token | attesa SSD ms/token | slot | prefisso GB | picco RSS GB | corse rumorose |
|---|---|---|---|---|---|---|---|---|
| A vecchio: meta slot, slot fissi | 22.00 (±1.60) | +0.0% | 11.9 | 7.6 | 2424 | 4.09 | 9.5 | 0/2 |
| B 3/4 slot, slot fissi | 24.67 (±0.03) | +12.2% | 9.8 | 6.3 | 3637 | 2.05 | 9.6 | 0/2 |
| C 3/4 slot, taglia variabile (nuovo default) | 23.25 (±3.37) | +5.7% | 7.8 | 5.0 | 4021 | 2.05 | 9.8 | 0/2 |
| E C con le impostazioni MTP, senza bozze (controllo) | 16.72 (±8.91) | -24.0% | 6.0 | 3.8 | 4021 | 2.05 | 9.8 | 1/2 |
| D C + MTP, 1 bozza | 25.46 (±0.78) | +15.7% | 9.5 | 5.2 | 4021 | 2.05 | 9.8 | 0/2 |

Token identici: A=B=C=E False; D=E True. "vs vecchio" confronta con A; D va confrontata con E (stesse impostazioni).



# Parte 2: controllo dei token e prefill NEON (321e349)


## Controllo token: stessa risposta con layout di slot e interruttori diversi? (prompt 0, 64 token, 8G)

| configurazione | token uguali a C | primo token diverso |
|---|---|---|
| A metà slot, slot fissi | si |  |
| B 3/4 slot, slot fissi | si |  |
| C default (riferimento) | si |  |
| C+PREFILL C con MODEL_PREFILL=neon | NO | 2 |
| C+DECODE C con MODEL_DECODE=cpu | si |  |
| C+GENERATED_Q4 C con MODEL_GENERATED_Q4=0 | si |  |
| C+SKIP C con MODEL_SKIP=0 | si |  |
| C+REUSE C con MODEL_REUSE=0 | si |  |
| C+KV C con MODEL_KV=0 | si |  |
| E C con tutte le impostazioni di E | NO | 2 |

Un "NO" per A o B (solo layout di slot) sarebbe un problema di correttezza del runtime; per C+X dice quale interruttore cambia i numeri.

## Velocita a 8G: default contro prefill NEON contro E (ABBA)

| configurazione | tok/s | vs C | miss/token | corse rumorose |
|---|---|---|---|---|
| C default | 21.97 | +0.0% | 17.8 | 0/2 |
| N prefill NEON | 23.74 | +8.0% | 13.9 | 0/2 |
| E tutte le impostazioni di E | 23.57 | +7.3% | 13.9 | 0/2 |


# Parte 3: profilo, energia, rotte e analisi offline (d76859d)


## Matrice: slot e prefisso, taglia variabile, MTP (4 richieste da 128 token per corsa; tok/s sulle ultime 3, cache calda)

### 8G  (budget 6.04 GB, meta = 0 slot di 4526.36 MB)

| configurazione | tok/s | vs vecchio | miss/token | attesa SSD ms/token | slot | prefisso GB | picco RSS GB | corse rumorose |
|---|---|---|---|---|---|---|---|---|

## Profilo del decode a 8G (dove vanno i millisecondi di un token)

MODEL_PROFILE=1, 3 righe in profile_1.txt. Righe chiave:

```
profile: 254 decoded tokens, per token (us); task: offset in the image (atos -o BINARY -l 0x100000000)
profile: token 41968.1 us = phases 28028.0 (of which tail 1690.5) + serial 13940.0; 2489.8 MB of weights, 59.3 GB/s over the token, 88.8 GB/s inside the phases
```
MODEL_PROFILE=detail, 18 righe in profile_detail.txt. Righe chiave:

```
profile: 254 decoded tokens, per token (us); task: offset in the image (atos -o BINARY -l 0x100000000)
profile: token 42014.6 us = phases 28671.2 (of which tail 1886.7) + serial 13343.4; 2489.8 MB of weights, 59.3 GB/s over the token, 86.8 GB/s inside the phases
profile: detail quant_prepare                 272.14 us/token
profile: detail convolution                     0.00 us/token
profile: detail residual_read                   0.00 us/token
profile: detail message_blend                   0.00 us/token
profile: detail bf16_on_main                    0.00 us/token
profile: detail router_select                 257.52 us/token
profile: detail expert_issue_excluding_wait   156.95 us/token
profile: detail expert_wait                 10599.58 us/token
profile: detail attention_prepare              61.06 us/token
profile: detail attention_merge                40.85 us/token
profile: detail attention_task_setup          225.75 worker-us/token
profile: detail attention_qk                  712.51 worker-us/token
profile: detail attention_bias_mask            15.70 worker-us/token
profile: detail attention_softmax             125.09 worker-us/token
profile: detail attention_pv                  457.53 worker-us/token
```

## Cattura rotte

`/Users/mac/Projects/Personal/active/C2Si/build/final-test/20261211-1956/routes.bin`: 493 MB. Resta li per gli studi offline (cancellalo quando non serve).

## NEON/SME e thread: velocita ed energia a 8G (energia del processo serve; ABBA)

| configurazione | tok/s | J/token processo | W processo | secondi CPU | prefill totale ms | corse rumorose |
|---|---|---|---|---|---|---|
| auto prefill automatico (SME), tutti i thread | 23.35 | 0.629 | 10.3 | 184 | 9116 | 0/2 |
| neon prefill NEON | 24.60 | 0.653 | 11.1 | 183 | 9555 | 0/2 |
| t6 6 thread | 22.50 | 0.677 | 10.6 | 124 | 9747 | 0/2 |
| t4 4 thread | 19.51 | 0.802 | 11.2 | 104 | 10241 | 0/2 |

Canali di sistema CPU/DRAM attivi.

## Analisi offline: rotte catturate (2965 token, 40 layer)

LRU con 3000 voci, nessun prefisso: 30.9 miss/token, 18.9 visite in stallo/token.

| layer | miss ogni 100 accessi | visite in stallo per layer e token |
|---|---|---|
| 0-9 | 10.3 | 0.489 |
| 10-19 | 9.7 | 0.472 |
| 20-29 | 8.7 | 0.448 |
| 30-39 | 10.0 | 0.478 |

Miss/accessi per layer: minimo 0.06 (layer 24), massimo 0.13 (layer 14). Se la differenza e piccola, un budget per layer non guadagna nulla.

Scelta del prefisso: addestro sulle fette pari di 128 token (1536 token), misuro sulle dispari (1429 token); totale 4000 voci tra prefisso e slot LRU.

| prefisso | regola | miss/token (test) | visite in stallo/token |
|---|---|---|---|
| 0 | - | 23.6 | 15.2 |
| 1000 | frequenza (come la calibrazione) | 24.7 | 16.0 |
| 1000 | miss evitate (miss in LRU nel training) | 22.5 | 15.0 |
| 2000 | frequenza (come la calibrazione) | 26.6 | 17.1 |
| 2000 | miss evitate (miss in LRU nel training) | 22.1 | 15.0 |

Se "miss evitate" non batte "frequenza" di almeno il 5%, la scelta del prefisso da traccia non vale il lavoro.


# Parte 4: 10 GiB ripetuto, due giri ABBA (19e2b27)

Dati grezzi in [qwen4-final-test-matrix-10g-m4.jsonl](qwen4-final-test-matrix-10g-m4.jsonl). Quattro corse su venti sono molto più lente delle altre (C 18,3 e 13,6; E 7,8; D 5,8 tok/s); E e D mostrano anche crescita dello swap (+811 e +356 MB), le due C no. Le medie della tabella sotto sono quindi trascinate dai valori anomali. Sulle altre 16 corse: A 23,8, B 24,9, C 25,6 (+7% su A), E 26,2, D 26,4 tok/s (mediane).

## Matrice: slot e prefisso, taglia variabile, MTP (4 richieste da 128 token per corsa; tok/s sulle ultime 3, cache calda)

### 10G  (budget 8.18 GB, meta = 2424 slot di 1.69 MB)

| configurazione | tok/s | vs vecchio | miss/token | attesa SSD ms/token | slot | prefisso GB | picco RSS GB | corse rumorose |
|---|---|---|---|---|---|---|---|---|
| A vecchio: meta slot, slot fissi | 23.76 (±0.72) | +0.0% | 11.9 | 8.2 | 2424 | 4.09 | 9.9 | 0/4 |
| B 3/4 slot, slot fissi | 24.62 (±1.56) | +3.6% | 9.8 | 6.3 | 3637 | 2.05 | 9.9 | 0/4 |
| C 3/4 slot, taglia variabile (nuovo default) | 20.75 (±6.62) | -12.6% | 7.8 | 5.2 | 4021 | 2.05 | 9.9 | 0/4 |
| E C con le impostazioni MTP, senza bozze (controllo) | 21.82 (±10.20) | -8.2% | 6.0 | 4.2 | 4021 | 2.05 | 9.9 | 1/4 |
| D C + MTP, 1 bozza | 21.06 (±10.33) | -11.4% | 9.5 | 4.7 | 4021 | 2.05 | 10.0 | 1/4 |

Token identici: A=B=C=E False; D=E True. "vs vecchio" confronta con A; D va confrontata con E (stesse impostazioni).

