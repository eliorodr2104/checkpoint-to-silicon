# Qwen4 su M4 · Scansione di disk5 nei contesti lunghi

28 dicembre 2026, M4 con 16 GiB (run pubblicati fra le 05:14 e le 06:51 locali, fuori dalle finestre di decoder sovrapposti). [Registro delle esecuzioni](qwen4-disk5-scan-m4.json) ·
[Prove precedenti di disk5](qwen4-disk5-m4.md). Confronto con la revisione `5ce8996` sullo stesso lowering, senza QSA e
con contesto 131.072. Nel JSON tutti i 108 hash di output coincidono; parità di `score` e logit verificata separatamente su `4M` e `8M`. Il kernel SME si attiva solo su build senza indice QSA.

## Cause

L’attenzione completa visita i dieci stati a rotazione. Con un budget caldo più piccolo del contesto, LRU sfratta proprio
il gruppo che servirà per primo: ogni gruppo era un miss, letto da solo dal worker che lo aspettava. Un blocco di prompt
percorreva lo stato un token alla volta e rileggeva i gruppi. Con lo spill il prefill calcolava l’attenzione su NEON.

Ora il runtime legge in anticipo lo stato successivo durante i layer intermedi, sfratta per primo ciò che ha appena usato,
percorre il blocco un chunk alla volta e lo calcola su SME con gli stessi bit.

## Sola attenzione

Store, scansione e unione dei dieci stati, su righe sintetiche, con 3,5 ms di altro lavoro prima di ogni layer. Tre giri
speculari per caso. Ogni valore è il migliore dei sei per variante, perché la macchina era occupata da altri processi.
Il decode è la mediana su 64 token, il blocco sono gli ultimi 1.024 token del prompt.

| Posizioni | Budget caldo | Decode, ms/token | Blocco, ms | Letture, MB/token | Scritture, MB/token |
|---:|---:|---:|---:|---:|---:|
| 4.096 | 4 MiB | 29,0 → 26,2 | 9.643 → 9.917 | 47,5 → 48,3 | 1,34 → 1,34 |
| 4.096 | 16 MiB | 28,5 → **6,0** | 2.120 → 1.055 | 44 → 34 | 1,39 → 0,17 |
| 8.192 | 32 MiB | 50,9 → **8,9** | 6.165 → 2.286 | 87 → 63 | 1,39 → 0,36 |
| 16.384 | 64 MiB | 91,9 → **14,0** | 12.677 → 4.773 | 173 → 121 | 1,40 → 0,75 |
| 4.096 | 1 GiB, residente | 5,1 → 5,2 | 2.409 → 1.054 | 0 | 0 |
| 8.192 | 1 GiB, residente | 8,9 → 9,1 | 5.364 → 2.218 | 0 | 0 |
| 16.384 | 1 GiB, residente | 14,8 → 15,0 | 11.191 → 4.735 | 0 | 0 |

Con tutto in RAM il decode non cambia. A 4 MiB restano undici gruppi per dieci stati: un token torna alle letture su
richiesta, perché l'anticipo di un solo chunk alla volta risultava più lento nelle prove preliminari.

## Modello intero

Intervalli fra i token ricevuti, 160 token per esecuzione, due esecuzioni per variante, budget totale 8 GiB. Ogni riga
riporta l'intera esecuzione con il `p10` più basso (senza mescolare colonne di run diversi). Il carico della macchina era fra 12 e 57.

| Prompt | Budget caldo | p10, ms/token | Mediana, ms/token | Prefill, ms/token | Letture, GB | Scritture, MB |
|---:|---:|---:|---:|---:|---:|---:|
| 4.096 | 4 MiB | 83,7 → 73,3 | 96,4 → 81,5 | 15,7 → 12,4 | 41,6 → 41,4 | 256 → 256 |
| 4.096 | 16 MiB | 75,6 → **50,8** | 93,6 → 66,4 | 12,9 → 12,5 | 7,1 → 5,4 | 256 → 44 |
| 8.192 | 32 MiB | 108,7 → **50,4** | 139,4 → 68,5 | 14,0 → 12,1 | 14,2 → 10,2 | 299 → 72 |
| 16.384 | 64 MiB | 133,5 → **69,9** | 158,7 → 88,0 | 16,2 → 11,1 | 28,6 → 19,9 | 384 → 135 |

L’attesa bloccante delle scansioni di attenzione completa (`METRICS.kv_spill.wait_ms`, misurata in `kv_spill_gather`) resta sotto 110 ms per esecuzione nei run con read-ahead attivo (`16–64 MiB`); le letture sincrone su richiesta (decode a 4 MiB e maschere sparse QSA) non confluiscono in `wait_ms` e sono tracciate in `read_ops`/`read_bytes`. Le prove residenti a 4.096 e
8.192 sono nel registro, ma il rumore supera la differenza: per quel caso vale la tabella precedente. Tempi assoluti da
ripetere su una macchina libera.
