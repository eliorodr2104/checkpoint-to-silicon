# Risultati misurati su Apple M4

[English](../../en/measurements/results.md) · **Italiano** · [Español VE](../../es-VE/measurements/results.md)

## Build dense storiche da checkpoint a binario

| Modello | Dati dei pesi | ΔPPL nativa EN / IT | Prefill (512) | Decode | Build |
|---|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | 296 MB | +3,26% / +3,72% | 2691 tok/s | 259 tok/s | 24 min |
| Qwen2.5-1.5B-Instruct | 926 MB | +1,24% / +2,85% | 555 tok/s | 98 tok/s | 83 min |

## Confronto con Ollama su Qwen2.5-0.5B

Una campagna separata ha confrontato q70 da 296 MB, già residente, con Q4_K_M di Ollama da 397 MB. Le velocità sono in token/s. L’intervallo del decode CPU è misurato senza proposte speculative. Con proposte e scelta greedy, su otto prompt si sono raggiunti 280 token/s. Resta da misurare la qualità di Ollama sugli stessi pannelli.

| Backend | Prefill (128) | Prefill (512) | Decode |
|---|---|---|---|
| q70 SME / CPU | 2312 | 2617 | 185–230 |
| q70 Metal | 2026 | 2862 | 138 |
| Ollama Q4_K_M GPU | 2125 | 3104 | ~168–172 |

## Risultati parziali sui MoE

| Checkpoint | Pesi principali + esperti | Protocollo e risultato |
|---|---|---|
| Qwen3-30B-A3B | 12,61 GB | Senza tuning, con 6 GiB per gli esperti. Prefill inglese 147–186 token/s a 1.024 token. Decode EN con continuazione imposta 29,0–29,7. Passati i cinque pannelli nativi di decode. Sul codice il prefill è arrivato a +5,23% di perplessità contro un limite del +5%. |
| Inkling 2 Mini | 13,99 GB | Piano uniforme a 4 bit sotto carico concorrente. Prefill 21,5–27,4 token/s a 1.024 token. Decode greedy senza proposte, 5,96 EN / 6,69 IT con 6 GiB per gli esperti. L’accordo nativo/C è stato misurato su otto righe brevi EN/IT. |
| Inkling 2 Mini | 10,90 GB | Precisione mista a partire da 19,5 GB di pesi pubblicati già impacchettati. Con un prompt di 26 token e 127 token in uscita si sono misurati 14,5 token/s con scelta greedy, proposte disattivate e `MODEL_MEMORY=8`. Nella ricerca sul candidato C la perplessità sul codice è salita del 5,53%. La verifica nativa completa di quella build è stata rinviata. |

Queste build differiscono per prompt, routing, carico e gestione della memoria. Con una continuazione imposta si fornisce il token successivo. Nella generazione libera il token scelto influenza il percorso successivo. Ogni confronto va letto con il suo protocollo. [Dettagli delle prove](../../measurements/evidence.md) · [Protocollo di misura](protocol.md)
