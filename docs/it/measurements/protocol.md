# Come misurare un modello compilato

[English](../../en/measurements/protocol.md) · **Italiano** · [Español VE](../../es-VE/measurements/protocol.md)

| Domanda | Cosa registrare |
|---|---|
| Quanto cambia la previsione? | Identifica checkpoint e precisione di origine. Confronta la log-verosimiglianza negativa media per token sugli stessi token riservati. La variazione relativa di perplessità è `100 × (exp(NLL_candidato − NLL_riferimento) − 1)`. Il limite ordinario è +5% su ogni pannello servito. Riporta prefill e decode separatamente. |
| Che cosa dimostra la prova? | Una sonda di sensibilità stima un cambiamento locale. I pannelli di ricerca in C valutano il candidato usato per scegliere i formati. L’accordo nativo/C verifica l’implementazione. La verifica nativa su testi riservati confronta il binario con l’origine. Elenca pannelli, lunghezza e numero di righe, modalità ed eventuali verifiche abbreviate. |
| Quanto è veloce l’inferenza? | Conta token del prompt elaborati da zero, token riusati e token generati. Cronometra le fasi separatamente. Registra backend, proposte accettate, campionamento, thread, carico e stato delle cache. Distingui continuazioni imposte e generazione libera. |
| Cosa occupa meno spazio? | Misura checkpoint, pesi principali, eseguibile, file esperti e totale da distribuire. MB/GB sono decimali, MiB/GiB binari. Tieni distinti memoria residente (RSS), footprint del processo, cache esperti, KV e spazio temporaneo su disco. |
| La build è più rapida? | Mantieni uguali checkpoint, hash degli input, criteri di qualità, target, toolchain e memoria disponibile. Riporta prove a freddo e a caldo, tempi per fase, hit in cache, layer recuperati e tentativi falliti. Il tempo di una ripresa copre il lavoro residuo. |
| Quanta energia serve? | Specifica contatori e intervallo. Dividi l’energia per i token di prompt appena elaborati o per quelli generati. Distingui energia CPU del processo, GPU e contatori di sistema. Carico in background, lunghezza e proposte speculative possono cambiare il confronto. |

La build di Inkling a memoria limitata mostra perché un dato di memoria richiede la metrica e lo stadio. Il monitor ha registrato separatamente RSS e footprint fisico. La valutazione del candidato C ha ripreso lo stato di calibrazione e assegnato un punteggio alle righe di ricerca. Fedeltà nativa e qualità rispetto al checkpoint richiedono risultati e conteggi distinti. [Dettagli delle prove](../../measurements/evidence.md) · [Implementazione della verifica](../../../src/eval/eval.c) · [Risultati misurati](results.md)
