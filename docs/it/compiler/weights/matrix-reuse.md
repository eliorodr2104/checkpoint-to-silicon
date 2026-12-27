# Quando C2Si può riusare una matrice?

[English](../../../en/compiler/weights/matrix-reuse.md) · **Italiano** · [Español VE](../../../es-VE/compiler/weights/matrix-reuse.md)

Una matrice salvata può essere letta da più operazioni. Un intervento più invasivo è sostituire due matrici apprese separatamente con un’approssimazione comune. Si capisce la differenza partendo da ciò che il checkpoint condivide già e seguendo ciò che misurano le prove strutturali.

## Quali pesi condivisi arrivano già nell’eseguibile?

Se i pesi sono legati, la ricetta collega embedding di entrata e readout a un unico tensore appreso. Il lowering assegna un solo operando impacchettato a chi lo usa. L’embedding estrae una riga, mentre il readout proietta uno stato nascosto su tutte le righe attive. Quando `--languages en,it` restringe un readout separato, il lowering può omettere le righe escluse. Con pesi legati, le righe fuori dal readout ridotto restano disponibili per l’embedding.

La prova sul solo tokenizer Inkling ha conservato 122.224 ID attivi su 200.058, inclusi tutti i 60 token speciali. Dimensione e qualità del modello completo richiedono una build corrispondente. [Associazione nella ricetta](../../../../src/frontend/compose.c) · [Operando condiviso](../../../../src/lower/general.c#L70) · [Lowering del readout](../../../../src/lower/lower.c#L553) · [Prova sul tokenizer](../../../measurements/evidence.md#small-fixtures-and-targeted-comparisons)

Inkling condivide già i pesi fra le visite. Il checkpoint memorizza 24 layer e visita i layer 6–17 tre volte, per 48 applicazioni per token. Il driver usa gli stessi operandi del layer memorizzato a ogni visita. La visita mantiene la propria posizione nel piano di esecuzione e il proprio stato dove necessario.

`--loop-passes` modifica il piano del candidato per i loop appresi compatibili. Il riferimento usato per qualità e larghezze conserva il numero di passaggi del checkpoint. [Piano delle applicazioni](../../../../src/frontend/compose.c#L393) · [Configurazione del candidato](../../../../src/compile.c#L534) · [Misure del checkpoint](../../../measurements/evidence.md#routed-weights-and-trained-loops)

Il piano di esecuzione può anche riusare un input o una sua copia trasformata fra più proiezioni. Le proiezioni di attenzione raggruppate mantengono operandi appresi separati. Riprendendo un segmento di calibrazione invariato con `--cache` si risparmia lavoro del compilatore e si emettono gli stessi pesi. In entrambi i casi le matrici apprese separatamente restano nel file. [Proiezioni di attenzione](../../../../runtime/tech/attention.c) · [Cache di calibrazione](../../../../src/quant/calibrate.c) · [Pipeline](../pipeline.md)

## Che differenza c’è fra prendere in prestito una matrice e codificare il suo residuo?

`sensitivity_measure` prova alcune alternative sulle matrici dense compatibili. La condivisione semplice prova la matrice del layer precedente con lo stesso ruolo e misura l’errore pesato in uscita sugli input del layer corrente. Il costo stimato in KL per byte liberato si può confrontare con quello di un cambio di larghezza ordinario. Con `MODELC_SENSITIVITY_REPORT=1` il report contiene il rapporto come `shared_vs_bits`. [Prova di condivisione](../../../../src/analysis/sensitivity.c#L151) · [Report delle sostituzioni](../../../../src/compile.c#L367)

La codifica delta usa una base e un residuo. In `delta_ratio`, la base `B` è la matrice del layer precedente con lo stesso ruolo, già decodificata dal riferimento quantizzato a 4 bit. Per ogni riga sceglie un coefficiente `a` ai minimi quadrati pesati e lo arrotonda a FP16. Quantizza `W − aB` alla larghezza di riferimento e misura `aB + Q₄(W − aB)`. [Ricostruzione delta](../../../../src/analysis/sensitivity.c#L190)

Il confronto usa la stessa larghezza per i coefficienti e lascia fuori i due byte aggiuntivi per la scala della riga. Con `a` vicino a zero il residuo coincide quasi con `W` e il risultato può eguagliare la quantizzazione indipendente pur senza riuso utile. [Prova delta](../../../../src/analysis/sensitivity.c#L185)

## Che cosa stima la prova a basso rango?

`low_rank_ratio` parte dalla quantizzazione reale a larghezza minore, 3 bit quando il riferimento è a 4, ed esamina l’errore `W − Q₃(W)`. Stima quanto potrebbe recuperare una correzione ideale a basso rango nel secondo momento degli input, usando l’energia in coda di una SVD pesata. Limita il rango ai byte risparmiati scendendo da 4 a 3 bit, contando due fattori FP16 da 2 byte per elemento. Su una matrice densa `1024 × 1024` si liberano 131.072 byte di coefficienti, sufficienti per il rango 32 a quel costo. La prova riporta la stima. Il grafo emesso conserva operandi quantizzati in modo indipendente. [Stima a basso rango](../../../../src/analysis/sensitivity.c#L232) · [Campi della sensibilità](../../../../src/analysis/sensitivity.h)

In uno studio precedente sul modello denso da 0,5 miliardi, il miglior rapporto a basso rango registrato era **2,75×** l’errore della quantizzazione ordinaria. Nelle proiezioni del valore, il delta era fra **0,998× e 1,00×**, con coefficienti della base prossimi a zero. Sono rapporti locali di errore in uscita, dove un valore più basso è migliore.

Ricerca C e gate nativo sono prove separate. Il codice misura anche l’eliminazione di un layer e la potatura di alcuni neuroni FFN. Per queste prove il lowering usa il grafo originale. [Prove strutturali](../../../../src/analysis/sensitivity.c#L384) · [Report e lowering](../../../../src/compile.c#L337)

## C2Si ha appreso nuove condivisioni o fuso esperti?

Un esperimento precedente ha accoppiato i 24 layer di un modello denso in 12 blocchi condivisi, conservando lo stato per profondità e correzioni di rango 32. Ha usato prima la ricostruzione locale e poi la distillazione dalle previsioni del teacher. Dopo circa 2,05 milioni di token di addestramento la perplexity era ancora **+81% in inglese e +217% in italiano** rispetto all’originale.

Era un addestramento offline. `compile` usa le condivisioni del checkpoint, la calibrazione e la correzione. L’opzione densa `--reconstruct on` rifinisce intestazioni e guadagni di un blocco a codici fissi, mantenendo il blocco indipendente. [Ricostruzione densa](../../../../src/quant/block.c) · [Pipeline del compilatore](../pipeline.md)

La prova di fusione degli esperti confronta gli output su token campionati, allinea i canali intermedi e misura la sostituzione con un esperto candidato. È un’analisi nel codice degli esperti e nel programma di test. Il lowering scrive ancora un blocco distinto per ogni esperto rimasto. Il percorso P0 integrato rimuove un esperto idoneo e lascia che il router selezioni un insieme top-K diverso. [Prova di fusione](../../../../src/quant/experts.c#L589) · [Programma di prova](../../../../tests/test_moe_small.c) · [Idoneità e conteggi](experts.md)

## Una riscrittura che sposta davvero un coefficiente

In un layer denso idoneo, chiamiamo `u` l’attivazione dopo la divisione per il suo valore efficace (la radice della media dei quadrati, RMS) e `g` il guadagno appreso per canale. La proiezione seguente calcola `y = W (g ⊙ u)`.

Moltiplicando la colonna `j` di `W` per `g[j]` otteniamo una matrice `W′` tale che `y = W′u` in aritmetica esatta. Con la riga `[2, −1]`, i guadagni `[3, 0.5]` e l’ingresso normalizzato `[1, 2]`, entrambe le forme danno 5. La riga trasformata è `[6, −0.5]`.

Nel codice `scale_columns` moltiplica le colonne e `fold` porta i guadagni a uno. La divisione per l’RMS del nuovo token va ancora eseguita. La nuova riga ha un intervallo di valori diverso e arrotondarla a pochi bit può cambiare l’errore. `fold_norms` considera insieme le proiezioni che la usano (Q/K/V oppure gate/up) e accetta la riscrittura quando le stime pesate di sensibilità prevedono un miglioramento.

Nell’allocazione MoE ordinaria la salta perché l’ingresso normalizzato serve anche al router. Qui l’informazione appresa passa da un operando numerico a un altro prima dell’impacchettamento. [Riscrittura delle colonne](../../../../src/reference/reference.c#L162) · [Scelta e proiezioni interessate](../../../../src/compile.c#L222)

---

[Indice](../../README.md) · [Prima · Allocazione degli esperti](experts.md) · [Dopo · Prefill e decode](../../runtime/decode-and-prefill.md)
