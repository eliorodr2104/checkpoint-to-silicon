# Quali esperti usano meno bit?

[English](../../../en/compiler/weights/experts.md) · **Italiano** · [Español VE](../../../es-VE/compiler/weights/experts.md)

Un esperto contiene tre proiezioni: gate, up e down. Il router decide quando usare questo gruppo. Comprimere può cambiare sia la funzione calcolata dall’esperto sia quali esperti partecipano al risultato. In Inkling si osservano entrambi gli effetti.

## Quali pesi fanno da riferimento?

Inkling 2 Mini distribuisce gli esperti di 20 layer in NVFP4 e di quattro in MXFP8. `nvfp4_widen` moltiplica ciascun codice E2M1 per la scala E4M3 del suo gruppo di 16 coefficienti e per il fattore dell’esperto (`amax / denominatore`). `mxfp8_widen` moltiplica i valori E4M3 per `2^(byte_scala − 127)` per gruppi di 32. `stacked_expert` separa le righe intercalate di gate e up e legge down a parte.

Il punto di partenza sono i coefficienti pubblicati e decodificati. Il riferimento C ordinario usa attivazioni in float. Le misure di qualità si riferiscono a quella esecuzione del checkpoint pubblicato. [Decodifica della sorgente](../../../../src/frontend/nvfp4.c) · [Riferimento C](../../../../src/reference/inkling.c) · [Precisione mista](mixed-precision.md)

## Che cosa misurano il routing e la calibrazione?

Inkling sceglie otto esperti su 128 per applicazione MoE. Nel MoE ordinario in streaming, `weighted_moment` usa gli input inviati all’esperto e pesa ciascuno con il contributo del router elevato a un esponente (default 1). `shrink` combina la stima con un prior comune (default 4.096 token). Gate e up ricevono l’input del router, mentre down usa il risultato intermedio della funzione di gating.

In Inkling, il momento degli input per gate e up è condiviso fra le visite allo stesso layer memorizzato. Down usa il momento identità. Queste statistiche servono ad adattare le tre matrici alla larghezza scelta. [Calibrazione in streaming](../../../../src/quant/experts.c#L69) · [Calibrazione del loop](../../../../src/quant/calibrate.c#L1056)

Separatamente, la sensibilità stima un costo per ogni esperto e larghezza. Un coefficiente per layer avvicina l’errore pesato sull’uscita alla divergenza KL misurata sui dati riservati. La KL misura quanto differiscono le distribuzioni dei token. `unit_options` passa all’allocatore il costo stimato e i byte dell’esperto, arrotondati a 16 KiB.

Un esperto usato poco ma sensibile può mantenere più bit. Nell’allocazione automatica MoE readout ed embedding separato competono a 3 o 4 bit. Le altre proiezioni quantizzate estranee agli esperti usano 4 bit. [Costi e idoneità](../../../../src/analysis/moe.c#L69) · [Protocollo di misura](../../measurements/protocol.md)

## Come si protegge un dominio mantenendo lo stesso budget?

Con `--domain-alloc on`, una nuova misura della sensibilità MoE accumula separatamente l’errore quadratico di uscita di ogni larghezza candidata su inglese, italiano, codice, matematica e ragionamento. Per un esperto mantenuto, ciascun token contribuisce in proporzione al quadrato del suo peso di routing. Per la potatura si confrontano la miscela originale e quella ottenuta dopo l’ingresso dell’esperto sostitutivo. Inkling somma i contributi di tutte le visite allo stesso esperto memorizzato. Il calcolo riusa le uscite già disponibili per la sensibilità complessiva.

Se un dominio ha attivato poche volte un esperto, la stima locale è incerta. L’allocatore la combina con la stima complessiva, dando a quest’ultima un peso equivalente a otto assegnazioni. Prova quindi un piano di larghezze per ciascun dominio, a parità di core ed entro il budget iniziale delle matrici. Adotta un cambiamento solo se scende il costo previsto per il dominio peggiore. Con una tabella storica priva di misure compatibili usa la frequenza di routing come approssimazione. Il piano indica quante larghezze hanno una misura. La ricerca e il controllo nativo indipendente sulla perplexity servono a verificare se il vantaggio previsto si ritrova nel modello intero. [Allocatore](../../../../src/analysis/moe.c) · [Test a parità di byte](../../../../tests/test_domain_alloc.c)

## Una misura interrotta può riprendere?

Con `--sensitivity FILE`, `bits` o `compile` su un MoE con routing misura un layer alla volta. Stampa una riga per layer con i layer completati, il tempo trascorso e una stima del tempo restante, più una riga all’inizio del passaggio di riferimento, della scansione dei layer e dei controlli di qualità. Quando un layer termina, il compilatore scrive in `FILE.partial/` gli errori degli esperti, le coppie di proiezioni, i conteggi di routing e le tabelle per dominio di quel layer, insieme ai codici conservati per i controlli. Ogni file è scritto con un nome temporaneo e poi rinominato. Ognuno porta una chiave costruita da hash del checkpoint, versione della tabella, righe di calibrazione, peso e prior, e impostazioni che cambiano i numeri (rifit del router, larghezze basse, proiezioni, ancora a quattro bit, etichette di dominio). Anche i token principali del teacher sulle righe di controllo sono conservati allo stesso modo.

Dopo un arresto, lo stesso comando ripristina ogni layer i cui file risultano validi. Rieseguiamo il riporto in precisione piena attraverso quei layer senza misurarli e misuriamo gli altri. Un file con un’altra chiave, danneggiato o troncato viene ignorato e il suo layer è misurato di nuovo. La misura di un layer legge solo quel riporto e i propri token, quindi nessun layer dipende da come un altro è stato quantizzato, e tabella, file laterale e piano risultano identici byte per byte a quelli di una esecuzione ininterrotta. La directory viene eliminata quando la tabella è scritta.

La riesecuzione esegue ancora gli esperti in precisione piena dei layer ripristinati, e i controlli di qualità dopo la scansione si rifanno sempre. Le composizioni a ciclo (Inkling) misurano un layer memorizzato in più visite e non conservano risultati parziali. `MODELC_TEST_STOP_AFTER_LAYER=N` termina il processo dopo il salvataggio del layer N; serve solo alla regressione. [Risultati parziali](../../../../src/analysis/moe.c) · [Regressione della ripresa](../../../../tests/check_bits_resume.py)

## Quando sono ammessi P0 e T1?

`MODELC_MOE_LOW` vale `0` di default. `1` offre P0, `2` offre T1 e `3` offre entrambi. Ogni opzione richiede comunque una stima di sensibilità. La graduatoria parte da zero, usa i conteggi del routing di riferimento per ciascun layer e a parità di conteggio ordina per ID. L’allocatore sceglie fra i formati idonei entro il budget. [Impostazioni della compilazione](../../../../src/compile.c#L106) · [Allocazione](../../../../src/analysis/moe.c#L80)

| Formato | Idoneità automatica e rappresentazione nel runtime |
| --- | --- |
| 2/3/4 bit | Le opzioni ordinarie usano la stessa larghezza per gate, up e down di un esperto. |
| P0, potatura | Protegge le posizioni `0..K−1` dalla potatura automatica. L’esperto rimosso non ha pesi nel file e la sua voce è `{0, 0}`. Il router lo esclude prima del top-K. Inkling usa il bias per la selezione, poi normalizza i punteggi sigmoid senza bias degli esperti scelti e applica il fattore di scala del routing. |
| T1, ternario | È disponibile oltre il prefisso residente stimato. Con `MODELC_MOE_PREFIX` a 3 GiB e 24 layer di Inkling, l’esperto a 3 bit allineato occupa 3.244.032 byte, quindi la prima posizione idonea è `floor(3 GiB / (24 × 3.244.032 B)) = 41`. Il file conserva codici a tre valori e la lettura dal tier freddo li espande a 2 bit per il calcolo. |

Il prefisso è una stima per l’allocazione. `write_experts` ordina i blocchi di pesi rimasti per il routing del candidato sui dati di calibrazione e alterna i layer per ciascuna posizione in graduatoria. Il budget di esecuzione determina i blocchi residenti. `MODEL_SKIP` è una politica approssimata separata per gli esperti selezionati che mancano in memoria.

Una tabella `experts` esplicita può scegliere i formati direttamente. Deve conservare abbastanza esperti per il top-K di ogni layer. [Disposizione del file](../../../../src/lower/lower.c#L95) · [Routing nativo](../../../../runtime/tech/moe.c) · [Lettura dal tier freddo](../../../../runtime/native.c#L2526)

## Come viene memorizzato un blocco ternario?

Un codice T1 `0`, `1` o `2` rappresenta `−s`, `0` o `+s`, con `s` pari all’unità della riga per il byte di scala del gruppo. Con `s = 0,125`, i codici `0, 2, 1, 0, 2` valgono `−0,125, +0,125, 0, −0,125, +0,125`. In base tre formano il numero 65. `t1_pack` salva `ceil(256 × 65 / 243) = 69` per queste cinque cifre ternarie, la rappresentazione attesa dal decodificatore vettoriale. [Codifica delle cifre ternarie](../../../../src/quant/quant.c#L1260)

Un gruppo di 4 × 64 coefficienti usa 52 byte di cifre ternarie e quattro byte di scala. Le quattro unità FP16 di riga aggiungono 8 byte una volta per tassello. In lettura i byte di zero tornano al valore fisso `2` e i codici vengono espansi nei normali 72 byte per gruppo a 2 bit. [Impacchettamento e decodifica scalare](../../../../src/quant/quant.c#L1248) · [Decodifica nativa](../../../../runtime/native.c#L2329) · [Test di andata e ritorno](../../../../tests/test_moe_small.c)

## Che cosa ha scelto la build Inkling da 10,91 GB?

Lo schedule conservato della compilazione a 4 GiB, prima del tuning finale, emette **237 P0**, **267 T1**, **233 a 2 bit**, **952 a 3 bit** e **1.383 a 4 bit**. Sono 3.072 posizioni di esperti nei layer memorizzati, di cui 2.835 senza potatura. Il file degli esperti occupa 9.951.903.744 byte. Pesi principali impacchettati ed esperti sommano 10.899.679.488 byte.

Il primo eseguibile collegato con il suo file esperti occupa 10.907.837.344 byte. La build ha offerto entrambe le larghezze ridotte, riusato la sensibilità e lasciato disattivata la ricalibrazione del router. [Misure della compilazione](../../../measurements/evidence.md#compilation-with-constrained-memory) · [Trasformazioni dei pesi](../../../design/weight-transforms.md)

Per una build conservata con `--keep-build DIR`, conta le larghezze in `schedule.h`. Le coppie sono `{offset, bits}` e la larghezza `0` conta una posizione potata. Il report della compilazione completata contiene anche `expert_width_counts` ed `experts` per layer. [Generazione dello schedule](../../../../src/lower/lower.c#L162) · [Generazione del report](../../../../src/compile.c#L434)

```sh
python3 - DIR/schedule.h <<'PY'
from collections import Counter
from pathlib import Path
import re
import sys

text = Path(sys.argv[1]).read_text()
table = text.split('model_experts[MODEL_LAYERS][MODEL_EXPERTS] = {', 1)[1].split('};', 1)[0]
widths = map(int, re.findall(r'\{\s*\d+\s*,\s*(\d+)\s*\}', table))
print(dict(sorted(Counter(widths).items())))
PY
```

In una prova precedente sul quarto di esperti meno usati del layer 8 reale, la KL era circa 0,0027 a 2 bit, 0,0028 in T1 e 0,0038 con P0. I conteggi sopra descrivono un candidato completo. Sulle 90 righe di ricerca C, la perplexity del codice è salita del 5,531%, sopra la soglia del 5%.

La qualità nativa dell’intero modello in prefill e decode ha un gate separato. [Prova di layer e misure della build](../../../measurements/evidence.md) · [Stato del gate nativo](../../../roadmap/inkling.md#ink-gate)

## Che cosa cambia ricalibrando il router?

Il MoE ordinario in streaming la abilita di default. Inkling può abilitarla con `MODELC_MOE_REFIT=1`. Il fit accoppia le attivazioni quantizzate del candidato con i logit del router di riferimento e calcola un solo router condiviso per layer memorizzato con una regressione ridge. Il lowering salva il router adattato in BF16 e conserva il bias di selezione separato. La build da 4 GiB sopra ha usato il router del checkpoint. [Fit e obiettivi](../../../../src/quant/calibrate.c) · [Regressione del router](../../../../src/quant/experts.c) · [Lowering](../../../../src/lower/general.c#L91)

Sul tiny di larghezza 64, arrotondando il lookup nativo dell’embedding a FP16 abbiamo riprodotto tutti i 24.064 valori del riferimento C. A parità d’ingresso il primo RMS pesato differisce al massimo di 7,15×10⁻⁷. La prima proiezione Q coincide bit per bit con un ricalcolo scalare dei prodotti interi e dei piani residui nativi. Le 111 divergenze su 6.016 assegnazioni ricompaiono passando al router C i due diversi ingressi prodotti a monte. Con lo stesso ingresso le scelte coincidono. L’arrotondamento avvicina a zero lo scarto NLL medio, ma peggiora lo scarto assoluto mediano per riga da 0,003751 a 0,006844 nat/token, oltre il limite di 0,002. Il default conserva il lookup nativo originale. [Lookup C](../../../../src/quant/quant.c) · [Lookup nativo](../../../../runtime/native.c) · [Replay del router](../../../../tests/test_inkling_native.c)

## Possiamo usare due precisioni nello stesso esperto?

In un esperto con gate, due matrici proiettano lo stesso ingresso. Il runtime combina i risultati di gate e up e applica la proiezione down. Il layout versione 1 conserva la stessa larghezza affine per gate e up e permette una larghezza diversa per down. Con `{"gate":3,"up":3,"down":4}` ogni peso della proiezione down riceve un bit in più. Il piano dichiara `"expert_projection_version":1`. Gli esperti uniformi conservano il descrittore scalare. Il caricatore verifica i tensori degli esperti nella composizione. Accetta sia gate e up impilati nei layout supportati, sia tre matrici allineate e separate con router softmax. In questo secondo caso lo scorer C trova down dopo due matrici compresse alla larghezza di gate e la decomprime con i suoi bit. Un esperto misto usa NEON o SME, ogni matrice con la propria larghezza, e non il percorso Metal. Gli altri mantengono i backend compatibili. [Formato](../../../../runtime/expert_format.h) · [Piano di esempio](../../../../tests/fixtures/tiny-inkling2-projection.json)

Il blocco di pesi comprende le tre proiezioni ed è allineato a 16 KiB. Cambiando un bit il file può conservare la stessa dimensione oppure crescere di un’intera unità di allineamento. Aggiungendo `--domain-alloc candidates --projection-candidates on` al comando `c2si bits` con checkpoint e budget, si ottengono alternative che occupano gli stessi byte del piano di base. La differenza fra due larghezze scalari, misurata sullo stesso dominio, indica *dove provare* a spostare un bit. Un secondo esperto può cedere un bit su down per compensare l’aumento del primo. La perdita per proiezione si scopre valutando i candidati. [Selezione dei candidati](../../../../src/analysis/moe.c) · [Test di dominio e allineamento](../../../../tests/test_domain_alloc.c)

L’allocatore può scegliere da solo anche queste larghezze miste. Se il modello accetta larghezze per proiezione, offre dodici opzioni in più per esperto: gate e up a *a* bit e down a *b* bit, con *a* ≠ *b* tra 2, 3 e 4, e sei con una matrice ternaria, cioè gate e up ternari con down a 2, 3 o 4 bit, oppure gate e up a 2, 3 o 4 bit con down ternario. `MODELC_MOE_PROJECTION=0` le disattiva; sono attive di default solo per i modelli che accettano il formato versione 1. La misura della sensibilità quantizza ogni matrice una volta per larghezza. Poi ripete l’esperto sui token instradati per ogni coppia, usando quelle matrici, con lo stesso peso di routing al quadrato e la stessa suddivisione per dominio. Servono dodici prodotti down in più per esperto e nessuna nuova quantizzazione. Ogni opzione costa l’errore previsto e i byte dell’estensione allineata. Con gli errori per dominio, un’opzione mista è offerta per un esperto solo se ogni dominio che lo attiva ha un errore misurato per quella coppia, e vale il consueto controllo sul dominio peggiore. La potatura resta per esperto intero. Una coppia ternaria è offerta alle stesse condizioni del ternario per esperto intero: `MODELC_MOE_LOW` lo consente e l’esperto non è fra quelli che il prefisso mappato terrebbe. Il costo delle coppie usa il momento di down dell’esperto in precisione piena, come le larghezze scalari. Il piano elenca ogni esperto misto in `projection_choices` con i byte risparmiati rispetto alla larghezza scalare più stretta a parità di errore, l’errore rispetto alla larghezza scalare più ampia a parità di byte e il dominio peggiore. La tabella delle coppie è salvata nella cache di sensibilità (versione 5) e nel file degli errori per dominio. I file più vecchi vengono misurati di nuovo. [Misura delle coppie](../../../../src/quant/experts.c) · [Allocazione e spiegazione](../../../../src/analysis/moe.c) · [Regressione](../../../../tests/test_domain_alloc.c)

Un piano con almeno una matrice ternaria porta `"expert_projection_version": 2`; i piani senza restano alla versione 1 e identici byte per byte, e un piano versione 1 che nomina una proiezione ternaria viene rifiutato. Nel file degli esperti una matrice ternaria è salvata in base 3, cinque trit per byte, mentre le altre matrici dello stesso esperto mantengono il layout ordinario; ogni estensione resta allineata a 16 KiB. Il runtime espande le matrici ternarie nel layout di calcolo a due bit dentro lo slot, quindi lo slot è dimensionato per l’esperto espanso, e un esperto con una matrice ternaria non entra mai nel prefisso mappato. Questi esperti usano NEON o SME, non Metal. [Formato](../../../../runtime/expert_format.h) · [Lowering](../../../../src/lower/lower.c) · [Test di espansione](../../../../tests/test_expert_unpack.c)

Il binario verifica un record di layout di 40 byte sullo stesso file da cui legge gli esperti. Il record occupa spazio di allineamento già disponibile. Quando serve una pagina aggiuntiva da 16 KiB, il generatore esclude l’alternativa se supera il budget a pari byte. Il record identifica il layout. L’impronta dell’intero contenuto dei pesi è registrata separatamente nel report di build.

Sul tiny con loop, modificando otto esperti su 64 il file completo degli esperti misura ancora 1.048.576 byte. Con NEON lo score coincide usando pesi residenti oppure caricati a richiesta. Su 376 predizioni sintetiche lo scarto da C è −0,018683 nat/token, che diventa −0,003545 con i piani residui delle attivazioni. CPU+SME con la precisione standard arriva a −0,019888, entro il limite di 0,025; era −0,026496 quando gli esperti misti usavano ancora NEON. Con operandi SME int8 e piani residui lo scarto SME passa da −0,008219 a −0,023392, anch'esso entro il limite. Queste prove verificano impacchettamento, dispatch e calcolo. Per scegliere il piano serve ancora il confronto col checkpoint sui cinque domini indipendenti. [Prova nativa](../../../../tests/test_table_native.c) · [CMP-DOMAIN-ALLOC](../../../roadmap/compiler.md#cmp-domain-alloc)

Sul Qwen3 MoE tiny tutti i 16 esperti avevano bit distinti per gate/up e down. Il file degli esperti, incluso l’allineamento, occupava 786.432 byte. Lo scarto NLL massimo tra C e nativo sui pannelli inglese e italiano era 0,000580 nat/token. Prefill e decode passo per passo hanno dato lo stesso punteggio sulla medesima riga. I punteggi e i token greedy sono rimasti identici con tre diversi budget per gli esperti. [Qwen3 MoE](../../../../tests/test_moe_native.c)

### Cosa è successo su Inkling completo?

C2Si ha spostato bit tra le proiezioni down di due esperti e ha ricalibrato i pesi a valle. I due piani contenevano entrambi 10.899.679.488 byte di pesi impacchettati. Sulle 90 righe usate per la selezione, il nuovo piano ha ridotto la perplessità sul codice dello 0,453% rispetto al piano scalare.

Su 64 prompt di codice indipendenti da 512 token, la perplessità in prefill è salita del 4,827% con il piano scalare e del 5,053% con il nuovo piano rispetto al checkpoint pubblicato. Il limite per ciascun dominio era il 5%. Lo scalare ha superato tutte e dieci le verifiche di dominio e modalità. Il piano mirato al codice è stato scartato prima del confronto di velocità tra i due. [Confronto sulle righe di selezione](../../../measurements/inkling-projection-search.json) · [Verifica indipendente](../../../measurements/inkling-projection-gate.json)

---

[Indice](../../README.md) · [Prima · Precisione mista](mixed-precision.md) · [Dopo · Riuso delle matrici](matrix-reuse.md)
