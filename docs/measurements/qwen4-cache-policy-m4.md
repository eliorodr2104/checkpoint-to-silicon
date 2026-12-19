# Qwen4 su M4 · Cache degli esperti e proiezioni miste

18 dicembre 2026. [Registro con controlli, hash e scambi](qwen4-cache-policy-m4.json).
Seguito delle [prove di località](qwen4-locality-m4.md). Il riferimento è il modello installato
`Qwen4-Mixed-16G` con disk5, CPU NEON e ripartizione originale tra prefisso e slot. La prova riguarda gli
esperti del modello principale. Drafter, QSA, riuso tra turni e prefetch sono spenti.

## Decisione

Restano invariati modello, compilatore e runtime di produzione. Le due politiche di cache danno risultati
incostanti. Le proiezioni miste riducono i byte soprattutto a 6 GiB. La riduzione dei gruppi di letture
è molto più piccola. I tempi di attesa dipendono anche da parallelismo e sovrapposizione con il calcolo.

Variazione dei byte richiesti dagli esperti rispetto a LFU con decadimento 0,95. I valori sono rapporti
tra somme sui cinque prompt finali (`hold`). Un valore negativo indica meno byte. Le colonne di decode
usano 240 passi complessivi.

| Variante | 3 GiB | 6 GiB | 8 GiB |
|---|---:|---:|---:|
| A · riuso nel prefill e costo medio per layer | +0,32% | +1,44% | +0,16% |
| A · costo delle letture singole per layer | +0,08% | +0,60% | −0,05% |
| B · slot temporanei | −0,05% | +0,25% | 0,00% |
| A da prefill più B | +0,31% | +1,57% | +0,16% |
| C · priorità ai byte, 61 scambi | −0,48% | −0,84% | −0,22% |
| C · byte per incremento di errore, 728 scambi | **−0,98%** | **−2,26%** | **−0,69%** |

A e B lasciano invariati i byte del prefill. Per C con 728 scambi il dettaglio è il seguente.

| Budget | Prefill, byte | Decode, GB decimali | Gruppi con letture nel decode | Prompt con meno byte nel decode |
|---|---:|---:|---:|---:|
| 3 GiB | −0,74% | 73,030 → 72,317 | 9.536 → 9.523 | 4/5 |
| 6 GiB | −0,81% | 15,789 → 15,431 | 5.887 → 5.853 | 5/5 |
| 8 GiB | −0,87% | 7,780 → 7,726 | 3.741 → 3.739 | 5/5 |

A 6 GiB, i cinque casi vanno da −1,31% a −3,59% di byte. I miss passano da 10.245 a 10.127.
Le letture di esperti con almeno una matrice ternaria salgono da 614 a 625. I byte delle matrici
attivate, contando il ternario espanso a due bit, scendono dello 0,50%. Questo indicatore approssima
il lavoro a cache calda. Non misura cicli CPU. A 3 GiB il caso inglese peggiora dello 0,22%.

## Metodo

Le cinque tracce di calibrazione (`train`) usano i primi 96 ID delle righe 1, 33, 65, 97 e 129 di
`calibration.ids`. I sei prompt esplorativi (`test`) sono gli indici da zero 10, 20, 5, 15, 0 e 11 di
`tools/route_study/prompts.py`. I cinque finali sono 1, 6, 12, 16 e 21, rispettivamente inglese,
italiano, codice, matematica e ragionamento. Per ogni prompt esterno si chiedono 49 token al modello
installato sui primi 48 ID e si conservano i primi 48 generati. Si rifà il percorso su questi ID
fissati con `bench 48`. Ogni traccia comprende un unico prefill da 48 ID e 48 passi di decode.
Sono 40 layer da otto esperti per passo. Le tracce del modello originale restano fisse per ogni variante.

Il replay usa `expert_slots_open`, `count_uses`, `victim_slot_for`, `assign_slot` ed `evict_slot` del
runtime. Lo spazio occupato da ogni lettura include il padding da 16 KiB. Gli slot attivi sono fissati
al valore finale del controllo, rispettivamente 313 su 339, 1.881 su 1.907 e 2.941 su 2.968. Il replay
non riproduce le variazioni di memoria durante la richiesta né la disponibilità asincrona degli slot.
I byte sono quelli richiesti dal runtime. La cache del sistema operativo può cambiare il traffico SSD.

Controlli reali LFU sui casi `train0` e `test10` a ogni budget. In prefill i byte coincidono.
Nel decode lo scarto massimo assoluto per budget è 0,13%, 0,90% e 0,00%. Le catture native richiedono
LRU. Sulle 16 catture a 8 GiB il replay LRU riproduce tutti i byte in prefill e ha uno scarto massimo
dello 0,18% in decode. Nel registro le coppie dei controlli riportano prima il nativo e poi il replay.
Gli scarti osservati non costituiscono un intervallo di confidenza.

- **A** pesa la frequenza con cui un esperto resta in cache. Il primo criterio usa le ripetizioni
  fra token del prefill e il costo medio degli esperti fuori prefisso. Il secondo usa le cinque tracce
  di calibrazione. Attribuisce il costo fisso del gruppo solo alle visite con un unico miss. Entrambi
  riusano la stima del runtime di 0,35 ms per gruppo e 3,4 GB/s. Sono pesi per ordinare gli esperti.
- **B** usa uno slot fisico anche per un esperto occasionale. Se il primo accesso in decode vale meno
  della vittima, lo slot resta riservato per il gruppo corrente e diventa poi libero. Il primo accesso
  può comunque espellere un esperto. A 8 GiB il criterio isolato non interviene nei cinque casi finali.
- **C** scambia fra due esperti dello stesso layer il formato gate/up e down e il relativo spazio
  nel file. La distribuzione dei formati, i byte totali e il pool di slot restano fissi. Sono esclusi
  il prefisso maggiore, gli esperti potati e quelli con meno di 32 usi nella sensibilità. Il destinatario
  del formato più piccolo deve comparire in almeno due tracce di calibrazione, avere più attivazioni
  e non aumentare il costo stimato dei miss in nessuno dei tre budget. Si conserva l'ammissibilità
  del ternario e si evita di aumentarne la quota nell'esperto più attivo. Tutti i 728 scambi
  coinvolgono formati misti e 10 coinvolgono il ternario.

Il punteggio di errore usa le misure locali per dominio di `sens.json.domain-errors`, con la stessa
ponderazione di `attach_domains` per dati bilanciati e i coefficienti per layer di `src/analysis/moe.c`.
La ricerca è greedy, con scambi disgiunti. A incremento massimo nullo non seleziona scambi.
Il limite sperimentale di +0,5% relativo in ogni dominio consente 61 scambi ordinati per risparmio
lordo. Ordinando per risparmio diviso per l'incremento relativo peggiore ne consente 728.
L'incremento finale stimato è fra +0,4989% e +0,5000% nei cinque domini. Il limite è una scelta
esplorativa. Il punteggio non certifica la qualità delle risposte.

Sui sei prompt esplorativi la variante da 728 scambi riduceva le letture di decode dell'1,43%, 3,14%
e 0,76%. Il piano di scambi è rimasto identico per i cinque prompt finali. Un modello ricompilato
potrebbe instradare i token diversamente e avere una diversa distribuzione delle classi di slot.
Per proporlo come stabile servirebbero una verifica di qualità per dominio e misure appaiate
di tempo al primo token, ms/token ed energia su un link separato. Nessun vantaggio di velocità
è dimostrato da questo replay.

## Riproduzione

Dalla radice del progetto su M4, con il modello installato, il relativo staging e il compilatore
già disponibili. La directory temporanea è interna al progetto. Il comando rigenera le catture
e scrive il registro su standard output. Il formato di ogni scambio nel registro è
`[layer, esperto che riceve il formato più piccolo, altro esperto]`, con indici da zero.

```bash
set -eu
export PYTHONPATH="$PWD:$PWD/tools"
export BASE="$PWD/data/builds/qwen4-mixed"
export STG="$BASE/staged-16p0"
export MODEL="$PWD/data/builds/Qwen4-Mixed-16G/model"
python3 -B - <<'PY'
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from tools.measurement.transport import Session

base, stg, model = (Path(os.environ[k]) for k in ("BASE", "STG", "MODEL"))
env = {k:v for k,v in os.environ.items() if not k.startswith(("MODEL_", "QWEN_"))}
with tempfile.TemporaryDirectory(dir="build") as root:
    w = Path(root).resolve()
    env.update(MODEL_MEMORY="8G", MODEL_KV="5", MODEL_KV_SPILL=str(w), MODEL_DRAFT="0",
               MODEL_REUSE="0", MODEL_PREFILL="neon", MODEL_DECODE="cpu", MODEL_QSA="0",
               MODEL_SKIP="0", MODEL_PREFETCH="0", MODEL_PLE_PREFETCH="0", MODEL_SME_DECODE="0")
    subprocess.run(["xcrun","clang","-O3","-mcpu=native","-fblocks","-ffp-contract=off",
                    "-Wl,-dead_strip","-I.","-I"+str(stg/"lowered"),"tools/route_study/cache.c",
                    "-o",w/"sim"], check=True)
    subprocess.run([sys.executable,"-B","tools/route_study/prompts.py","data/corpora",
                    str(model)+".tokenizer.json","build/c2si",w/"prompts.in"], check=True, stdout=sys.stderr)
    prompts = (w/"prompts.in").read_text().splitlines()[1::2]
    cal = (stg/"cohorts/calibration.ids").read_text().splitlines()
    def ids(row, n):
        return list(map(int,row.split()[1:n+1]))
    rows = {f"train{i}":ids(cal[i],96) for i in [0,32,64,96,128]}
    for group, indices in [("test",[10,20,5,15,0,11]),("hold",[1,6,12,16,21])]:
        for i in indices:
            prompt = ids(prompts[i],48)
            with Session(model,env=env) as session:
                rows[group+str(i)] = prompt + session.request(prompt,49)["tokens"][:48]
    def bench(name, output, **settings):
        data = (w/(name+".ids")).read_bytes()
        result = subprocess.run([model,"bench","48"],env=env|settings,input=data,stdout=subprocess.PIPE,check=True)
        (w/output).write_bytes(result.stdout)
    for name,row in rows.items():
        assert len(row) == 96
        (w/(name+".ids")).write_text(" ".join(map(str,[len(row),*row]))+"\n")
        bench(name,name+".metrics",MODEL_DECAY="0",MODEL_BENCH_ROUTES=str(w/(name+".bin")))
    for mem in ("3G","6G","8G"):
        bench("train0",mem+".json",MODEL_MEMORY=mem)
        bench("test10",mem+".check",MODEL_MEMORY=mem)
    subprocess.run([sys.executable,"-B","tools/route_study/cache.py",w/"sim",stg/"lowered/schedule.h",w,
                    "--prompt","48","--plan",base/"plan-16p0.json","--sens",base/"sens.json"],check=True)
PY
```
