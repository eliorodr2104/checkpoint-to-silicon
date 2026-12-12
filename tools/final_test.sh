#!/bin/bash
# final_test.sh: il test unico su Qwen4-Mixed-16G (M4, 16 GB). Lancialo quando il Mac e' libero.
#
#   tools/final_test.sh                       tutto (circa 60-75 minuti, RAM del modello mai oltre 10 GiB)
#   MODELC_METAL_HYBRID=1 MODELC_METAL_ARCH=applegpu_g16g tools/final_test.sh --steps link,check,kernels,numerics  # Go/no-go B
#   tools/final_test.sh --steps matrix,profile   solo alcuni passi (link,matrix,check,profile,membw,computepeak,kernels,numerics,capture,energy,analyze)
#   tools/final_test.sh --steps link,numerics    quanto i logit dell'ultima posizione del prompt di ogni variante del prefill si discostano dal default, con il NEON come scala (circa 12 minuti)
#   tools/final_test.sh --steps link,membw,computepeak,kernels   tetti di banda e di calcolo della CPU, profilo per kernel e prefill SME/NEON/GPU/split/hybrid (circa 50 minuti)
#   tools/final_test.sh --steps link,matrix --mem 10G --rounds 2   solo il matrix a 10G, ABBA ripetuto due volte (circa 15 minuti)
#   tools/final_test.sh --keep                non cancella il build linkato alla fine
#   tools/final_test.sh --selftest            prova analisi, membw e kernels su dati sintetici e binari finti (nessun modello, pochi secondi)
#
# Passi: link (binario fuso) > matrix (6/8/10 GiB, 5 configurazioni in ABBA) > profile (dove vanno i 35 ms di calcolo)
#        > membw (tetto di lettura della CPU in GB/s, tools/membw.c, circa 2 minuti, nessun modello)
#        > computepeak (tetto di calcolo della CPU in GFLOP/s, NEON e SME, tools/computepeak.c, circa 3 minuti, nessun modello)
#        > kernels (per classe di kernel: ms/token, MB/token, GB/s, % del tetto; prefill SME contro NEON a 64/512/2000 token con % del
#          tetto di calcolo e dove va il tempo fuori dai kernel; poi prefill cpu/neon/gpu/split/hybrid a 512/2000/4096 token con token e energia)
#        > numerics (logit dopo il prefill di prompt da 512 e 2000 token in 5 domini: default, NEON e ogni interruttore di FLAG_ARMS, 'h', 's' e '4' sono il vecchio default; max |diff|, KL, top-1)
#        > capture (rotte degli esperti per gli studi offline) > energy (NEON/SME e thread, joule per token, senza sudo)
#        > analyze (prefisso su traccia e miss per profondita' di layer, dal file di rotte)
# Risultati: build/final-test/<data>/ (report.md, *.json, routes.bin). build/ e' ignorata da git.
# Durante la misura non usare il Mac: se e' occupato lo script aspetta (fino a 4 minuti per corsa) e poi segna la corsa RUMOROSA.
# Termica: ogni corsa registra il limite di velocita della CPU (pmset -g therm, senza sudo); sotto il 100% la corsa e RUMOROSA e prima
# della corsa successiva lo script aspetta (fino a 10 minuti) che il Mac si raffreddi.

set -u -o pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
MC=/Users/mac/Projects/Personal/active/modelc
STG=$MC/data/builds/qwen4-mixed/staged-16p0
WORK=$STG/finaltest
CORPORA=$MC/data/corpora
BF16=$MC/data/models/qwen4-35b-a3b
STAMP=$(date +%Y%m%d-%H%M)
OUT=$REPO/build/final-test/$STAMP
STEPS=link,matrix,profile,membw,computepeak,kernels,capture,energy,analyze
KEEP=0
SELFTEST=0
while [ $# -gt 0 ]; do
  case $1 in
    --steps) STEPS=$2; shift ;;
    --keep) KEEP=1 ;;
    --mem) FT_MEMS=$2; shift ;;       # solo queste memorie per il passo matrix, es. --mem 10G
    --rounds) FT_ROUNDS=$2; shift ;;  # quante volte ripetere l'ordine ABBA (default 1)
    --selftest) SELFTEST=1 ;;
    -h|--help) sed -n 2,21p "$0"; exit 0 ;;
    *) echo "opzione sconosciuta: $1"; exit 2 ;;
  esac
  shift
done
if [ "$SELFTEST" = 1 ]; then
  mkdir -p "$REPO/build"
  OUT=$(mktemp -d "$REPO/build/selftest.XXXXXX") || exit 1
fi
mkdir -p "$OUT"
START=$(date +%s)
say() { printf '\n\033[1m%s\033[0m\n' "$*"; }
has() { case ",$STEPS," in *",$1,"*) return 0 ;; esac; return 1; }

# ---------------------------------------------------------------- python: misure, riepiloghi, analisi
cat > "$OUT/ft.py" <<'PY'
#!/usr/bin/env python3
import array, collections, json, math, mmap, os, re, struct, subprocess, sys, threading, time

BIN = os.environ.get('FT_BIN', '')
OUT = os.environ['FT_OUT']
WORK = os.environ.get('FT_WORK', '')
ENERGY = os.environ.get('FT_ENERGY', '')
MEMBW = os.environ.get('FT_MEMBW', '')
COMPUTEPEAK = os.environ.get('FT_COMPUTEPEAK', '')
PMSET = os.environ.get('FT_PMSET', 'pmset')
PRESSURE = {1: 'normale', 2: 'AVVISO', 4: 'CRITICA'}
BASE = dict(MODEL_PREFETCH='0', MODEL_DRAFT='0', MODEL_LOCK='0')
MTPBASE = dict(MODEL_PREFILL='neon', MODEL_DECODE='cpu', MODEL_GENERATED_Q4='0', MODEL_SKIP='0', MODEL_REUSE='0', MODEL_KV='0')


def log(msg): print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def report(text):
    print(text, flush=True)
    with open(f'{OUT}/report.md', 'a') as f: f.write(text + '\n')


def cpu_busy():
    out = subprocess.run(['top', '-l', '2', '-n', '0', '-s', '1'], capture_output=True, text=True).stdout
    idle = re.findall(r'([\d.]+)% idle', out)
    return 100 - float(idle[-1]) if idle else 0.0


def thermal():
    """The CPU's thermal state without sudo: `pmset -g therm` CPU_Speed_Limit (100: none recorded), CPU_Scheduler_Limit,
    CPU_Available_CPUs, and low power mode from `pmset -g`. A limit under 100 or fewer CPUs than the machine has: throttled."""
    def pm(*args):
        try: return subprocess.run([PMSET, *args], capture_output=True, text=True, timeout=20).stdout
        except (OSError, subprocess.SubprocessError): return ''
    out = pm('-g', 'therm')
    num = lambda k, d: int(m.group(1)) if (m := re.search(rf'{k}\s*=\s*(\d+)', out)) else d
    lp = re.search(r'lowpowermode\s+(\d)', pm('-g'))
    return dict(limit=num('CPU_Speed_Limit', 100), sched=num('CPU_Scheduler_Limit', 100), cpus=num('CPU_Available_CPUs', 0),
                lowpower=int(lp.group(1)) if lp else 0)


def throttled(s): return s.get('limit', 100) < 100 or s.get('sched', 100) < 100 or bool(s.get('lowpower')) or s.get('limit_min', 100) < 100


def cool(limit=600):
    """Waits for the CPU speed limit to go back to 100 (a minute of quiet at least once it has been seen). Returns True if it did not."""
    t = time.time()
    if not throttled(thermal()): return False
    while throttled(thermal()):
        if time.time() - t > limit: return True
        log(f'CPU sotto limite termico (limite {thermal()["limit"]}%): aspetto che si raffreddi...')
        time.sleep(15 if not os.environ.get('FT_FAKE') else 0.01)
    return False


def sysinfo():
    if os.environ.get('FT_FAKE'): return dict(load=0, free=80, swap=0, level=1, **thermal())
    free = re.search(r'free percentage: (\d+)%', subprocess.run(['memory_pressure', '-Q'], capture_output=True, text=True).stdout)
    swap = re.search(r'used = ([\d.]+)M', subprocess.run(['sysctl', '-n', 'vm.swapusage'], capture_output=True, text=True).stdout)
    lvl = subprocess.run(['sysctl', '-n', 'kern.memorystatus_vm_pressure_level'], capture_output=True, text=True).stdout.strip()
    return dict(load=os.getloadavg()[0], free=int(free.group(1)) if free else -1, swap=float(swap.group(1)) if swap else 0.0,
                level=int(lvl or 1), **thermal())


def fmt(s): return f"carico {s['load']:.1f} | RAM libera {s['free']}% | swap {s['swap']:.0f} MB | pressione {PRESSURE.get(s['level'], s['level'])} | limite CPU {s['limit']}%{' LOW POWER' if s['lowpower'] else ''}"


def calm(limit=240):
    """Waits for the CPU to be quiet (<25% busy) and not under a thermal limit. Returns (sysinfo, noisy)."""
    if os.environ.get('FT_FAKE'):
        hot = cool()
        return sysinfo(), hot
    t = time.time()
    while True:
        busy = cpu_busy()
        if busy < 25:
            hot = cool()
            return sysinfo(), hot
        if time.time() - t > limit: return sysinfo(), True
        log(f'Mac occupato (CPU {busy:.0f}%): aspetto che si liberi...')
        time.sleep(15)


def gib(mem):
    n = float(re.match(r'[\d.]+', mem).group())
    return n if mem.upper().endswith('G') else n / 1024 if mem.upper().endswith('M') else n / 2**30


def run_serve(env, request, label, wrap=(), timeout=2400):
    mem = env.get('MODEL_MEMORY', '8G')
    if gib(mem) > 10: sys.exit(f'MODEL_MEMORY={mem}: oltre 10G non permesso')
    s0, noisy = calm()
    full = dict(os.environ)
    for switch in ('MODEL_METAL_SHARED', 'MODEL_METAL_HYPER', 'MODEL_METAL_BF16_TILED'):
        full.pop(switch, None)
    full.update(env)
    stop = threading.Event()
    low = [s0['limit']]  # the lowest CPU speed limit seen during the run (polled every 10 s)

    def beat():
        n = 0
        while not stop.wait(10):
            low[0] = min(low[0], thermal()['limit'])
            n += 1
            if n % 3 == 0: log(f'   ... {label} in corso | {fmt(sysinfo())}')
    threading.Thread(target=beat, daemon=True).start()
    t = time.time()
    try:
        r = subprocess.run([*wrap, BIN, 'serve'], input=request, capture_output=True, text=True, env=full, timeout=timeout)
    finally:
        stop.set()
    s1 = sysinfo()
    s1['limit_min'] = min(low[0], s1['limit'])
    noisy = noisy or (s1['level'] >= 2 and s1['level'] > s0['level']) or s1['swap'] - s0['swap'] > 300 or throttled(s0) or throttled(s1)
    if throttled(s1): log(f'    CPU sotto limite termico a fine corsa (limite {s1["limit"]}%, minimo {s1["limit_min"]}%): corsa RUMOROSA, il prossimo calm() aspetta')
    return r, time.time() - t, s0, s1, noisy


def parse(stdout):
    reqs, toks = [], []
    for line in stdout.split('\n'):
        if line.startswith('TOKEN '): toks.append(int(line.split()[1]))
        elif line.startswith('METRICS'):
            reqs.append(dict(tokens=toks, m=json.loads(line[8:])))
            toks = []
    return reqs


def prompts():
    lines = open(f'{WORK}/prompts.in').read().split('\n')
    return [lines[2 * i + 1] for i in range(len(lines) // 2)]


def request(indices, steps=128):
    p = prompts()
    return ''.join(f'generate {steps}\n{p[i]}\n' for i in indices)


def summarize_run(reqs):
    rows = []
    for q in reqs:
        m, n = q['m'], len(q['tokens'])
        de = m.get('decode_experts', {})
        rows.append(dict(n=n, ms=m['decode_ms'], tok_s=1000 * n / m['decode_ms'], misses=de.get('misses', 0), wait_ms=de.get('wait_ms', 0),
                         steps=m.get('decode_steps', n), accepted=m.get('accepted_drafts'), head_ms=m.get('head_ms'),
                         prefill_ms=m.get('prefill_ms')))
    warm = rows[1:]
    return dict(rows=rows, all_tok_s=1000 * sum(r['n'] for r in rows) / sum(r['ms'] for r in rows),
                warm_tok_s=1000 * sum(r['n'] for r in warm) / sum(r['ms'] for r in warm),
                misses_per_token=sum(r['misses'] for r in warm) / max(1, sum(r['n'] for r in warm)),
                wait_ms_per_token=sum(r['wait_ms'] for r in warm) / max(1, sum(r['n'] for r in warm)),
                tokens=[t for q in reqs for t in q['tokens']], peak_rss_gb=max(q['m'].get('peak_rss_bytes', 0) for q in reqs) / 2**30)


# ------------------------------------------------------------------ matrix
def matrix():
    arms = [('A', 'vecchio: meta slot, slot fissi', dict(MODEL_EXPERT_COMPACT='0')),
            ('B', '3/4 slot, slot fissi', dict(MODEL_EXPERT_COMPACT='0')),
            ('C', '3/4 slot, taglia variabile (nuovo default)', {}),
            ('E', 'C con le impostazioni MTP, senza bozze (controllo)', dict(MTPBASE)),
            ('D', 'C + MTP, 1 bozza', dict(MTPBASE, MODEL_MTP='1', MODEL_DRAFT='1'))]
    report('\n## Matrice: slot e prefisso, taglia variabile, MTP (4 richieste da 128 token per corsa; tok/s sulle ultime 3, cache calda)\n')
    allres = {}
    for mem in os.environ.get('FT_MEMS', '8G,6G,10G').split(','):
        log(f'--- {mem}: lettura di budget e dimensione slot')
        r, *_ = run_serve(dict(BASE, MODEL_MEMORY=mem), request([0], 2), f'probe {mem}')
        probe = parse(r.stdout)
        if not probe:
            log(f'    ERRORE: la lettura del budget a {mem} non ha dato METRICS, salto {mem}. stderr: {r.stderr[-300:]}')
            continue
        # expert_slot_bytes in METRICS is the whole slot region, not one slot: the largest slot is 1687552 B.
        budget, slot = probe[0]['m']['expert_budget_bytes'], 1687552
        half = int(budget / 2 / slot)
        log(f'    budget {budget / 1e9:.2f} GB, slot {slot} B, meta = {half} slot')
        order = [a[0] for a in arms]
        order = (order + order[::-1]) * int(os.environ.get('FT_ROUNDS', '1'))
        by = {a[0]: a for a in arms}
        res = collections.defaultdict(list)
        for i, key in enumerate(order, 1):
            _, name, extra = by[key]
            env = dict(BASE, MODEL_MEMORY=mem, **extra)
            if key == 'A': env['MODEL_SLOTS'] = str(half)
            log(f'{mem} corsa {i}/{len(order)}: {key} {name}')
            r, secs, s0, s1, noisy = run_serve(env, request([0, 0, 6, 12]), f'{mem} {key}')
            reqs = parse(r.stdout)
            if len(reqs) != 4:
                log(f'    ERRORE: {len(reqs)} risposte, stderr: {r.stderr[-300:]}')
                continue
            s = summarize_run(reqs)
            s.update(noisy=noisy, secs=secs, sys_before=s0, sys_after=s1, slots=reqs[0]['m'].get('expert_slots'),
                     prefix_gb=reqs[0]['m'].get('expert_prefix_bytes', 0) / 1e9)
            res[key].append(s)
            with open(f'{OUT}/matrix_runs.jsonl', 'a') as f:  # kept run by run: a crash later must not lose finished runs
                f.write(json.dumps(dict(mem=mem, arm=key, **{x: y for x, y in s.items() if x != 'tokens'})) + '\n')
            log(f'    {s["warm_tok_s"]:.2f} tok/s (tutte: {s["all_tok_s"]:.2f}) | miss/token {s["misses_per_token"]:.1f} | '
                f'slot {s["slots"]} | picco RSS {s["peak_rss_gb"]:.1f} GB | {fmt(s1)}{"  <-- RUMOROSA" if noisy else ""}')
        allres[mem] = {k: [{x: y for x, y in v.items() if x != 'tokens'} for v in vs] for k, vs in res.items()}
        ref = next((res[k][0]['tokens'] for k in 'ABCE' if res.get(k)), None)
        same_abc = all(v['tokens'] == ref for k in 'ABCE' for v in res.get(k, []))
        same_de = all(v['tokens'] == res['E'][0]['tokens'] for v in res.get('D', [])) if res.get('E') and res.get('D') else None
        base = sum(v['warm_tok_s'] for v in res['A']) / max(1, len(res['A'])) if res.get('A') else 0
        report(f'### {mem}  (budget {budget / 1e9:.2f} GB, meta = {half} slot di {slot / 1e6:.2f} MB)\n')
        report('| configurazione | tok/s | vs vecchio | miss/token | attesa SSD ms/token | slot | prefisso GB | picco RSS GB | corse rumorose |')
        report('|---|---|---|---|---|---|---|---|---|')
        for key, name, _ in arms:
            vs = res.get(key, [])
            if not vs: continue
            avg = lambda f: sum(f(v) for v in vs) / len(vs)
            t = avg(lambda v: v['warm_tok_s'])
            spread = max(v['warm_tok_s'] for v in vs) - min(v['warm_tok_s'] for v in vs)
            report(f'| {key} {name} | {t:.2f} (±{spread / 2:.2f}) | {f"{100 * (t / base - 1):+.1f}%" if base else "n/d"} | {avg(lambda v: v["misses_per_token"]):.1f} | '
                   f'{avg(lambda v: v["wait_ms_per_token"]):.1f} | {vs[0]["slots"]} | {vs[0]["prefix_gb"]:.2f} | {max(v["peak_rss_gb"] for v in vs):.1f} | '
                   f'{sum(v["noisy"] for v in vs)}/{len(vs)} |')
        report(f'\nToken identici: A=B=C=E {same_abc}; D=E {same_de}. "vs vecchio" confronta con A; D va confrontata con E (stesse impostazioni).\n')
    json.dump(allres, open(f'{OUT}/matrix.json', 'w'), indent=1)


# ------------------------------------------------------------------ profile
def profile():
    report('\n## Profilo del decode a 8G (dove vanno i millisecondi di un token)\n')
    for mode in ('1', 'detail'):
        log(f'profilo MODEL_PROFILE={mode}')
        r, *_ = run_serve(dict(BASE, MODEL_MEMORY='8G', MODEL_PROFILE=mode), request([0, 0]), f'profile {mode}')
        lines = [l for l in r.stderr.split('\n') if l.startswith('profile:')]
        open(f'{OUT}/profile_{mode}.txt', 'w').write('\n'.join(lines))
        keep = [l for l in lines if re.search(r'profile: (token|detail|\d+ decoded)', l)]
        report(f'MODEL_PROFILE={mode}, {len(lines)} righe in profile_{mode}.txt. Righe chiave:\n')
        report('```\n' + '\n'.join(keep[:40]) + '\n```')


# ------------------------------------------------------------------ membw
def membw():
    """tools/membw.c: read-only DRAM bandwidth of the CPU for 1..N threads, sequential and in 1.44 MB chunks. Writes membw.json."""
    report('\n## Tetto di lettura della CPU (tools/membw.c, nessun modello, regione di 1 GiB)\n')
    s0, noisy = calm()
    log('membw: circa 2 minuti, 1..N thread, seq e chunked da 1.44 MB')
    stop = threading.Event()

    def beat():
        while not stop.wait(30): log(f'   ... membw in corso | {fmt(sysinfo())}')
    threading.Thread(target=beat, daemon=True).start()
    try:
        r = subprocess.run([MEMBW, '--seconds', '1.5', '--reps', '3'], capture_output=True, text=True, timeout=900)
    finally:
        stop.set()
    s1 = sysinfo()
    noisy = noisy or s1['level'] >= 2
    open(f'{OUT}/membw.txt', 'w').write(r.stdout)
    cells = collections.defaultdict(dict)
    for m in re.finditer(r'^MEMBW mode=(\w+) threads=(\d+) gbps=([\d.]+)$', r.stdout, re.M):
        cells[m.group(1)][int(m.group(2))] = float(m.group(3))
    top = re.search(r'^MEMBW_CEILING gbps=([\d.]+) mode=(\w+) threads=(\d+)$', r.stdout, re.M)
    if not cells or not top:
        report(f'ERRORE: membw non ha dato risultati ({r.stderr[-200:]})')
        return
    out = dict(ceiling=float(top.group(1)), mode=top.group(2), threads=int(top.group(3)), cells=cells, noisy=noisy)
    json.dump(out, open(f'{OUT}/membw.json', 'w'), indent=1)
    report('| thread | seq GB/s | chunked 1.44 MB GB/s |\n|---|---|---|')
    for t in sorted(cells['seq']): report(f'| {t} | {cells["seq"][t]:.1f} | {cells["chunked"].get(t, 0):.1f} |')
    report(f'\n**Tetto: {out["ceiling"]:.1f} GB/s** ({out["mode"]}, {out["threads"]} thread){"  (CORSA RUMOROSA: il tetto vero e piu alto)" if noisy else ""}. '
           'Il teorico della DRAM e 120 GB/s; questo e quanto le CPU riescono a leggere davvero (sola lettura, NEON). '
           f'Dati grezzi in membw.txt. {fmt(s1)}')


def ceilings(threads):
    """(absolute ceiling, best at `threads` threads) in GB/s from this invocation's membw step, or (None, None)."""
    try: m = json.load(open(f'{OUT}/membw.json'))
    except OSError: return None, None
    at = [v[str(threads)] for v in m['cells'].values() if str(threads) in v]
    return m['ceiling'], max(at) if at else m['ceiling']


# ------------------------------------------------------------------ computepeak
def computepeak():
    """tools/computepeak.c: GFLOP/s ceilings of NEON (USDOT, SDOT, FP16, FP32) and SME (s8, s16, f32 with the expert and dense
    tile shapes), 1..N threads, out of cache-resident weights. Writes computepeak.json (the kernels step reads it)."""
    report('\n## Tetto di calcolo della CPU (tools/computepeak.c, nessun modello)\n')
    s0, noisy = calm()
    log('computepeak: circa 3 minuti, NEON e SME, 1..N thread')
    stop = threading.Event()

    def beat():
        while not stop.wait(30): log(f'   ... computepeak in corso | {fmt(sysinfo())}')
    threading.Thread(target=beat, daemon=True).start()
    try:
        r = subprocess.run([COMPUTEPEAK, *os.environ.get('FT_COMPUTEPEAK_ARGS', '--seconds 0.2 --reps 2').split()], capture_output=True, text=True, timeout=1500)
    finally:
        stop.set()
    s1 = sysinfo()
    noisy = noisy or s1['level'] >= 2 or throttled(s1)
    open(f'{OUT}/computepeak.txt', 'w').write(r.stdout)
    peaks = {m.group(2): dict(gflops=float(m.group(1)), threads=int(m.group(3)), shape=m.group(4), m=int(m.group(5)))
             for m in re.finditer(r'^COMPUTE_PEAK gflops=([\d.]+) kind=(\w+) threads=(\d+) shape=(\w+) m=(\d+)$', r.stdout, re.M)}
    shapes = [(m.group(1), m.group(2), int(m.group(3)), float(m.group(4)), int(m.group(5)))
              for m in re.finditer(r'^COMPUTE_SHAPE kind=(\w+) shape=(\w+) m=(\d+) gflops=([\d.]+) threads=(\d+)$', r.stdout, re.M)]
    if not peaks:
        report(f'ERRORE: computepeak non ha dato risultati ({r.stderr[-200:]})')
        return
    json.dump(dict(peaks=peaks, shapes=shapes, noisy=noisy), open(f'{OUT}/computepeak.json', 'w'), indent=1)
    report('| tipo | picco GFLOP/s | thread | dove |\n|---|---|---|---|')
    for k, v in peaks.items():
        where = v['shape'] + (' M=%d' % v['m'] if v['m'] else '')
        report(f'| {k} | {v["gflops"]:.0f} | {v["threads"]} | {where} |')
    if shapes:
        report('\nSME per forma e token per esperto M (GFLOP/s utili sul numero di thread migliore; un tile e largo 32 token, M=16 ne paga 32):\n')
        report('| tipo | forma | M | GFLOP/s | thread |\n|---|---|---|---|---|')
        for k, sh, m, g, t in shapes: report(f'| {k} | {sh} | {m} | {g:.0f} | {t} |')
    report(f'\nTetti usati dal passo kernels: SME = sme_s16 (il default del percorso a pannelli) e, tra parentesi, sme_s8 (percorso stretto, esperti fusi); '
           f'NEON = USDOT (formati a bit) e, tra parentesi, SDOT (formati a tabella); prodotti BF16 = fma_f32.'
           f'{"  (CORSA RUMOROSA)" if noisy else ""} Dati grezzi in computepeak.txt. {fmt(s1)}')


def compute_peaks():
    try: return json.load(open(f'{OUT}/computepeak.json'))['peaks']
    except (OSError, KeyError): return None


def peak_text(name, arm, gflops, peaks):
    """The kernel's rate as a percentage of the matching compute ceiling: "NN% (MM%)", or "-" without one."""
    if not peaks or not gflops: return '-'
    cls, _, layout = name.partition(':')
    gemm = cls in ('expert_gate_up', 'expert_down', 'attn_qkv', 'attn_o', 'linear_proj', 'ffn_gate_up', 'ffn_down', 'lm_head')
    pct = lambda kind: f'{100 * gflops / peaks[kind]["gflops"]:.0f}%' if kind in peaks else '-'
    if layout == 'bf16' or cls in ('router', 'hyper', 'ple', 'indexer', 'shared_gate_up', 'shared_down', 'attn_aux', 'loop_message'):
        return pct('neon_fma_f32')
    if not gemm: return '-'
    if arm == 'S': return f'{pct("sme_s16")} ({pct("sme_s8")})'
    return f'{pct("neon_usdot_i8")} ({pct("neon_sdot_i8")})'


# ------------------------------------------------------------------ kernels
KLENS = (64, 512, 2000)
PLENS = tuple(int(x) for x in os.environ.get('FT_PREFILL_LENS', '512,2000,4096').split(','))
# Prefill and decode switches ('h', 's' and '4' are on by default and change the numbers (other order of sums): their arm is the off switch, the old NEON default; 'e', 'd', 'o', 'r', 'p', 't', 'a', 'm', 'f' and 'l' are on by default and bit-identical: their arm is the off switch, the old behaviour): key, name, environment. The kernels step measures each against the
# default (S) in ABBA, with the profile on (per kernel) and off (prefill seconds and the first tokens); the check step compares their tokens
# with the default's. A new switch is added here and nowhere else.
FLAG_ARMS = (('h', 'hyper su NEON, come prima', dict(MODEL_SME_HYPER='0')),
             ('s', 'esperto condiviso su NEON, come prima', dict(MODEL_SME_SHARED='0')),
             ('4', 'proiezione di ingresso DeltaNet a quattro matrici su NEON, come prima', dict(MODEL_SME_DELTA4='0')),
             ('e', 'passi elementwise su main, come prima', dict(MODEL_ELEMENTWISE='0')),
             ('d', 'scansione DeltaNet diretta a un\'unita per thread, come prima', dict(MODEL_DELTANET_HEAD_UNITS='0')),
             ('o', 'esperto condiviso dopo gli esperti instradati, come prima', dict(MODEL_SHARED_OVERLAP='0')),
             ('r', 'selezione del router sul thread principale e scansione delle rotte per esperto, come prima', dict(MODEL_ROUTE_LISTS='0')),
             ('p', 'letture PLE un blocco alla volta con main in attesa, come prima', dict(MODEL_PLE_PIPELINE='0')),
             ('t', 'prodotto del router del decode in quattro compiti, come prima', dict(MODEL_ROUTER_TASKS='0')),
             ('a', 'attivazioni SME preparate di nuovo per ogni esperto, come prima', dict(MODEL_SME_ACT_REUSE='0')),
             ('m', 'unione dei chunk dell\'attenzione sul thread principale, come prima', dict(MODEL_ATTN_MERGE_POOL='0')),
             ('f', 'lettura hyper del decode con prodotto up, sigmoide e somma in passi separati, come prima', dict(MODEL_HYPER_FUSE='0')),
             ('l', 'operandi int16 SME convertiti con aritmetica per ogni peso, come prima', dict(MODEL_SME_S16_LUT='0')),
             )
flag_env = lambda env: ' '.join(f'{a}={b}' for a, b in env.items())
# Independent branches use their own switches. No legacy projections or routed work on Metal.
GO_B_ARMS = (
    ('GS', 'condiviso GPU, instradati CPU, hyper NEON', dict(MODEL_PREFILL='hybrid', MODEL_HYBRID_OPS='0', MODEL_METAL_SHARED='1', MODEL_SME_HYPER='0')),
    ('GSH', 'condiviso GPU, instradati CPU, hyper SME', dict(MODEL_PREFILL='hybrid', MODEL_HYBRID_OPS='0', MODEL_METAL_SHARED='1', MODEL_SME_HYPER='1')),
    ('GH', 'hyper GPU, condiviso SME, instradati CPU', dict(MODEL_PREFILL='hybrid', MODEL_HYBRID_OPS='0', MODEL_METAL_HYPER='1', MODEL_SME_SHARED='1')),
)
METAL_ARMS = (('G', 'gpu', dict(MODEL_PREFILL='gpu')), ('P', 'split', dict(MODEL_PREFILL='split')),
              ('H', 'hybrid', dict(MODEL_PREFILL='hybrid', MODEL_HYBRID_OPS='4')),
              ('E', 'hybrid esperti', dict(MODEL_PREFILL='hybrid', MODEL_HYBRID_OPS='16')),
              ('B', 'hybrid BF16 + esperti', dict(MODEL_PREFILL='hybrid', MODEL_HYBRID_OPS='20'))) + GO_B_ARMS
PREFILL_ARMS = (('S', 'cpu (SME, il default)', dict(MODEL_PREFILL='cpu')), ('N', 'neon', dict(MODEL_PREFILL='neon'))) + METAL_ARMS + tuple(
                (k, f'cpu + {name} ({flag_env(env)})', dict(MODEL_PREFILL='cpu', **env)) for k, name, env in FLAG_ARMS)


def metal_failure(env, requests):
    mode = env.get('MODEL_PREFILL')
    if mode not in ('gpu', 'split', 'hybrid'): return ''
    if not requests: return 'nessuna risposta'
    mask = int(env.get('MODEL_HYBRID_OPS', 0))
    branch = 'shared' if env.get('MODEL_METAL_SHARED') == '1' else 'hyper' if env.get('MODEL_METAL_HYPER') == '1' else None
    if branch: mask |= 256 if branch == 'shared' else 512
    for req in requests:
        m = req['m']
        if m.get('metal_fallback_reason'): return m['metal_fallback_reason']
        if not m.get('metal_available'): return 'questa build non ha un percorso GPU'
        if m.get('metal_requested_backend') != mode or m.get('metal_executed_backend') != mode:
            return 'backend diverso'
        if m.get('metal_dispatches', 0) <= 0 or m.get('metal_commands', 0) <= 0: return 'nessun lavoro Metal'
        if mask and (m.get('metal_requested_mask') != mask or m.get('metal_executed_mask') != mask):
            return 'copertura parziale'
        if branch and (m.get('metal_op_coverage', {}).get(branch, 0) <= 0 or m.get('metal_op_fallbacks', {}).get(branch) != 0):
            return f'{branch} senza copertura completa'
    return ''


PTOKENS = 32  # generated tokens compared across the prefill arms
KSTEPS = 96


def tokenize(text):
    out = subprocess.run([os.environ['FT_C2SI'], 'tokenize', f'{WORK}/model.tokenizer.json', '--segments', '-'],
                         input=json.dumps([{'text': text, 'control': False}]), capture_output=True, text=True, check=True).stdout.split()
    return out[1:1 + int(out[0])]


def kernel_prompt(n):
    """A prompt line (count, then ids) of n tokens: the start of a wiki test slice, tokenized with the model's tokenizer."""
    if os.environ.get('FT_FAKE'): return f'{n} ' + ' '.join(str(1000 + i * 17 % 5000) for i in range(n))
    text = open(f'{os.environ["FT_CORPORA"]}/wiki-test.txt', errors='ignore').read()[20000:20000 + 48000]
    ids = tokenize(text)
    if len(ids) < n: sys.exit(f'kernels: il testo da {len(text)} caratteri da solo {len(ids)} token, ne servono {n}')
    return f'{n} ' + ' '.join(ids[:n])


def parse_profile(stderr):
    """The new profile lines: per-token decode kernels, their total, and the multi-token (prefill) kernels and total."""
    num = lambda l: {k: (float(v) if re.fullmatch(r'[-\d.e+]+', v) else v) for k, v in re.findall(r'(\w+)=(\S+)', l)}
    p = dict(decode={}, prefill={}, total=None, prefill_total=None, outside={}, decode_outside=None)
    for l in stderr.split('\n'):
        if l.startswith('profile: kernel name='): d = num(l); p['decode'][d['name']] = d
        elif l.startswith('profile: kernel-total '): p['total'] = num(l)
        elif l.startswith('profile: prefill-kernel name='): d = num(l); p['prefill'][d['name']] = d
        elif l.startswith('profile: prefill-total '): p['prefill_total'] = num(l)
        elif l.startswith('profile: prefill-outside name='): d = num(l); p['outside'][d['name']] = d
        elif l.startswith('profile: kernel-outside '): p['decode_outside'] = num(l)
    return p


def mean_of(dicts, keys):
    return {k: sum(d.get(k, 0) for d in dicts) / len(dicts) for k in keys}


def kernels():
    DECODE = ('calls', 'mb', 'wall_us', 'worker_us')
    PREFILL = ('calls', 'mb', 'ms', 'worker_ms', 'gflops')
    arms = [('S', 'default (prefill SME)', {}), ('N', 'prefill NEON', dict(MODEL_PREFILL='neon'))]
    arms += [(k, f'default + {name} ({flag_env(env)})', env) for k, name, env in FLAG_ARMS]
    arms += list(METAL_ARMS)
    flags = [a[0] for a in FLAG_ARMS + METAL_ARMS]
    order = ['S'] + flags + ['N', 'N'] + flags[::-1] + ['S']
    report(f'\n## Profilo per kernel a 8G (MODEL_PROFILE=kernels, {KSTEPS} token generati per corsa; ABBA: S N N S per ogni lunghezza, con gli interruttori di FLAG_ARMS dentro: S h N N h S)\n')
    report('Il profilo rallenta un po la corsa: i tok/s qui non vanno confrontati con quelli delle altre tabelle. '
           'ms/token e il tempo di parete delle fasi del pool della classe (la vista del thread principale); '
           '"thread attivi" = tempo occupato sommato dei thread / tempo di parete (10 thread al massimo); '
           'GB/s = MB letti dai pesi / tempo di parete. "fuori dai kernel" = il resto del token (attesa esperti dall SSD, parti seriali, '
           'norme, RoPE, ...). % tetto = GB/s sul tetto assoluto di membw (e, tra parentesi, su quello alla stessa conta di thread).\n')
    for n in KLENS:
        line = kernel_prompt(n)
        runs = collections.defaultdict(list)
        for i, key in enumerate(order, 1):
            _, name, extra = next(a for a in arms if a[0] == key)
            log(f'kernels prompt {n} corsa {i}/{len(order)}: {key} {name}')
            env = dict(BASE, MODEL_MEMORY='8G', MODEL_PROFILE='kernels', **extra)
            r, secs, s0, s1, noisy = run_serve(env, f'generate {KSTEPS}\n{line}\n', f'kernels {n} {key}')
            reqs, prof = parse(r.stdout), parse_profile(r.stderr)
            failure = metal_failure(extra, reqs)
            if failure:
                report(f'- {key} {n} escluso: {failure}')
                continue
            if len(reqs) != 1 or not prof['decode'] or not prof['total']:
                log(f'    ERRORE: {len(reqs)} risposte, righe kernel {len(prof["decode"])}; stderr: {r.stderr[-300:]}')
                continue
            lines = [l for l in r.stderr.split('\n') if l.startswith('profile: kernel') or l.startswith('profile: prefill')]
            lines.append(f'thermal: before {s0["limit"]}% after {s1["limit"]}% min {s1["limit_min"]}%')
            open(f'{OUT}/kernels_{n}_{key}{len(runs[key]) + 1}.txt', 'w').write('\n'.join(lines))
            m = reqs[0]['m']
            runs[key].append(dict(prof=prof, metal={k:v for k,v in m.items() if k.startswith('metal_')}, noisy=noisy, therm=[s0['limit'], s1['limit'], s1['limit_min']], tok_s=1000 * len(reqs[0]['tokens']) / m['decode_ms'], prefill_ms=m.get('prefill_ms')))
            log(f'    token {prof["total"]["token_us"] / 1000:.1f} ms | prefill {m.get("prefill_ms")} ms | {fmt(s1)}{"  <-- RUMOROSA" if noisy else ""}')
        with open(f'{OUT}/kernels_runs.jsonl', 'a') as f:
            for key, vs in runs.items():
                for v in vs: f.write(json.dumps(dict(prompt=n, arm=key, noisy=v['noisy'], therm=v['therm'], tok_s=v['tok_s'], prefill_ms=v['prefill_ms'], **v['prof'], **v['metal'])) + '\n')
        render_kernels(n, runs, DECODE, PREFILL)
        render_flags(n, runs)
        for key, name, _ in METAL_ARMS:
            for v in runs[key]:
                m = v['metal']
                report(f'- {key} {name} {n}: {v["prefill_ms"]} ms, {m["metal_dispatches"]} dispatch, '
                       f'{m["metal_commands"]} comandi, GPU {m.get("metal_device_ms", "n/d")} ms, attesa CPU {m.get("metal_cpu_wait_ms", "n/d")} ms')
    prefill_arms()


def render_flags(n, runs):
    """Each FLAG_ARMS switch against the default (S), prefill with the profile on: total, per kernel, and where the rest of the time goes."""
    for key, name, env in FLAG_ARMS + GO_B_ARMS:
        if not runs.get(key) or not runs.get('S'): continue
        pre = {}
        for k in ('S', key):
            vs = runs[k]
            total = mean_of([v['prof']['prefill_total'] for v in vs if v['prof']['prefill_total']] or [dict(ms=0)], ('ms',))['ms']
            rows = {x: mean_of([v['prof']['prefill'][x] for v in vs if x in v['prof']['prefill']], ('ms', 'gflops'))
                    for x in sorted({x for v in vs for x in v['prof']['prefill']})}
            outs = {x: mean_of([v['prof']['outside'][x] for v in vs if x in v['prof']['outside']] or [dict(ms=0)], ('ms',))['ms']
                    for x in ('kernels', 'ssd_wait', 'ple_read', 'serial', 'tail')}
            pre[k] = dict(total=total, rows=rows, out=outs, noisy=f'{sum(v["noisy"] for v in vs)}/{len(vs)}')
        a, b = pre['S'], pre[key]
        change = f'{100 * (b["total"] / a["total"] - 1):+.1f}%' if a['total'] else 'n/d'
        report(f'#### Prompt di {n} token: prefill, {name} ({flag_env(env)}, {key}) contro il default (S)\n')
        report(f'Prefill totale: S {a["total"]:.0f} ms, {key} {b["total"]:.0f} ms ({change}); corse rumorose S {a["noisy"]}, {key} {b["noisy"]}.\n')
        report(f'| kernel | S ms | S GFLOP/s | {key} ms | {key} GFLOP/s | {key} / S |')
        report('|---|---|---|---|---|---|')
        gf = lambda r: f'{r["gflops"]:.0f}' if r and r['gflops'] else '-'
        for x in sorted(set(a['rows']) | set(b['rows']), key=lambda x: -a['rows'].get(x, {}).get('ms', 0)):
            ra, rb = a['rows'].get(x), b['rows'].get(x)
            ratio = f'{rb["ms"] / ra["ms"]:.2f}' if ra and rb and ra['ms'] else '-'
            report(f'| {x} | {ra["ms"] if ra else 0:.1f} | {gf(ra)} | {rb["ms"] if rb else 0:.1f} | {gf(rb)} | {ratio} |')
        report('')
        report(f'| parte | S ms | {key} ms |\n|---|---|---|')
        for x in ('kernels', 'ssd_wait', 'ple_read', 'serial', 'tail'): report(f'| {x} | {a["out"][x]:.1f} | {b["out"][x]:.1f} |')
        report('')
        # The decode side of the same arms: the switches that touch the token (router tasks, gate/up units) show here, per kernel, ms per token.
        dec = {}
        for k in ('S', key):
            vs = [v for v in runs[k] if v['prof']['decode'] and v['prof']['total']]
            if not vs: break
            dec[k] = dict(token=sum(v['prof']['total']['token_us'] for v in vs) / len(vs) / 1000,
                          rows={x: mean_of([v['prof']['decode'][x] for v in vs if x in v['prof']['decode']], ('wall_us', 'worker_us', 'mb'))
                                for x in sorted({x for v in vs for x in v['prof']['decode']})})
        if len(dec) == 2:
            a, b = dec['S'], dec[key]
            report(f'#### Prompt di {n} token: decode, {name} ({flag_env(env)}, {key}) contro il default (S)\n')
            report(f'Token: S {a["token"]:.2f} ms, {key} {b["token"]:.2f} ms ({100 * (b["token"] / a["token"] - 1):+.1f}%).\n')
            report(f'| kernel | S ms/token | S thread attivi | {key} ms/token | {key} thread attivi | {key} / S |')
            report('|---|---|---|---|---|---|')
            act = lambda r: f'{r["worker_us"] / r["wall_us"]:.1f}' if r and r['wall_us'] else '-'
            for x in sorted(set(a['rows']) | set(b['rows']), key=lambda x: -a['rows'].get(x, {}).get('wall_us', 0)):
                ra, rb = a['rows'].get(x), b['rows'].get(x)
                ratio = f'{rb["wall_us"] / ra["wall_us"]:.2f}' if ra and rb and ra['wall_us'] else '-'
                report(f'| {x} | {ra["wall_us"] / 1000 if ra else 0:.2f} | {act(ra)} | {rb["wall_us"] / 1000 if rb else 0:.2f} | {act(rb)} | {ratio} |')
            report('')


def render_kernels(n, runs, DECODE, PREFILL):
    if not runs.get('S'):
        report(f'### Prompt di {n} token\n\nNessuna corsa valida.\n')
        return
    S = runs['S']
    noisy = {k: f'{sum(v["noisy"] for v in vs)}/{len(vs)}' for k, vs in runs.items()}
    threads = int(S[0]['prof']['total'].get('threads', 0))
    top, top_here = ceilings(threads)
    token_us = sum(v['prof']['total']['token_us'] for v in S) / len(S)
    names = sorted({k for v in S for k in v['prof']['decode']})
    rows = {k: mean_of([v['prof']['decode'][k] for v in S if k in v['prof']['decode']], DECODE) for k in names}
    report(f'### Prompt di {n} token: decode (default, {len(S)} corse, {threads} thread, corse rumorose {noisy["S"]})\n')
    report('| kernel | ms/token | quota del token | MB/token | GB/s | thread attivi | % tetto |')
    report('|---|---|---|---|---|---|---|')
    tot_wall = tot_mb = 0.0
    pct = lambda g: f'{100 * g / top:.0f}% ({100 * g / top_here:.0f}%)' if top else '-'
    for k in sorted(names, key=lambda k: -rows[k]['wall_us']):
        d = rows[k]
        gbps = d['mb'] * 1e3 / d['wall_us'] if d['wall_us'] else 0
        weights = d['mb'] > 0.01
        report(f'| {k} | {d["wall_us"] / 1000:.2f} | {100 * d["wall_us"] / token_us:.1f}% | {d["mb"]:.1f} | {f"{gbps:.1f}" if weights else "-"} | '
               f'{d["worker_us"] / d["wall_us"] if d["wall_us"] else 0:.1f} | {pct(gbps) if weights else "-"} |')
        tot_wall += d['wall_us']
        tot_mb += d['mb']
    rest = token_us - tot_wall
    gbps = tot_mb * 1e3 / tot_wall if tot_wall else 0
    report(f'| **somma dei kernel** | {tot_wall / 1000:.2f} | {100 * tot_wall / token_us:.1f}% | {tot_mb:.1f} | {gbps:.1f} | | '
           f'{pct(gbps)} |')
    report(f'| fuori dai kernel | {rest / 1000:.2f} | {100 * rest / token_us:.1f}% | | | | |')
    report(f'| **token** | {token_us / 1000:.2f} | 100% | {tot_mb:.1f} | {tot_mb * 1e3 / token_us:.1f} | | '
           f'{f"{100 * tot_mb * 1e3 / token_us / top:.0f}%" if top else "-"} |')
    report('\nTetto membw: ' + (f'{top:.1f} GB/s assoluto, {top_here:.1f} GB/s con {threads} thread.\n' if top else
                               'n/d (il passo membw non e stato eseguito in questa invocazione).\n'))
    if not runs.get('N'):
        return
    pre = {}
    for key in ('S', 'N'):
        vs = runs[key]
        tot = mean_of([v['prof']['prefill_total'] for v in vs if v['prof']['prefill_total']] or [dict(ms=0, tokens=0)], ('ms', 'tokens'))
        pk = sorted({k for v in vs for k in v['prof']['prefill']})
        pre[key] = dict(total=tot, rows={k: mean_of([v['prof']['prefill'][k] for v in vs if k in v['prof']['prefill']], PREFILL) for k in pk})
    report(f'#### Prompt di {n} token: prefill, SME (S, {len(runs["S"])} corse, rumorose {noisy["S"]}) contro NEON (N, {len(runs["N"])} corse, rumorose {noisy["N"]})\n')
    report(f'Prefill totale: S {pre["S"]["total"]["ms"]:.0f} ms ({pre["S"]["total"]["tokens"]:.0f} token), N {pre["N"]["total"]["ms"]:.0f} ms '
           f'({pre["N"]["total"]["tokens"]:.0f} token). GFLOP/s = multiply-add x2 sul tempo di parete; GB/s = pesi letti una volta per chiamata.\n')
    peaks = compute_peaks()
    report('% picco = GFLOP/s sul tetto di calcolo di computepeak (SME: s16 (s8); NEON: USDOT (SDOT); BF16: fma_f32)'
           + ('.' if peaks else '; n/d, il passo computepeak non e stato eseguito in questa invocazione.'))
    report('| kernel | S ms | S quota | S GFLOP/s | S % picco | S GB/s | N ms | N quota | N GFLOP/s | N % picco | N GB/s |')
    report('|---|---|---|---|---|---|---|---|---|---|---|')
    allnames = sorted({k for key in pre for k in pre[key]['rows']}, key=lambda k: -pre['S']['rows'].get(k, {}).get('ms', 0))
    for k in allnames:
        cells = []
        for key in ('S', 'N'):
            d, t = pre[key]['rows'].get(k), pre[key]['total']['ms']
            if not d: cells += ['-'] * 5; continue
            cells += [f'{d["ms"]:.1f}', f'{100 * d["ms"] / t:.1f}%' if t else '-',
                      f'{d["gflops"]:.0f}' if d['gflops'] else '-', peak_text(k, key, d['gflops'], peaks),
                      f'{d["mb"] / d["ms"]:.1f}' if d['mb'] > 0.05 and d['ms'] else '-']
        report(f'| {k} | ' + ' | '.join(cells) + ' |')
    report('')
    out = {key: {nm: mean_of([v['prof']['outside'][nm] for v in runs[key] if nm in v['prof']['outside']] or [dict(ms=0, pct=0)], ('ms', 'pct'))
                 for nm in ('kernels', 'ssd_wait', 'ple_read', 'serial', 'tail')} for key in ('S', 'N')}
    if any(v['prof']['outside'] for key in ('S', 'N') for v in runs[key]):
        report(f'Dove va il tempo del prefill di {n} token (righe `profile: prefill-outside`): kernel = fasi del pool e sezioni del thread principale con classe; '
               'ssd_wait = il thread principale attende le letture degli esperti dall SSD; ple_read = attende la tabella PLE; '
               'serial = il thread principale da solo tra le fasi (resto); tail = coda delle fasi, il principale aspetta gli ultimi pezzi (dentro i kernel).\n')
        report('| parte | S ms | S % | N ms | N % |\n|---|---|---|---|---|')
        for nm in ('kernels', 'ssd_wait', 'ple_read', 'serial', 'tail'):
            report(f'| {nm} | {out["S"][nm]["ms"]:.1f} | {out["S"][nm]["pct"]:.1f}% | {out["N"][nm]["ms"]:.1f} | {out["N"][nm]["pct"]:.1f}% |')
        report('')


def prefill_arms():
    """MODEL_PREFILL=cpu|neon|gpu|split|hybrid at PLENS prompt tokens, ABBA-style (each arm twice, in a palindromic order), profile off:
    prefill seconds, tok/s, the process's energy over the run when tools/energy.c is there, and whether the first PTOKENS generated tokens
    equal the cpu arm's. Metal requires completed prefill dispatches and the entire requested operation mask."""
    report(f'\n## Prefill per backend a 8G (MODEL_PREFILL=cpu|neon|gpu|split|hybrid, {PTOKENS} token generati, profilo spento; ordine ABBA)\n')
    report('GPU e CPU possono arrotondare in modo diverso: "diverge al token k" e un\'informazione, non un errore. '
           'Energia = joule del processo su tutta la corsa (prefill + i primi token), da tools/energy.c; n/d se non c\'e.\n')
    report('Go/no-go B confronta GS, GSH e GH con la migliore CPU numericamente accettabile. S usa hyper e condiviso su SME. '
           'Gli arm GPU con fallback su CPU o copertura incompleta sono esclusi. Ripetere le corse rumorose. '
           'La soglia è il 3% ripetibile sul prefill completo oppure un vantaggio energetico senza aumento della latenza. '
           'I joule del processo da soli non dimostrano un risparmio GPU. Il totale di sistema include CPU, GPU, ANE e DRAM '
           'per tutta la corsa, anche il carico esterno. Con contatori PMGR fermi il totale è n/d.\n')
    order = [a[0] for a in PREFILL_ARMS]
    order = order + order[::-1]
    by = {a[0]: a for a in PREFILL_ARMS}
    wrap = [ENERGY, '--json', '--'] if ENERGY and os.access(ENERGY, os.X_OK) else []
    for n in PLENS:
        dead = {}
        line = kernel_prompt(n)
        res = collections.defaultdict(list)
        for i, key in enumerate(order, 1):
            if key in dead: continue
            _, name, extra = by[key]
            log(f'prefill {n} token, corsa {i}/{len(order)}: {key} {name}')
            r, secs, s0, s1, noisy = run_serve(dict(BASE, MODEL_MEMORY='8G', **extra), f'generate {PTOKENS}\n{line}\n', f'prefill {n} {key}', wrap=wrap)
            reqs = parse(r.stdout)
            if len(reqs) != 1:
                log(f'    ERRORE: {len(reqs)} risposte; stderr: {r.stderr[-300:]}')
                if key != 'S': dead[key] = f'nessuna risposta ({r.stderr.strip().split(chr(10))[-1][:80] if r.stderr.strip() else "stderr vuoto"})'
                continue
            m = reqs[0]['m']
            failure = metal_failure(extra, reqs)
            if failure:
                dead[key] = f'escluso (fallback CPU o copertura insufficiente) — {failure}'
                res.pop(key, None)
                continue
            en = re.search(r'^ENERGY (.*)$', r.stdout, re.M)
            energy = json.loads(en.group(1)) if en else {}
            joules = energy.get('process', {}).get('joules') or None
            system = energy.get('joules', {})
            res[key].append(dict(prefill_s=m['prefill_ms'] / 1000, tokens=reqs[0]['tokens'][:PTOKENS], joules=joules, noisy=noisy,
                                 metal={k:v for k,v in m.items() if k.startswith('metal_')},
                                 gpu_j=system.get('gpu'), system_j=system.get('total') if energy.get('pmgr_live') else None,
                                 therm=[s0['limit'], s1['limit'], s1['limit_min']]))
            with open(f'{OUT}/prefill_arms.jsonl', 'a') as f: f.write(json.dumps(dict(prompt=n, arm=key, **{x: y for x, y in res[key][-1].items()})) + '\n')
            log(f'    prefill {m["prefill_ms"] / 1000:.2f} s ({n / (m["prefill_ms"] / 1000):.0f} tok/s) | {fmt(s1)}{"  <-- RUMOROSA" if noisy else ""}')
        render_prefill_arms(n, res, dead)


def render_prefill_arms(n, res, dead):
    ref = res['S'][0]['tokens'] if res.get('S') else None
    report(f'### Prefill di {n} token\n')
    report('| backend | prefill s | tok/s | J (processo, corsa intera) | primi %d token | corse rumorose | J sistema | J GPU di sistema |' % PTOKENS)
    report('|---|---|---|---|---|---|---|---|')
    for key, name, _ in PREFILL_ARMS:
        vs = res.get(key, [])
        if not vs:
            report(f'| {key} {name} | - | - | - | {dead.get(key, "nessuna corsa valida")} | |')
            continue
        secs = sum(v['prefill_s'] for v in vs) / len(vs)
        spread = max(v['prefill_s'] for v in vs) - min(v['prefill_s'] for v in vs)
        def joules(field):
            return f'{sum(v[field] for v in vs) / len(vs):.0f}' if all(v[field] is not None for v in vs) else 'n/d'
        same = []
        for v in vs:
            if ref is None: same.append('n/d'); continue
            k = next((i for i, (a, b) in enumerate(zip(v['tokens'], ref)) if a != b), None if len(v['tokens']) == len(ref) else min(len(v['tokens']), len(ref)))
            same.append('uguali' if k is None else f'diverge al token {k}')
        shown = same[0] if len(set(same)) == 1 else ' / '.join(same)
        report(f'| {key} {name} | {secs:.2f} (±{spread / 2:.2f}) | {n / secs:.0f} | {joules("joules")} | {shown} | '
               f'{sum(v["noisy"] for v in vs)}/{len(vs)} | {joules("system_j")} | {joules("gpu_j")} |')
    report('')


# ------------------------------------------------------------------ numerics
# The held-out test corpora of the quality gate's five domains (the ones tools/route_study/prompts.py cuts its prompts from, same offsets;
# wiki as in kernel_prompt, so the 512-token wiki prompt is the one of the kernels step), one prompt of each NLENS length per domain, consecutive
# windows of one tokenization.
NDOMAINS = (('wiki', 'wiki-test.txt', 20000), ('it', 'it-test.conllu', 0), ('code', 'code-test.txt', 3000), ('math', 'math-test.txt', 0),
            ('reasoning', 'reasoning-test.txt', 0))
NLENS = tuple(int(x) for x in os.environ.get('FT_NUMERICS_LENS', '512,2000').split(','))
CLOSE, FAR = 0.5, 2.0  # a variant's mean KL against NEON's: under CLOSE it is closer to the default than NEON is, over FAR it is farther


def numerics_prompts():
    out, need = [], sum(NLENS)
    for name, file, skip in NDOMAINS:
        if os.environ.get('FT_FAKE'): ids = [str(1000 + i * (17 + len(name)) % 5000) for i in range(need)]
        else:
            text = open(f'{os.environ["FT_CORPORA"]}/{file}', errors='ignore').read()
            if file.endswith('.conllu'): text = ' '.join(re.findall(r'# text = (.*)', text))
            ids = tokenize(text[skip:skip + 12 * need])
            if len(ids) < need: sys.exit(f'numerics: {file} dopo {skip} caratteri da solo {len(ids)} token, ne servono {need}')
        at = 0
        for n in NLENS:
            out.append((name, n, f'{n} ' + ' '.join(ids[at:at + n])))
            at += n
    return out


def read_logits(path):
    """The records MODEL_DUMP_LOGITS appends: u32 readout, u32 prompt tokens, readout FP32 values (little endian)."""
    data, at, recs = open(path, 'rb').read(), 0, []
    while at < len(data):
        readout, n = struct.unpack_from('<II', data, at)
        v = array.array('f')
        v.frombytes(data[at + 8:at + 8 + 4 * readout])
        recs.append((n, v))
        at += 8 + 4 * readout
    return recs


def logit_gap(ref, var):
    """How far one prompt's last-position logits `var` are from `ref`: the largest absolute difference, KL(softmax ref || softmax var) in nats,
    whether the top-1 token is the same, the rank of ref's top-1 in var (1: the same), and ref's top-1 margin over its second."""
    idx = [i for i, (a, b) in enumerate(zip(ref, var)) if math.isfinite(a) and math.isfinite(b)]
    r, v = [ref[i] for i in idx], [var[i] for i in idx]

    def log_softmax(x):
        m = max(x)
        z = m + math.log(math.fsum(math.exp(t - m) for t in x))
        return [t - z for t in x]

    lp, lq = log_softmax(r), log_softmax(v)
    top = max(range(len(r)), key=r.__getitem__)
    return dict(max_abs=max(abs(a - b) for a, b in zip(r, v)), kl=max(0.0, math.fsum(math.exp(a) * (a - b) for a, b in zip(lp, lq))),
                same_top=max(range(len(v)), key=v.__getitem__) == top, rank=1 + sum(1 for t in v if t > v[top]),
                margin=r[top] - max(t for i, t in enumerate(r) if i != top))


def numerics_verdict(kl, kl_neon):
    if kl == 0: return 'identico bit a bit al default'
    if kl_neon == 0: return 'PIU LONTANO dal default del NEON (che ne e identico)'
    ratio = kl / kl_neon
    return f'piu vicino al default del NEON ({1 / ratio:.1f}x meno KL)' if ratio < CLOSE else \
           f'lontano dal default quanto il NEON ({ratio:.1f}x il suo KL)' if ratio <= FAR else f'PIU LONTANO dal default del NEON ({ratio:.1f}x il suo KL)'


def numerics():
    """Prefill variants against the default on the logits at the last prompt position (MODEL_DUMP_LOGITS), over NDOMAINS x NLENS prompts: the
    default (S), NEON (N), every FLAG_ARMS switch, and the default again (R: the run-to-run noise, which must be 0). One process per arm,
    every prompt a request with MODEL_REUSE=0, so each prefill starts from an empty cache."""
    prompts = numerics_prompts()
    request = ''.join(f'generate 1\n{line}\n' for _, _, line in prompts)
    arms = (('S', 'default (SME)', dict(MODEL_PREFILL='cpu')), ('N', 'prefill NEON', dict(MODEL_PREFILL='neon'))) + tuple(
        (k, name, dict(MODEL_PREFILL='cpu', **env)) for k, name, env in FLAG_ARMS) + METAL_ARMS + (('R', 'default di nuovo (rumore di fondo)', dict(MODEL_PREFILL='cpu')),)
    logits = {}
    for key, name, extra in arms:
        path = f'{OUT}/numerics_{key}.bin'
        if os.path.exists(path): os.remove(path)
        log(f'numerics: {key} {name} ({len(prompts)} prompt)')
        r, secs, s0, s1, noisy = run_serve(dict(BASE, MODEL_MEMORY='8G', MODEL_REUSE='0', MODEL_DUMP_LOGITS=path, **extra), request, f'numerics {key}')
        failure = metal_failure(extra, parse(r.stdout))
        if failure:
            report(f'- {key} escluso: {failure}')
            continue
        recs = read_logits(path) if os.path.exists(path) else []
        if len(recs) != len(prompts) or len(parse(r.stdout)) != len(prompts):
            log(f'    ERRORE: {len(recs)} logit e {len(parse(r.stdout))} risposte su {len(prompts)}; stderr: {r.stderr[-300:]}')
            continue
        logits[key] = recs
        log(f'    {secs:.0f} s')
    report(f'\n## Numerica del prefill: logit all\'ultima posizione del prompt contro il default ({len(prompts)} prompt: {len(NDOMAINS)} domini x {", ".join(map(str, NLENS))} token, 8G)\n')
    report('Ogni arm fa il prefill degli stessi prompt (corpora di test del gate di qualita) e scrive i logit da cui sceglie il primo token (MODEL_DUMP_LOGITS). '
           'Sono confrontati con quelli del default S: differenza assoluta massima su tutto il vocabolario, KL(default || variante) in nat, se il token piu probabile e lo stesso '
           'e il rango che il suo ha nella variante. Gli arm h, s e 4 sono il vecchio default (hyper, esperto condiviso e proiezione DeltaNet su NEON) contro il nuovo (su SME). Il NEON e un percorso numericamente equivalente: e la scala di quanto differiscono due percorsi "uguali". '
           'R e il default rilanciato: deve dare 0, altrimenti il prefill non e deterministico e le altre righe vanno lette con quel rumore.\n')
    if 'S' not in logits:
        report('Il default non ha prodotto logit: niente da confrontare.')
        return
    gaps = {k: [logit_gap(a[1], b[1]) for a, b in zip(logits['S'], recs)] for k, recs in logits.items() if k != 'S'}
    mean = lambda xs: sum(xs) / len(xs)
    report('| arm | top-1 uguale | rango peggiore | max abs diff logit | KL medio (nat) | KL massimo (nat) | giudizio |')
    report('|---|---|---|---|---|---|---|')
    for key, name, _ in arms:
        if key == 'S': continue
        g = gaps.get(key)
        if g is None: report(f'| {key} {name} | n/d | | | | | nessuna corsa valida |'); continue
        kl = mean([x['kl'] for x in g])
        verdict = 'la scala (percorso equivalente)' if key == 'N' else numerics_verdict(kl, mean([x['kl'] for x in gaps['N']]) if 'N' in gaps else 0)
        report(f'| {key} {name} | {sum(x["same_top"] for x in g)}/{len(g)} | {max(x["rank"] for x in g)} | {max(x["max_abs"] for x in g):.2e} | {kl:.2e} | '
               f'{max(x["kl"] for x in g):.2e} | {verdict} |')
    report('\nDettaglio per prompt (margine = distacco tra il primo e il secondo token del default: un top-1 che cambia con un margine minuscolo e un pareggio, non un errore):\n')
    report('| arm | dominio | token | margine default | top-1 | rango | max abs diff | KL (nat) |')
    report('|---|---|---|---|---|---|---|---|')
    for key, name, _ in arms:
        for (dom, n, _), x in zip(prompts, gaps.get(key, [])):
            report(f'| {key} | {dom} | {n} | {x["margin"]:.3f} | {"uguale" if x["same_top"] else "DIVERSO"} | {x["rank"]} | {x["max_abs"]:.2e} | {x["kl"]:.2e} |')
    report('')
    if 'N' in gaps:
        klN = mean([x['kl'] for x in gaps['N']])
        for key, name, _ in arms:
            if key in ('S', 'N', 'R') or key not in gaps: continue
            g = gaps[key]
            report(f'- **{key} {name}**: {numerics_verdict(mean([x["kl"] for x in g]), klN)} (KL medio {mean([x["kl"] for x in g]):.2e} contro {klN:.2e} del NEON, '
                   f'max abs diff {max(x["max_abs"] for x in g):.2e} contro {max(x["max_abs"] for x in gaps["N"]):.2e}, top-1 uguale in {sum(x["same_top"] for x in g)}/{len(g)} '
                   f'contro {sum(x["same_top"] for x in gaps["N"])}/{len(gaps["N"])}).')
    if 'R' in gaps and any(x['kl'] or x['max_abs'] for x in gaps['R']):
        report('\n**ATTENZIONE**: il default rilanciato da logit diversi: il prefill non e deterministico, quindi le differenze sopra includono quel rumore.')


# ------------------------------------------------------------------ capture
def capture():
    path = f'{OUT}/routes.bin'
    log('cattura rotte: 24 prompt x 128 token (circa 5 minuti)')
    run_serve(dict(BASE, MODEL_MEMORY='8G', MODEL_ROUTE_DUMP=path), open(f'{WORK}/prompts.in').read(), 'capture', timeout=3600)
    size = os.path.getsize(path) if os.path.exists(path) else 0
    report(f'\n## Cattura rotte\n\n`{path}`: {size / 1e6:.0f} MB. Resta li per gli studi offline (cancellalo quando non serve).')


# ------------------------------------------------------------------ check
def check_flags(mem):
    """The FLAG_ARMS switches change the order of the sums in prefill: do the first tokens after a 512-token prompt stay the default's?"""
    n, steps = 512, 32
    line = kernel_prompt(n)
    toks, excluded = {}, {}
    arms = (('S', 'default', {}),) + FLAG_ARMS + METAL_ARMS
    report(f'\n## Controllo token degli interruttori del prefill (prompt di {n} token, {steps} token generati, {mem})\n')
    report('| configurazione | token uguali al default | primo token diverso |')
    report('|---|---|---|')
    for key, name, env in arms:
        log(f'check prefill: {key} {name}')
        reqs = parse(run_serve(dict(BASE, MODEL_MEMORY=mem, **env), f'generate {steps}\n{line}\n', f'check prefill {key}')[0].stdout)
        failure = metal_failure(env, reqs)
        if failure: excluded[key] = f'escluso — {failure}'
        elif len(reqs) == 1: toks[key] = reqs[0]['tokens']
    ref = toks.get('S')
    for key, name, env in arms:
        t = toks.get(key)
        if t is None or ref is None: report(f'| {key} {name} | n/d | {excluded.get(key, "")} |'); continue
        diff = next((i for i, (a, b) in enumerate(zip(t, ref)) if a != b), None if len(t) == len(ref) else min(len(t), len(ref)))
        report(f'| {key} {name}{f" ({flag_env(env)})" if env else ""} | {"si" if diff is None else "NO"} | {"" if diff is None else diff} |')
    report('\nUn "NO" qui non e un errore: l\'interruttore cambia l\'ordine delle somme e puo spostare un token vicino a un pareggio. '
           'Un prefill che diverge al token 0 o presto su tutti i prompt, invece, sarebbe un difetto.')


def check():
    """Token identity across slot layouts and across each MTPBASE switch, then C against NEON prefill and E in ABBA."""
    mem = '8G'
    log('check: lettura del budget a 8G')
    probe = parse(run_serve(dict(BASE, MODEL_MEMORY=mem), request([0], 2), 'probe')[0].stdout)
    if not probe: sys.exit('check: la lettura del budget non ha dato METRICS')
    half = int(probe[0]['m']['expert_budget_bytes'] / 2 / 1687552)
    arms = [('A', 'metà slot, slot fissi', dict(MODEL_EXPERT_COMPACT='0', MODEL_SLOTS=str(half))),
            ('B', '3/4 slot, slot fissi', dict(MODEL_EXPERT_COMPACT='0')), ('C', 'default (riferimento)', {})]
    arms += [(f'C+{k[6:]}', f'C con {k}={v}', {k: v}) for k, v in MTPBASE.items()]
    arms.append(('E', 'C con tutte le impostazioni di E', dict(MTPBASE)))
    toks = {}
    report('\n## Controllo token: stessa risposta con layout di slot e interruttori diversi? (prompt 0, 64 token, 8G)\n')
    report('| configurazione | token uguali a C | primo token diverso |')
    report('|---|---|---|')
    for key, name, extra in arms:
        log(f'check token: {key} {name}')
        reqs = parse(run_serve(dict(BASE, MODEL_MEMORY=mem, **extra), request([0], 64), f'check {key}')[0].stdout)
        if not reqs: log('    ERRORE: nessuna risposta'); continue
        toks[key] = reqs[0]['tokens']
    ref = toks.get('C')
    for key, name, _ in arms:
        t = toks.get(key)
        if t is None or ref is None: report(f'| {key} {name} | n/d | |'); continue
        diff = next((i for i, (a, b) in enumerate(zip(t, ref)) if a != b), None if len(t) == len(ref) else min(len(t), len(ref)))
        report(f'| {key} {name} | {"si" if diff is None else "NO"} | {"" if diff is None else diff} |')
    report('\nUn "NO" per A o B (solo layout di slot) sarebbe un problema di correttezza del runtime; per C+X dice quale interruttore cambia i numeri.')
    check_flags(mem)
    by = {k: (n, e) for k, n, e in [('C', 'default', {}), ('N', 'prefill NEON', dict(MODEL_PREFILL='neon')), ('E', 'tutte le impostazioni di E', dict(MTPBASE))]}
    order = ['C', 'N', 'E', 'E', 'N', 'C']
    res = collections.defaultdict(list)
    for i, key in enumerate(order, 1):
        log(f'check velocita {i}/{len(order)}: {key} {by[key][0]}')
        r, secs, s0, s1, noisy = run_serve(dict(BASE, MODEL_MEMORY=mem, **by[key][1]), request([0, 0, 6, 12]), f'check velocita {key}')
        reqs = parse(r.stdout)
        if len(reqs) != 4: log(f'    ERRORE: {len(reqs)} risposte'); continue
        x = summarize_run(reqs); x['noisy'] = noisy; res[key].append(x)
        log(f'    {x["warm_tok_s"]:.2f} tok/s | miss/token {x["misses_per_token"]:.1f}{"  <-- RUMOROSA" if noisy else ""}')
    report('\n## Velocita a 8G: default contro prefill NEON contro E (ABBA)\n')
    report('| configurazione | tok/s | vs C | miss/token | corse rumorose |')
    report('|---|---|---|---|---|')
    base = sum(v['warm_tok_s'] for v in res['C']) / len(res['C']) if res.get('C') else 0
    for key in ('C', 'N', 'E'):
        vs = res.get(key, [])
        if not vs: continue
        t = sum(v['warm_tok_s'] for v in vs) / len(vs)
        report(f'| {key} {by[key][0]} | {t:.2f} | {f"{100 * (t / base - 1):+.1f}%" if base else "n/d"} | '
               f'{sum(v["misses_per_token"] for v in vs) / len(vs):.1f} | {sum(v["noisy"] for v in vs)}/{len(vs)} |')


# ------------------------------------------------------------------ energy
def energy():
    arms = [('auto', 'prefill automatico (SME), tutti i thread', {}), ('neon', 'prefill NEON', dict(MODEL_PREFILL='neon')),
            ('t6', '6 thread', dict(MODEL_THREADS='6')), ('t4', '4 thread', dict(MODEL_THREADS='4'))]
    order = [a[0] for a in arms]
    order += order[::-1]
    by = {a[0]: a for a in arms}
    res = collections.defaultdict(list)
    for i, key in enumerate(order, 1):
        log(f'energia corsa {i}/{len(order)}: {key}')
        r, secs, s0, s1, noisy = run_serve(dict(BASE, MODEL_MEMORY='8G', **by[key][2]), request([0, 0, 6, 12]), f'energia {key}',
                                           wrap=[ENERGY, '--json', '--'])
        reqs = parse(r.stdout)
        en = re.search(r'^ENERGY (.*)$', r.stdout, re.M)
        if len(reqs) != 4 or not en:
            log(f'    ERRORE: {len(reqs)} risposte, energia {bool(en)}; {r.stderr[-200:]}'); continue
        e, s = json.loads(en.group(1)), summarize_run(reqs)
        tokens = sum(q['n'] for q in s['rows'])
        res[key].append(dict(tok_s=s['warm_tok_s'], j_proc_per_tok=e['process']['joules'] / tokens, w_proc=e['process']['watts'],
                             j_sys_per_tok=e['joules']['total'] / tokens, pmgr_live=e['pmgr_live'], cpu_s=e['process']['user_s'] + e['process']['sys_s'],
                             prefill_ms=sum(q.get('prefill_ms') or 0 for q in s['rows']), noisy=noisy))
        x = res[key][-1]
        log(f'    {x["tok_s"]:.2f} tok/s | {x["j_proc_per_tok"]:.3f} J/token (processo), {x["w_proc"]:.1f} W | CPU {x["cpu_s"]:.0f} s{"  <-- RUMOROSA" if noisy else ""}')
    report('\n## NEON/SME e thread: velocita ed energia a 8G (energia del processo serve; ABBA)\n')
    report('| configurazione | tok/s | J/token processo | W processo | secondi CPU | prefill totale ms | corse rumorose |')
    report('|---|---|---|---|---|---|---|')
    for key, name, _ in arms:
        vs = res.get(key, [])
        if vs:
            a = lambda f: sum(f(v) for v in vs) / len(vs)
            report(f'| {key} {name} | {a(lambda v: v["tok_s"]):.2f} | {a(lambda v: v["j_proc_per_tok"]):.3f} | {a(lambda v: v["w_proc"]):.1f} | '
                   f'{a(lambda v: v["cpu_s"]):.0f} | {a(lambda v: v["prefill_ms"]):.0f} | {sum(v["noisy"] for v in vs)}/{len(vs)} |')
    live = any(v['pmgr_live'] for vs in res.values() for v in vs)
    report(f'\nCanali di sistema CPU/DRAM {"attivi" if live else "NON attivi su questo Mac senza privilegi: vale solo l energia del processo"}.')
    json.dump(res, open(f'{OUT}/energy.json', 'w'), indent=1)


# ------------------------------------------------------------------ analyze (offline, sul file di rotte)
def read_routes(path):
    data = mmap.mmap(os.open(path, os.O_RDONLY), 0, access=mmap.ACCESS_READ)
    off, recs = 0, []
    while off + 12 <= len(data):
        _, layer, k = struct.unpack_from('<III', data, off)
        recs.append((layer, struct.unpack_from(f'<{k}H', data, off + 12)))
        off += 12 + 6 * k + 4096
    return recs


def lru(recs, cap, prefix=frozenset(), count=None):
    """Global LRU over (layer, expert). Returns misses, stalled visits, per-layer [accesses, misses, stalls]."""
    cache, miss, stall = collections.OrderedDict(), 0, 0
    per = collections.defaultdict(lambda: [0, 0, 0])
    for layer, es in recs:
        st = False
        for e in es:
            key = layer * 256 + e
            per[layer][0] += 1
            if key in prefix: continue
            if key in cache: cache.move_to_end(key)
            else:
                miss += 1; st = True; per[layer][1] += 1
                if count is not None: count[key] += 1
                cache[key] = 1
                if len(cache) > cap: cache.popitem(last=False)
        if st: stall += 1; per[layer][2] += 1
    return miss, stall, per


def analyze(path=None, label='rotte catturate'):
    path = path or f'{OUT}/routes.bin'
    recs = read_routes(path)
    layers = max(l for l, _ in recs) + 1
    tokens = len(recs) // layers
    report(f'\n## Analisi offline: {label} ({tokens} token, {layers} layer)\n')
    T = 4000  # expert-equivalent entries of an 8G budget (6.04 GB / 1.44 MB, rounded down)
    miss, stall, per = lru(recs, 3000)
    report(f'LRU con 3000 voci, nessun prefisso: {miss / tokens:.1f} miss/token, {stall / tokens:.1f} visite in stallo/token.\n')
    report('| layer | miss ogni 100 accessi | visite in stallo per layer e token |\n|---|---|---|')
    q = max(1, layers // 4)
    for lo in range(0, layers, q):
        hi = min(layers, lo + q)
        a = sum(per[l][0] for l in range(lo, hi)); m = sum(per[l][1] for l in range(lo, hi)); s = sum(per[l][2] for l in range(lo, hi))
        report(f'| {lo}-{hi - 1} | {100 * m / a:.1f} | {s / tokens / (hi - lo):.3f} |')
    rates = sorted((per[l][1] / per[l][0], l) for l in range(layers))
    report(f'\nMiss/accessi per layer: minimo {rates[0][0]:.2f} (layer {rates[0][1]}), massimo {rates[-1][0]:.2f} (layer {rates[-1][1]}). '
           f'Se la differenza e piccola, un budget per layer non guadagna nulla.\n')
    train, test = [], []
    for t in range(tokens):
        (train if (t // 128) % 2 == 0 else test).extend(recs[t * layers:(t + 1) * layers])
    ttest = len(test) // layers
    report(f'Scelta del prefisso: addestro sulle fette pari di 128 token ({len(train) // layers} token), misuro sulle dispari ({ttest} token); '
           f'totale {T} voci tra prefisso e slot LRU.\n')
    report('| prefisso | regola | miss/token (test) | visite in stallo/token |\n|---|---|---|---|')
    freq = collections.Counter(l * 256 + e for l, es in train for e in es)
    for P in (0, 1000, 2000):
        S = T - P
        rules = {'-': frozenset()}
        if P:
            rules = {'frequenza (come la calibrazione)': frozenset(k for k, _ in freq.most_common(P))}
            mc = collections.Counter(); lru(train, S, count=mc)
            rules['miss evitate (miss in LRU nel training)'] = frozenset(k for k, _ in mc.most_common(P))
        for name, pre in rules.items():
            m, s, _ = lru(test, S, pre)
            report(f'| {P} | {name} | {m / ttest:.1f} | {s / ttest:.1f} |')
    report('\nSe "miss evitate" non batte "frequenza" di almeno il 5%, la scelta del prefisso da traccia non vale il lavoro.')


# Fake binaries for the selftest: the lines are the ones runtime/native.c prints (same format strings).
FAKE_MODEL = r"""#!/usr/bin/env python3
import json, os, random, struct, sys
lines = sys.stdin.read().split('\n')
steps, n = int(lines[0].split()[1]), int(lines[1].split()[0])
requests = [(int(lines[2 * i].split()[1]), int(lines[2 * i + 1].split()[0])) for i in range(len(lines) // 2)]
mode = os.environ.get('MODEL_PREFILL', 'cpu')
k = 2.0 if mode == 'neon' else 1.0  # NEON prefill: twice the time of SME
k = {'gpu': 0.5, 'split': 0.4, 'hybrid': 0.9}.get(mode, k)
toks = [1000 + i for i in range(steps)]
if mode == 'split' and steps > 20: toks[20] += 1  # GPU rounding: diverges at token 20
if os.environ.get('MODEL_SME_HYPER') == '0' and steps > 10: toks[10] += 1  # the old NEON products, another order of sums: a token moves
if os.environ.get('MODEL_SME_SHARED') == '0' and steps > 14: toks[14] += 1  # the shared expert on NEON: another order of sums
hyper = 2.5 if os.environ.get('MODEL_SME_HYPER') == '0' else 1.0  # the hyper products on NEON (the old behaviour, its switch is =0): 2.5 times the time of SME
shared = 2.0 if os.environ.get('MODEL_SME_SHARED') == '0' else 1.0  # the shared expert's products on NEON: twice the time of SME
serial = 2.0 if os.environ.get('MODEL_ELEMENTWISE') == '0' else 1.0  # elementwise passes on main alone: twice the serial time
for t in toks: print('TOKEN', t)
prefill = 0.5 * n * k + 0.1 * n * k * (hyper - 1) + 0.05 * n * k * (shared - 1) + 0.5 * n * k * 0.25 * (serial - 1)  # the hyper kernel's share, 2.5 times its time on NEON; the shared expert's, twice
mask = int(os.environ.get('MODEL_HYBRID_OPS', 0))
if os.environ.get('MODEL_METAL_SHARED') == '1': mask |= 256
if os.environ.get('MODEL_METAL_HYPER') == '1': mask |= 512
coverage = dict(shared=5 if mask == 256 else 0, hyper=6 if mask == 512 else 0)
def metrics(steps, n, prefill):
    print('METRICS', json.dumps(dict(decode_ms=25 * steps, prefill_ms=prefill, prompt_tokens=n,
          metal_available=not (mode == 'gpu' and os.environ.get('FAKE_NO_GPU')),
          metal_requested_backend=mode, metal_executed_backend=mode, metal_commands=7, metal_dispatches=12,
          metal_op_coverage=coverage, metal_op_fallbacks=dict(shared=0, hyper=0),
          metal_requested_mask=mask, metal_executed_mask=4 if mask == 20 else mask,
          metal_fallback_reason='pipeline' if mask == 16 else '')))
metrics(steps, n, prefill)
for more_steps, more_n in requests[1:]:  # more requests (the numerics step): tokens and METRICS only
    for i in range(more_steps): print('TOKEN', 1000 + i)
    metrics(more_steps, more_n, 0.5 * more_n * k)
path = os.environ.get('MODEL_DUMP_LOGITS')  # the logits at each prompt's last position: the same base for every arm, plus noise of the arm's size
if path:
    eps = 5e-2 if mode == 'gpu' else 0.0
    if mode == 'neon': eps = 1e-3  # NEON prefill: other sums
    if os.environ.get('MODEL_SME_HYPER') == '0': eps = 2e-4  # the old default: closer to the new one than NEON prefill is
    if os.environ.get('MODEL_SME_SHARED') == '0': eps = 5e-3  # farther
    if mask == 256: eps = 3e-4
    if mask == 512: eps = 6e-4
    with open(path, 'ab') as f:
        for i, (_, count) in enumerate(requests):
            base, noise = random.Random(count + i), random.Random(7 * i + int(eps * 1e6))
            f.write(struct.pack('<II', 64, count) + struct.pack('<64f', *[base.gauss(0, 3) + noise.gauss(0, eps) for _ in range(64)]))
e = sys.stderr
if mode == 'gpu' and os.environ.get('FAKE_NO_GPU'): e.write('metal: no GPU path for this model (fake); it runs on the CPU\n')
e.write('profile: kernel name=expert_gate_up:4b calls=48.0 mb=800.000 wall_us=10000.0 worker_us=50000.0 gbps=80.0 gbps_worker=16.0\n')
e.write('profile: kernel name=attn_qkv:4b calls=12.0 mb=200.000 wall_us=4000.0 worker_us=16000.0 gbps=50.0 gbps_worker=12.5\n')
e.write('profile: kernel name=hyper:bf16 calls=160.0 mb=700.000 wall_us=9000.0 worker_us=60000.0 gbps=77.8 gbps_worker=11.7\n')
e.write('profile: kernel name=other calls=100.0 mb=0.000 wall_us=2000.0 worker_us=4000.0 gbps=0.0 gbps_worker=0.0\n')
e.write('profile: kernel-total mb=1700.000 wall_us=25000.0 token_us=40000.0 threads=4\n')
e.write('profile: kernel-outside ssd_wait_us=3000.0 ple_read_us=500.0 tail_us=1200.0\n')
e.write('profile: prefill-total tokens=%d ms=%.2f threads=4\n' % (n, prefill))
e.write('profile: prefill-kernel name=expert_gate_up:4b calls=48 mb=700.0 ms=%.2f worker_ms=%.2f gbps=1.0 gflops=%.1f\n' % (0.4 * n * k, 1.6 * n * k, 1000 / k))
e.write('profile: prefill-kernel name=hyper:bf16 calls=160 mb=700.0 ms=%.2f worker_ms=%.2f gbps=1.0 gflops=%.1f\n' % (0.1 * n * k * hyper, 0.4 * n * k * hyper, 450 / hyper))
e.write('profile: prefill-kernel name=shared_gate_up:bf16 calls=80 mb=300.0 ms=%.2f worker_ms=%.2f gbps=1.0 gflops=%.1f\n' % (0.05 * n * k * shared, 0.2 * n * k * shared, 400 / shared))
e.write('profile: prefill-kernel name=lm_head:4b calls=1 mb=14.0 ms=%.2f worker_ms=%.2f gbps=1.0 gflops=%.1f\n' % (0.1 * n * k, 0.4 * n * k, 100 / k))
for nm, share in (('kernels', 0.5), ('ssd_wait', 0.2), ('ple_read', 0.05), ('serial', 0.25 * serial), ('tail', 0.1)):
    e.write('profile: prefill-outside name=%s ms=%.2f pct=%.1f\n' % (nm, 0.5 * n * k * share, 100 * share))
"""
FAKE_MEMBW = r"""#!/usr/bin/env python3
for t in range(1, 5):
    print('MEMBW mode=seq threads=%d gbps=%.2f' % (t, 25.0 * t))
    print('MEMBW mode=chunked threads=%d gbps=%.2f' % (t, 22.5 * t))
print('MEMBW_BEST mode=seq gbps=100.00 threads=4')
print('MEMBW_CEILING gbps=100.00 mode=seq threads=4')
"""
FAKE_COMPUTEPEAK = r"""#!/usr/bin/env python3
print('COMPUTE_SHAPE kind=sme_s16 shape=gate_up m=16 gflops=900.00 threads=2')
print('COMPUTE_SHAPE kind=sme_s16 shape=dense m=512 gflops=2000.00 threads=1')
print('COMPUTE_PEAK gflops=3000.00 kind=neon_usdot_i8 threads=4 shape=registers m=0')
print('COMPUTE_PEAK gflops=4000.00 kind=neon_sdot_i8 threads=4 shape=registers m=0')
print('COMPUTE_PEAK gflops=500.00 kind=neon_fma_f32 threads=4 shape=registers m=0')
print('COMPUTE_PEAK gflops=2000.00 kind=sme_s16 threads=1 shape=dense m=512')
print('COMPUTE_PEAK gflops=4000.00 kind=sme_s8 threads=1 shape=dense m=512')
"""
FAKE_ENERGY = r"""#!/usr/bin/env python3
import subprocess, sys
i = sys.argv.index('--')
r = subprocess.run(sys.argv[i + 1:], stdin=sys.stdin, capture_output=True, text=True)
sys.stdout.write(r.stdout), sys.stderr.write(r.stderr)
print('ENERGY {"process": {"joules": 100.0, "watts": 10.0, "user_s": 1, "sys_s": 1}, "joules": {"total": 120.0, "gpu": 7.0}, "pmgr_live": false}')
"""
# pmset: the limit comes from the file FT_FAKE_LIMIT holds (100 when absent), and drops back to 100 after being read twice
FAKE_PMSET = r"""#!/usr/bin/env python3
import os, sys
f = os.environ.get('FT_FAKE_LIMIT', '')
if sys.argv[1:] == ['-g']: print(' lowpowermode         0'); sys.exit()
limit = 100
if f and os.path.exists(f):
    n, lim = open(f).read().split()
    n = int(n); limit = int(lim) if n > 0 else 100
    open(f, 'w').write('%d %s' % (n - 1, lim))
if limit < 100: print('CPU_Scheduler_Limit \t= 100\nCPU_Available_CPUs \t= 10\nCPU_Speed_Limit \t= %d' % limit)
else: print('Note: No thermal warning level has been recorded')
"""


def selftest_kernels():
    global BIN, MEMBW, COMPUTEPEAK, ENERGY, PMSET, PLENS
    os.environ['FT_FAKE'] = '1'
    for name, body in (('fakemodel', FAKE_MODEL), ('fakemembw', FAKE_MEMBW), ('fakecomputepeak', FAKE_COMPUTEPEAK), ('fakeenergy', FAKE_ENERGY),
                       ('fakepmset', FAKE_PMSET)):
        with open(f'{OUT}/{name}', 'w') as f: f.write(body)
        os.chmod(f'{OUT}/{name}', 0o755)
    BIN, MEMBW, COMPUTEPEAK, ENERGY, PMSET = (f'{OUT}/{x}' for x in ('fakemodel', 'fakemembw', 'fakecomputepeak', 'fakeenergy', 'fakepmset'))
    PLENS = (64, 2000)
    membw()
    computepeak()
    kernels()
    check_flags('8G')
    numerics()
    text = open(f'{OUT}/report.md').read()
    want = ['**Tetto: 100.0 GB/s** (seq, 4 thread)',
            '| neon_usdot_i8 | 3000 | 4 | registers |', '| sme_s16 | 2000 | 1 | dense M=512 |',
            '| sme_s16 | gate_up | 16 | 900 | 2 |',
            '| expert_gate_up:4b | 10.00 | 25.0% | 800.0 | 80.0 | 5.0 | 80% (80%) |',
            '| attn_qkv:4b | 4.00 | 10.0% | 200.0 | 50.0 | 4.0 | 50% (50%) |',
            '| hyper:bf16 | 9.00 | 22.5% | 700.0 | 77.8 | 6.7 | 78% (78%) |',
            '| other | 2.00 | 5.0% | 0.0 | - | 2.0 | - |',
            '| fuori dai kernel | 15.00 | 37.5% | | | | |',
            '| **token** | 40.00 | 100% | 1700.0 | 42.5 | | 42% |',
            '| expert_gate_up:4b | 25.6 | 80.0% | 1000 | 50% (25%) | 27.3 | 51.2 | 80.0% | 500 | 17% (12%) | 13.7 |',
            '| lm_head:4b | 6.4 | 20.0% | 100 | 5% (2%) | 2.2 | 12.8 | 20.0% | 50 | 2% (1%) | 1.1 |',
            '| ssd_wait | 6.4 | 20.0% | 12.8 | 20.0% |', '| serial | 8.0 | 25.0% | 16.0 | 25.0% |', '| tail | 3.2 | 10.0% | 6.4 | 10.0% |',
            'Prefill totale: S 32 ms (64 token), N 64 ms (64 token)',
            'Prefill totale: S 1000 ms (2000 token), N 2000 ms (2000 token)',
            ### prefill per backend: G falls back to CPU only when FAKE_NO_GPU is set, so here it runs; split diverges at 20
            '| S cpu (SME, il default) | 1.00 (±0.00) | 2000 | 100 | uguali |', '| N neon | 2.00 (±0.00) | 1000 | 100 | uguali |',
            '| G gpu | 0.50 (±0.00) | 4000 | 100 | uguali |', '| P split | 0.40 (±0.00) | 5000 | 100 | diverge al token 20 |',
            '| GS condiviso GPU, instradati CPU, hyper NEON | 1.17 (±0.00) | 1709 | 100 | diverge al token 10 | 0/2 | n/d | 7 |',
            '| GSH condiviso GPU, instradati CPU, hyper SME | 0.90 (±0.00) | 2222 | 100 | uguali |',
            '| GH hyper GPU, condiviso SME, instradati CPU | 0.90 (±0.00) | 2222 | 100 | uguali |',
            'MODEL_METAL_SHARED=1 MODEL_SME_HYPER=0) | NO | 10 |', 'MODEL_METAL_SHARED=1 MODEL_SME_HYPER=1) | si |',
            'MODEL_METAL_HYPER=1 MODEL_SME_SHARED=1) | si |', 'Go/no-go B', 'Prefill totale: S 1000 ms, GS 1170 ms',
            '| H hybrid | 0.90 (±0.00) | 2222 | 100 | uguali |',
            '| h cpu + hyper su NEON, come prima (MODEL_SME_HYPER=0) | 1.30 (±0.00) | 1538 | 100 | diverge al token 10 |',
            'Prefill totale: S 1000 ms, h 1300 ms (+30.0%)', '| hyper:bf16 | 200.0 | 450 | 500.0 | 180 | 2.50 |',
            '| S default | si |  |', '| h hyper su NEON, come prima (MODEL_SME_HYPER=0) | NO | 10 |',
            '| s esperto condiviso su NEON, come prima (MODEL_SME_SHARED=0) | NO | 14 |', '| s cpu + esperto condiviso su NEON, come prima (MODEL_SME_SHARED=0) | 1.10 (±0.00) | 1818 | 100 | diverge al token 14 |',
            'Prefill totale: S 1000 ms, s 1100 ms (+10.0%)', '| shared_gate_up:bf16 | 100.0 | 400 | 200.0 | 200 | 2.00 |',
            '| e passi elementwise su main, come prima (MODEL_ELEMENTWISE=0) | si |  |', 'Prefill totale: S 1000 ms, e 1250 ms (+25.0%)',
            "| d scansione DeltaNet diretta a un'unita per thread, come prima (MODEL_DELTANET_HEAD_UNITS=0) | si |  |",
            '| o esperto condiviso dopo gli esperti instradati, come prima (MODEL_SHARED_OVERLAP=0) | si |  |',
            '| r selezione del router sul thread principale e scansione delle rotte per esperto, come prima (MODEL_ROUTE_LISTS=0) | si |  |',
            '| p letture PLE un blocco alla volta con main in attesa, come prima (MODEL_PLE_PIPELINE=0) | si |  |',
            '| t prodotto del router del decode in quattro compiti, come prima (MODEL_ROUTER_TASKS=0) | si |  |', 'decode, prodotto del router del decode in quattro compiti',
            '| a attivazioni SME preparate di nuovo per ogni esperto, come prima (MODEL_SME_ACT_REUSE=0) | si |  |',
            "| m unione dei chunk dell'attenzione sul thread principale, come prima (MODEL_ATTN_MERGE_POOL=0) | si |  |",
            '| f lettura hyper del decode con prodotto up, sigmoide e somma in passi separati, come prima (MODEL_HYPER_FUSE=0) | si |  |',
            '| l operandi int16 SME convertiti con aritmetica per ogni peso, come prima (MODEL_SME_S16_LUT=0) | si |  |',
            '| 4 proiezione di ingresso DeltaNet a quattro matrici su NEON, come prima (MODEL_SME_DELTA4=0) | si |  |',
            '| serial | 250.0 | 500.0 |',
            ### numerics: NEON is the scale, the old hyper default (smaller noise) is closer, the elementwise pass and the repeated default are bit for bit
            '| N prefill NEON | ', 'la scala (percorso equivalente) |', '| h hyper su NEON, come prima | ', '| s esperto condiviso su NEON, come prima | ', '| 4 proiezione di ingresso DeltaNet a quattro matrici su NEON, come prima | ', '| e passi elementwise su main, come prima | 10/10 | 1 | 0.00e+00 | 0.00e+00 | 0.00e+00 | identico bit a bit al default |',
            '| R default di nuovo (rumore di fondo) | 10/10 | 1 | 0.00e+00 | 0.00e+00 | 0.00e+00 | identico bit a bit al default |',
            '| h | wiki | 512 | ', '| h | reasoning | 2000 | ']
    assert metal_failure(dict(MODEL_PREFILL='gpu'), [dict(m=dict(metal_requested_backend='gpu',
           metal_executed_backend='gpu', metal_available=True, metal_commands=1, metal_dispatches=0))])
    for key, name, env in GO_B_ARMS:
        assert f'{key} {name} 64:' in text and f'| {key} | reasoning | 2000 |' in text
        branch, mask = ('hyper', 512) if key == 'GH' else ('shared', 256)
        good = dict(metal_requested_backend='hybrid', metal_executed_backend='hybrid', metal_available=True,
                    metal_commands=1, metal_dispatches=5, metal_requested_mask=mask, metal_executed_mask=mask,
                    metal_op_coverage={branch: 5}, metal_op_fallbacks={branch: 0})
        for bad in (dict(metal_op_coverage={'bf16': 5}), dict(metal_op_fallbacks={branch: 1}), dict(metal_executed_backend='cpu')):
            assert metal_failure(env, [dict(m=good), dict(m={**good, **bad})])
    assert 'E escluso: pipeline' in text and 'B escluso: copertura parziale' in text
    assert '| P split (MODEL_PREFILL=split) | NO | 20 |' in text
    assert re.search(r'^\| G gpu \| .* PIU LONTANO', text, re.M)
    assert 'H hybrid 64:' in text and 'H | wiki | 512' in text
    missing = [w for w in want if w not in text]
    if missing: sys.exit('selftest kernels: nel report manca:\n  ' + '\n  '.join(missing) + '\n\n' + text[-6000:])
    assert re.search(r'^\| h hyper su NEON, come prima \| .* \| piu vicino al default del NEON \(\d+\.\dx meno KL\) \|$', text, re.M), text[-3000:]
    assert re.search(r'^\| s esperto condiviso su NEON, come prima \| .* \| PIU LONTANO dal default del NEON \(\d+\.\dx il suo KL\) \|$', text, re.M), text[-3000:]
    assert os.path.exists(f'{OUT}/numerics_S.bin') and 'ATTENZIONE' not in text
    assert os.path.exists(f'{OUT}/kernels_64_S1.txt') and os.path.exists(f'{OUT}/kernels_2000_N2.txt') and os.path.exists(f'{OUT}/prefill_arms.jsonl')
    assert 'thermal: before 100%' in open(f'{OUT}/kernels_64_S1.txt').read()
    log('selftest kernels: report e tabelle come previsti')
    # a GPU-less build: the gpu arm is dropped with a note; a thermal limit seen before a run flags it noisy and waits (the fake limit lasts 3 reads)
    os.environ['FAKE_NO_GPU'] = '1'
    os.environ['FT_FAKE_LIMIT'] = f'{OUT}/limit'
    open(os.environ['FT_FAKE_LIMIT'], 'w').write('3 85')
    open(f'{OUT}/report.md', 'w').close()
    PLENS = (64,)
    kernels()
    text = open(f'{OUT}/report.md').read()
    assert 'questa build non ha un percorso GPU' in text, text[-2000:]
    assert thermal()['limit'] == 100 and not throttled(thermal())
    open(os.environ['FT_FAKE_LIMIT'], 'w').write('5 80')
    th = thermal()
    assert th['limit'] == 80 and throttled(th), th
    assert cool() is False  # the fake limit expires after a few reads: cool() waited it out
    del os.environ['FT_FAKE_LIMIT'], os.environ['FAKE_NO_GPU']
    os.remove(f'{OUT}/membw.json'), os.remove(f'{OUT}/computepeak.json')  # none in the invocation: the ceiling columns say so
    open(f'{OUT}/report.md', 'w').close()
    kernels()
    text = open(f'{OUT}/report.md').read()
    assert 'n/d (il passo membw non e stato eseguito' in text and 'n/d, il passo computepeak non e stato eseguito' in text


def selftest():
    import random
    random.seed(1)
    path = f'{OUT}/synthetic.bin'
    w = [1 / (i + 1) for i in range(256)]
    with open(path, 'wb') as f:
        for t in range(400):
            for layer in range(40):
                es = set()
                while len(es) < 8: es.add(random.choices(range(256), w)[0])
                f.write(struct.pack('<III', 0, layer, 8) + struct.pack('<8H', *es) + struct.pack('<8f', *([0.1] * 8)) + bytes(4096))
    analyze(path, 'dati sintetici (autotest)')
    os.remove(path)
    selftest_kernels()


if __name__ == '__main__':
    {'matrix': matrix, 'check': check, 'profile': profile, 'membw': membw, 'computepeak': computepeak, 'kernels': kernels, 'numerics': numerics, 'capture': capture, 'energy': energy, 'analyze': analyze, 'selftest': selftest}[sys.argv[1]]()
PY
export FT_MEMS=${FT_MEMS:-8G,6G,10G} FT_ROUNDS=${FT_ROUNDS:-1}
export FT_OUT=$OUT FT_WORK=$WORK FT_BIN=$WORK/model FT_ENERGY=$WORK/energy FT_MEMBW=$WORK/membw FT_COMPUTEPEAK=$WORK/computepeak FT_C2SI=$REPO/build/c2si FT_CORPORA=$CORPORA

if [ $SELFTEST = 1 ]; then
  say "Autotest dell'analisi (dati sintetici, nessun modello)"
  python3 "$OUT/ft.py" selftest; rc=$?
  rm -rf "$OUT"; exit $rc
fi

# ---------------------------------------------------------------- preflight
say "c2si final test  |  uscita: $OUT"
cleanup() {
  [ $KEEP = 1 ] || rm -rf "$WORK"
  say "Pulizia fatta ($( [ $KEEP = 1 ] && echo 'build tenuto per --keep' || echo 'build linkato cancellato' )). Tempo totale: $(( ($(date +%s) - START) / 60 )) minuti."
}
trap cleanup EXIT
trap 'echo; echo "Interrotto."; exit 130' INT TERM
other=$(pgrep -fl "/model serve|c2si (link-staged|mtp-accept|gate)" | grep -v "$WORK" || true)
if [ -n "$other" ]; then echo "C'e' gia' un modello o un link in esecuzione:"; echo "$other"; echo "Aspetta che finisca e rilancia."; exit 1; fi
[ -d "$STG/lowered" ] || { echo "manca $STG/lowered (serve per il link)"; exit 1; }
[ -d "$BF16" ] || { echo "manca $BF16"; exit 1; }
caffeinate -i -w $$ &   # il Mac non va in sleep finche' lo script gira
python3 - <<'PY'
import os, re, subprocess
r = subprocess.run(['memory_pressure', '-Q'], capture_output=True, text=True).stdout
print('RAM libera', re.search(r'(\d+)%', r).group(1) + '%', '| carico', round(os.getloadavg()[0], 1))
PY
echo "Passi: $STEPS. Chiudi i programmi pesanti (browser, IDE): piu' il Mac e' libero, piu' le misure valgono."
echo "Commit sotto test: $(git -C $REPO log -1 --format='%h %s')"
{ echo "# Test unico Qwen4-Mixed-16G ($STAMP)"; echo; echo "Commit: $(git -C $REPO log -1 --format='%h %s')"; } > "$OUT/report.md"
mkdir -p "$WORK"

step() { say "[$(( ($(date +%s) - START) / 60 )) min] PASSO $1"; }

# ---------------------------------------------------------------- link
if has link; then
  step "link: compilo e linko il binario fuso (circa 2 minuti)"
  make -C "$REPO" build/c2si 2>&1 | tail -2
  cd "$STG" || exit 1
  MAN=$(shasum -a 256 layout/shards.json | cut -d' ' -f1)
  REC=$(shasum -a 256 lowered/receipt.json | cut -d' ' -f1)
  QSA=36aec81ebd984275e22f80a73e729954184cc12242bd959a99c01f71c04c474e:$MC/build/qualification-dec/qwen-support/index-weights/receipt.json
  rm -rf "$WORK" && mkdir -p "$STG/tmp"
  env MODELC_THREADS=4 VECLIB_MAXIMUM_THREADS=1 MODELC_TMPDIR=$STG/tmp MODEL_MEMORY=3600M MODEL_THREADS=4 \
    "$REPO/build/c2si" link-staged "$STG/layout" "$MAN" "$REC:$STG/lowered/receipt.json" "$WORK" --target m4 \
    --languages en,it,code,math,reasoning --qsa-context 1048576 --qsa-weights "$QSA" 2>&1 | tail -1
  "$REPO/build/c2si" draft-pack "$BF16" "$WORK/model.draft" 4 2>&1 | tail -1
  python3 "$REPO/tools/route_study/prompts.py" "$CORPORA" "$WORK/model.tokenizer.json" "$REPO/build/c2si" "$WORK/prompts.in" 128
  xcrun clang -O2 "$REPO/tools/energy.c" -o "$WORK/energy" -lIOReport -framework CoreFoundation
  xcrun clang -O2 -mcpu=native "$REPO/tools/membw.c" -o "$WORK/membw" -pthread
  xcrun clang -O2 -mcpu=native "$REPO/tools/computepeak.c" -o "$WORK/computepeak" -pthread
  ls -la "$WORK/model" "$WORK/model.draft" "$WORK/energy" "$WORK/membw" "$WORK/computepeak" | awk '{print "   ", $5, $NF}'
  echo "link ok"
fi
NEEDS_MODEL=0
for st in matrix check profile kernels numerics capture energy; do has $st && NEEDS_MODEL=1; done
[ $NEEDS_MODEL = 0 ] || [ -x "$WORK/model" ] || { echo "manca $WORK/model: lancia anche il passo link"; exit 1; }

has matrix  && { step "matrix: 5 configurazioni x 3 memorie x ABBA (circa 25 minuti)"; python3 "$OUT/ft.py" matrix; }
has check   && { step "check: token identici e prefill NEON, 8G (circa 10 minuti)"; python3 "$OUT/ft.py" check; }
has profile && { step "profile: dove vanno i 35 ms di calcolo (circa 3 minuti)"; python3 "$OUT/ft.py" profile; }
has membw   && { step "membw: tetto di lettura della CPU, 1..N thread (circa 2 minuti, senza modello)"
                 [ -x "$WORK/membw" ] || xcrun clang -O2 -mcpu=native "$REPO/tools/membw.c" -o "$WORK/membw" -pthread || exit 1
                 python3 "$OUT/ft.py" membw; }
has computepeak && { step "computepeak: tetto di calcolo della CPU, NEON e SME, 1..N thread (circa 3 minuti, senza modello)"
                 [ -x "$WORK/computepeak" ] || xcrun clang -O2 -mcpu=native "$REPO/tools/computepeak.c" -o "$WORK/computepeak" -pthread || exit 1
                 python3 "$OUT/ft.py" computepeak; }
has kernels && { step "kernels: profilo per kernel a 8G (64/512/2000 token, SME contro NEON, ABBA, circa 12 minuti) e prefill cpu/neon/gpu/split/hybrid e interruttori a 512/2000/4096 token (circa 35 minuti)"
                 make -C "$REPO" build/c2si 2>&1 | tail -1
                 python3 "$OUT/ft.py" kernels; }
has numerics && { step "numerics: logit dopo il prefill, default contro NEON e ogni interruttore, 5 domini x 512/2000 token (circa 12 minuti)"
                 make -C "$REPO" build/c2si 2>&1 | tail -1
                 python3 "$OUT/ft.py" numerics; }
has capture && { step "capture: rotte degli esperti per gli studi offline (circa 6 minuti)"; python3 "$OUT/ft.py" capture; }
has energy  && { step "energy: NEON/SME e thread, joule per token (circa 10 minuti)"; python3 "$OUT/ft.py" energy; }
has analyze && [ -f "$OUT/routes.bin" ] && { step "analyze: prefisso su traccia e miss per layer (circa 3 minuti)"; python3 "$OUT/ft.py" analyze; }

say "FINITO. Report completo: $OUT/report.md"
echo "Dimmi 'finito' e commento i numeri."
