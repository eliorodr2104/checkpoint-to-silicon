#!/bin/bash
# final_test.sh: il test unico su Qwen4-Mixed-16G (M4, 16 GB). Lancialo quando il Mac e' libero.
#
#   tools/final_test.sh                       tutto (circa 60-75 minuti, RAM del modello mai oltre 10 GiB)
#   tools/final_test.sh --steps matrix,profile   solo alcuni passi (link,matrix,check,profile,membw,kernels,capture,energy,analyze)
#   tools/final_test.sh --steps link,membw,kernels   tetto di banda della CPU e profilo per kernel (circa 15 minuti)
#   tools/final_test.sh --steps link,matrix --mem 10G --rounds 2   solo il matrix a 10G, ABBA ripetuto due volte (circa 15 minuti)
#   tools/final_test.sh --keep                non cancella il build linkato alla fine
#   tools/final_test.sh --selftest            prova analisi, membw e kernels su dati sintetici e binari finti (nessun modello, pochi secondi)
#
# Passi: link (binario fuso) > matrix (6/8/10 GiB, 5 configurazioni in ABBA) > profile (dove vanno i 35 ms di calcolo)
#        > membw (tetto di lettura della CPU in GB/s, tools/membw.c, circa 2 minuti, nessun modello)
#        > kernels (per classe di kernel: ms/token, MB/token, GB/s, % del tetto; prefill SME contro NEON a 64/512/2000 token)
#        > capture (rotte degli esperti per gli studi offline) > energy (NEON/SME e thread, joule per token, senza sudo)
#        > analyze (prefisso su traccia e miss per profondita' di layer, dal file di rotte)
# Risultati: build/final-test/<data>/ (report.md, *.json, routes.bin). build/ e' ignorata da git.
# Durante la misura non usare il Mac: se e' occupato lo script aspetta (fino a 4 minuti per corsa) e poi segna la corsa RUMOROSA.

set -u -o pipefail
REPO=/Users/mac/Projects/Personal/active/C2Si
MC=/Users/mac/Projects/Personal/active/modelc
STG=$MC/data/builds/qwen4-mixed/staged-16p0
WORK=$STG/finaltest
CORPORA=$MC/data/corpora
BF16=$MC/data/models/qwen4-35b-a3b
STAMP=$(date +%Y%m%d-%H%M)
OUT=$REPO/build/final-test/$STAMP
STEPS=link,matrix,profile,membw,kernels,capture,energy,analyze
KEEP=0
SELFTEST=0
while [ $# -gt 0 ]; do
  case $1 in
    --steps) STEPS=$2; shift ;;
    --keep) KEEP=1 ;;
    --mem) FT_MEMS=$2; shift ;;       # solo queste memorie per il passo matrix, es. --mem 10G
    --rounds) FT_ROUNDS=$2; shift ;;  # quante volte ripetere l'ordine ABBA (default 1)
    --selftest) SELFTEST=1 ;;
    -h|--help) sed -n 2,17p "$0"; exit 0 ;;
    *) echo "opzione sconosciuta: $1"; exit 2 ;;
  esac
  shift
done
mkdir -p "$OUT"
START=$(date +%s)
say() { printf '\n\033[1m%s\033[0m\n' "$*"; }
has() { case ",$STEPS," in *",$1,"*) return 0 ;; esac; return 1; }

# ---------------------------------------------------------------- python: misure, riepiloghi, analisi
cat > "$OUT/ft.py" <<'PY'
#!/usr/bin/env python3
import collections, json, mmap, os, re, struct, subprocess, sys, threading, time

BIN = os.environ.get('FT_BIN', '')
OUT = os.environ['FT_OUT']
WORK = os.environ.get('FT_WORK', '')
ENERGY = os.environ.get('FT_ENERGY', '')
MEMBW = os.environ.get('FT_MEMBW', '')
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


def sysinfo():
    free = re.search(r'free percentage: (\d+)%', subprocess.run(['memory_pressure', '-Q'], capture_output=True, text=True).stdout)
    swap = re.search(r'used = ([\d.]+)M', subprocess.run(['sysctl', '-n', 'vm.swapusage'], capture_output=True, text=True).stdout)
    lvl = subprocess.run(['sysctl', '-n', 'kern.memorystatus_vm_pressure_level'], capture_output=True, text=True).stdout.strip()
    return dict(load=os.getloadavg()[0], free=int(free.group(1)) if free else -1, swap=float(swap.group(1)) if swap else 0.0,
                level=int(lvl or 1))


def fmt(s): return f"carico {s['load']:.1f} | RAM libera {s['free']}% | swap {s['swap']:.0f} MB | pressione {PRESSURE.get(s['level'], s['level'])}"


def calm(limit=240):
    """Waits for the CPU to be quiet (<25% busy). Returns (sysinfo, noisy)."""
    if os.environ.get('FT_FAKE'): return sysinfo(), False
    t = time.time()
    while True:
        busy = cpu_busy()
        if busy < 25: return sysinfo(), False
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
    full = dict(os.environ); full.update(env)
    stop = threading.Event()

    def beat():
        while not stop.wait(30): log(f'   ... {label} in corso | {fmt(sysinfo())}')
    threading.Thread(target=beat, daemon=True).start()
    t = time.time()
    try:
        r = subprocess.run([*wrap, BIN, 'serve'], input=request, capture_output=True, text=True, env=full, timeout=timeout)
    finally:
        stop.set()
    s1 = sysinfo()
    noisy = noisy or (s1['level'] >= 2 and s1['level'] > s0['level']) or s1['swap'] - s0['swap'] > 300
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


# ------------------------------------------------------------------ kernels
KLENS = (64, 512, 2000)
KSTEPS = 96


def kernel_prompt(n):
    """A prompt line (count, then ids) of n tokens: the start of a wiki test slice, tokenized with the model's tokenizer."""
    if os.environ.get('FT_FAKE'): return f'{n} ' + ' '.join(str(1000 + i * 17 % 5000) for i in range(n))
    text = open(f'{os.environ["FT_CORPORA"]}/wiki-test.txt', errors='ignore').read()[20000:20000 + 24000]
    out = subprocess.run([os.environ['FT_C2SI'], 'tokenize', f'{WORK}/model.tokenizer.json', '--segments', '-'],
                         input=json.dumps([{'text': text, 'control': False}]), capture_output=True, text=True, check=True).stdout.split()
    ids = out[1:1 + int(out[0])]
    if len(ids) < n: sys.exit(f'kernels: il testo da {len(text)} caratteri da solo {len(ids)} token, ne servono {n}')
    return f'{n} ' + ' '.join(ids[:n])


def parse_profile(stderr):
    """The new profile lines: per-token decode kernels, their total, and the multi-token (prefill) kernels and total."""
    num = lambda l: {k: (float(v) if re.fullmatch(r'[-\d.e+]+', v) else v) for k, v in re.findall(r'(\w+)=(\S+)', l)}
    p = dict(decode={}, prefill={}, total=None, prefill_total=None)
    for l in stderr.split('\n'):
        if l.startswith('profile: kernel name='): d = num(l); p['decode'][d['name']] = d
        elif l.startswith('profile: kernel-total '): p['total'] = num(l)
        elif l.startswith('profile: prefill-kernel name='): d = num(l); p['prefill'][d['name']] = d
        elif l.startswith('profile: prefill-total '): p['prefill_total'] = num(l)
    return p


def mean_of(dicts, keys):
    return {k: sum(d.get(k, 0) for d in dicts) / len(dicts) for k in keys}


def kernels():
    DECODE = ('calls', 'mb', 'wall_us', 'worker_us')
    PREFILL = ('calls', 'mb', 'ms', 'worker_ms', 'gflops')
    arms = [('S', 'default (prefill SME)', {}), ('N', 'prefill NEON', dict(MODEL_PREFILL='neon'))]
    report(f'\n## Profilo per kernel a 8G (MODEL_PROFILE=kernels, {KSTEPS} token generati per corsa; ABBA: S N N S per ogni lunghezza)\n')
    report('Il profilo rallenta un po la corsa: i tok/s qui non vanno confrontati con quelli delle altre tabelle. '
           'ms/token e il tempo di parete delle fasi del pool della classe (la vista del thread principale); '
           '"thread attivi" = tempo occupato sommato dei thread / tempo di parete (10 thread al massimo); '
           'GB/s = MB letti dai pesi / tempo di parete. "fuori dai kernel" = il resto del token (attesa esperti dall SSD, parti seriali, '
           'norme, RoPE, ...). % tetto = GB/s sul tetto assoluto di membw (e, tra parentesi, su quello alla stessa conta di thread).\n')
    for n in KLENS:
        line = kernel_prompt(n)
        runs = collections.defaultdict(list)
        for i, key in enumerate(['S', 'N', 'N', 'S'], 1):
            _, name, extra = next(a for a in arms if a[0] == key)
            log(f'kernels prompt {n} corsa {i}/4: {key} {name}')
            env = dict(BASE, MODEL_MEMORY='8G', MODEL_PROFILE='kernels', **extra)
            r, secs, s0, s1, noisy = run_serve(env, f'generate {KSTEPS}\n{line}\n', f'kernels {n} {key}')
            reqs, prof = parse(r.stdout), parse_profile(r.stderr)
            if len(reqs) != 1 or not prof['decode'] or not prof['total']:
                log(f'    ERRORE: {len(reqs)} risposte, righe kernel {len(prof["decode"])}; stderr: {r.stderr[-300:]}')
                continue
            lines = [l for l in r.stderr.split('\n') if l.startswith('profile: kernel') or l.startswith('profile: prefill')]
            open(f'{OUT}/kernels_{n}_{key}{len(runs[key]) + 1}.txt', 'w').write('\n'.join(lines))
            m = reqs[0]['m']
            runs[key].append(dict(prof=prof, noisy=noisy, tok_s=1000 * len(reqs[0]['tokens']) / m['decode_ms'], prefill_ms=m.get('prefill_ms')))
            log(f'    token {prof["total"]["token_us"] / 1000:.1f} ms | prefill {m.get("prefill_ms")} ms | {fmt(s1)}{"  <-- RUMOROSA" if noisy else ""}')
        with open(f'{OUT}/kernels_runs.jsonl', 'a') as f:
            for key, vs in runs.items():
                for v in vs: f.write(json.dumps(dict(prompt=n, arm=key, noisy=v['noisy'], tok_s=v['tok_s'], prefill_ms=v['prefill_ms'], **v['prof'])) + '\n')
        render_kernels(n, runs, DECODE, PREFILL)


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
    report('| kernel | S ms | S quota | S GFLOP/s | S GB/s | N ms | N quota | N GFLOP/s | N GB/s |')
    report('|---|---|---|---|---|---|---|---|---|')
    allnames = sorted({k for key in pre for k in pre[key]['rows']}, key=lambda k: -pre['S']['rows'].get(k, {}).get('ms', 0))
    for k in allnames:
        cells = []
        for key in ('S', 'N'):
            d, t = pre[key]['rows'].get(k), pre[key]['total']['ms']
            if not d: cells += ['-'] * 4; continue
            cells += [f'{d["ms"]:.1f}', f'{100 * d["ms"] / t:.1f}%' if t else '-',
                      f'{d["gflops"]:.0f}' if d['gflops'] else '-', f'{d["mb"] / d["ms"]:.1f}' if d['mb'] > 0.05 and d['ms'] else '-']
        report(f'| {k} | ' + ' | '.join(cells) + ' |')
    report('')


# ------------------------------------------------------------------ capture
def capture():
    path = f'{OUT}/routes.bin'
    log('cattura rotte: 24 prompt x 128 token (circa 5 minuti)')
    run_serve(dict(BASE, MODEL_MEMORY='8G', MODEL_ROUTE_DUMP=path), open(f'{WORK}/prompts.in').read(), 'capture', timeout=3600)
    size = os.path.getsize(path) if os.path.exists(path) else 0
    report(f'\n## Cattura rotte\n\n`{path}`: {size / 1e6:.0f} MB. Resta li per gli studi offline (cancellalo quando non serve).')


# ------------------------------------------------------------------ check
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
FAKE_MODEL = r'''#!/usr/bin/env python3
import os, sys
lines = sys.stdin.read().split('\n')
steps, n = int(lines[0].split()[1]), int(lines[1].split()[0])
neon = os.environ.get('MODEL_PREFILL') == 'neon'
k = 2.0 if neon else 1.0  # NEON prefill: twice the time of SME
for i in range(steps): print('TOKEN', 1000 + i)
print('METRICS {"decode_ms": %d, "prefill_ms": %.1f, "prompt_tokens": %d}' % (25 * steps, 0.5 * n * k, n))
e = sys.stderr
e.write('profile: kernel name=expert_gate_up:4b calls=48.0 mb=800.000 wall_us=10000.0 worker_us=50000.0 gbps=80.0 gbps_worker=16.0\n')
e.write('profile: kernel name=attn_qkv:4b calls=12.0 mb=200.000 wall_us=4000.0 worker_us=16000.0 gbps=50.0 gbps_worker=12.5\n')
e.write('profile: kernel name=other calls=100.0 mb=0.000 wall_us=2000.0 worker_us=4000.0 gbps=0.0 gbps_worker=0.0\n')
e.write('profile: kernel-total mb=1000.000 wall_us=16000.0 token_us=40000.0 threads=4\n')
e.write('profile: prefill-total tokens=%d ms=%.2f threads=4\n' % (n, 0.5 * n * k))
e.write('profile: prefill-kernel name=expert_gate_up:4b calls=48 mb=700.0 ms=%.2f worker_ms=%.2f gbps=1.0 gflops=%.1f\n' % (0.4 * n * k, 1.6 * n * k, 1000 / k))
e.write('profile: prefill-kernel name=lm_head:4b calls=1 mb=14.0 ms=%.2f worker_ms=%.2f gbps=1.0 gflops=%.1f\n' % (0.1 * n * k, 0.4 * n * k, 100 / k))
'''
FAKE_MEMBW = r'''#!/usr/bin/env python3
for t in range(1, 5):
    print('MEMBW mode=seq threads=%d gbps=%.2f' % (t, 25.0 * t))
    print('MEMBW mode=chunked threads=%d gbps=%.2f' % (t, 22.5 * t))
print('MEMBW_BEST mode=seq gbps=100.00 threads=4')
print('MEMBW_CEILING gbps=100.00 mode=seq threads=4')
'''


def selftest_kernels():
    global BIN, MEMBW
    os.environ['FT_FAKE'] = '1'
    for name, body in (('fakemodel', FAKE_MODEL), ('fakemembw', FAKE_MEMBW)):
        with open(f'{OUT}/{name}', 'w') as f: f.write(body)
        os.chmod(f'{OUT}/{name}', 0o755)
    BIN, MEMBW = f'{OUT}/fakemodel', f'{OUT}/fakemembw'
    membw()
    kernels()
    text = open(f'{OUT}/report.md').read()
    want = ['**Tetto: 100.0 GB/s** (seq, 4 thread)',
            '| expert_gate_up:4b | 10.00 | 25.0% | 800.0 | 80.0 | 5.0 | 80% (80%) |',
            '| attn_qkv:4b | 4.00 | 10.0% | 200.0 | 50.0 | 4.0 | 50% (50%) |',
            '| other | 2.00 | 5.0% | 0.0 | - | 2.0 | - |',
            '| fuori dai kernel | 24.00 | 60.0% | | | | |',
            '| **token** | 40.00 | 100% | 1000.0 | 25.0 | | 25% |',
            '| expert_gate_up:4b | 25.6 | 80.0% | 1000 | 27.3 | 51.2 | 80.0% | 500 | 13.7 |',
            '| lm_head:4b | 6.4 | 20.0% | 100 | 2.2 | 12.8 | 20.0% | 50 | 1.1 |',
            'Prefill totale: S 32 ms (64 token), N 64 ms (64 token)',
            'Prefill totale: S 1000 ms (2000 token), N 2000 ms (2000 token)']
    missing = [w for w in want if w not in text]
    if missing: sys.exit('selftest kernels: nel report manca:\n  ' + '\n  '.join(missing) + '\n\n' + text[-3000:])
    assert os.path.exists(f'{OUT}/kernels_64_S1.txt') and os.path.exists(f'{OUT}/kernels_2000_N2.txt')
    log('selftest kernels: report e tabelle come previsti')
    os.remove(f'{OUT}/membw.json')  # no membw in the invocation: the ceiling columns say so
    open(f'{OUT}/report.md', 'w').close()
    kernels()
    assert 'n/d (il passo membw non e stato eseguito' in open(f'{OUT}/report.md').read()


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
    {'matrix': matrix, 'check': check, 'profile': profile, 'membw': membw, 'kernels': kernels, 'capture': capture, 'energy': energy, 'analyze': analyze, 'selftest': selftest}[sys.argv[1]]()
PY
export FT_MEMS=${FT_MEMS:-8G,6G,10G} FT_ROUNDS=${FT_ROUNDS:-1}
export FT_OUT=$OUT FT_WORK=$WORK FT_BIN=$WORK/model FT_ENERGY=$WORK/energy FT_MEMBW=$WORK/membw FT_C2SI=$REPO/build/c2si FT_CORPORA=$CORPORA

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
  ls -la "$WORK/model" "$WORK/model.draft" "$WORK/energy" "$WORK/membw" | awk '{print "   ", $5, $NF}'
  echo "link ok"
fi
NEEDS_MODEL=0
for st in matrix check profile kernels capture energy; do has $st && NEEDS_MODEL=1; done
[ $NEEDS_MODEL = 0 ] || [ -x "$WORK/model" ] || { echo "manca $WORK/model: lancia anche il passo link"; exit 1; }

has matrix  && { step "matrix: 5 configurazioni x 3 memorie x ABBA (circa 25 minuti)"; python3 "$OUT/ft.py" matrix; }
has check   && { step "check: token identici e prefill NEON, 8G (circa 10 minuti)"; python3 "$OUT/ft.py" check; }
has profile && { step "profile: dove vanno i 35 ms di calcolo (circa 3 minuti)"; python3 "$OUT/ft.py" profile; }
has membw   && { step "membw: tetto di lettura della CPU, 1..N thread (circa 2 minuti, senza modello)"
                 [ -x "$WORK/membw" ] || xcrun clang -O2 -mcpu=native "$REPO/tools/membw.c" -o "$WORK/membw" -pthread || exit 1
                 python3 "$OUT/ft.py" membw; }
has kernels && { step "kernels: profilo per kernel a 8G, prefill SME contro NEON a 64/512/2000 token, ABBA (circa 12 minuti)"
                 make -C "$REPO" build/c2si 2>&1 | tail -1
                 python3 "$OUT/ft.py" kernels; }
has capture && { step "capture: rotte degli esperti per gli studi offline (circa 6 minuti)"; python3 "$OUT/ft.py" capture; }
has energy  && { step "energy: NEON/SME e thread, joule per token (circa 10 minuti)"; python3 "$OUT/ft.py" energy; }
has analyze && [ -f "$OUT/routes.bin" ] && { step "analyze: prefisso su traccia e miss per layer (circa 3 minuti)"; python3 "$OUT/ft.py" analyze; }

say "FINITO. Report completo: $OUT/report.md"
echo "Dimmi 'finito' e commento i numeri."
