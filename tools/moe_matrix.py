#!/usr/bin/env python3
"""Compare CPU runtime speed and expert residency on a retained MoE build.

  tools/moe_matrix.py prepare OUT --build RETAINED_DIR --model CHECKPOINT --corpora CORPORA
  tools/moe_matrix.py run OUT --base BINARY [--parts ABCD] [--pairs 2] [--budgets 4.7G,6G,8G]
  tools/moe_matrix.py show OUT

Parts: A bench (1,024 prefill + 256 teacher-forced) base vs new, EN/IT x budgets; B ablation at the first budget
(ov: overlap only, pf: + prefetch with LRU, lfu: LFU without prefetch, skip: MODEL_SKIP=0.05); C generate 256
after 1,024, drafts off / on, base vs new; D MODEL_SKIP KL on 257 positions (logits) against tau 0 at the first
budget. Every point runs ABBA (the spec list forward, then reversed) --pairs times. One 30B process at a time.
Before each run: waits for load <= --max-load and free + inactive + purgeable + speculative >= budget + 1 GiB;
a run during which swap grew by more than 200 MB is redone (up to 3 tries; the record keeps swap_delta).
Prepare uses c2si link with schedule.h, forward.h, weights.bin and weights.bin.experts from --keep-build.
Run uses OUT/new by default and gives both binaries its expert payload unless --experts is supplied.
The budgets in this legacy matrix cap expert residency (MODEL_BUDGET). The ablate command uses MODEL_MEMORY for total RAM.
Use a baseline built from the same weights. Only parts A and C require --base. Part D requires NumPy.
Show reports medians and checks output hashes across runtimes. Scores and tokens should match outside the skip case.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]


def sh(*args):
    return subprocess.run(args, capture_output=True, text=True, check=True).stdout


def swap_mb():
    return float(sh('sysctl', '-n', 'vm.swapusage').split('used = ')[1].split('M')[0])


def avail_gib():
    v = {}
    for line in sh('vm_stat').splitlines()[1:]:
        if ':' in line:
            v[line.split(':')[0]] = int(line.split(':')[1].strip().rstrip('.'))
    page = int(sh('sysctl', '-n', 'hw.pagesize'))
    return (v['Pages free'] + v['Pages inactive'] + v['Pages purgeable'] + v['Pages speculative']) * page / 2**30


def prepare(out, args):
    en = (args.corpora / 'wiki-test.txt').read_bytes()[:20000]
    it = [l[9:] for l in (args.corpora / 'it-test.conllu').read_text(encoding='utf-8').splitlines(True)
          if l.startswith('# text = ')][:400]
    prompts = {}
    for lang, text in (('en', en), ('it', ''.join(it).encode())):
        count, *ids = subprocess.run([args.compiler, 'tokenize', args.model], input=text, capture_output=True,
                                    check=True).stdout.split()
        if int(count) != len(ids) or len(ids) < 1280:
            raise ValueError(f'{lang}: expected at least 1,280 token IDs, got {len(ids)}')
        for n in (1280, 1024, 257):
            prompts[f'{lang}.{n}'] = b'%d ' % n + b' '.join(ids[:n])
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run([args.compiler, 'link', args.build / 'schedule.h', args.build / 'weights.bin', out / 'new'],
                   check=True, env=dict(os.environ, MODELC_METAL_HYBRID='0'))
    for name, prompt in prompts.items():
        (out / name).write_bytes(prompt)
    print('prepared', out)


def gate(budget, max_load):
    need = float(budget.rstrip('G')) + 1.0
    while avail_gib() < need or os.getloadavg()[0] > max_load:
        print(f'waiting: avail {avail_gib():.1f} GiB (need {need}), load {os.getloadavg()[0]:.1f}',
              file=sys.stderr, flush=True)
        time.sleep(30)


def runtime_env(args, budget):
    return dict(os.environ, MODEL_EXPERT_FILE=str(args.experts), MODEL_BUDGET=budget,
                MODEL_PREFILL='cpu', MODEL_DECODE='cpu', MODEL_SKIP='0')


def run_one(out, spec, args):
    label, binary, budget, lang, mode, *overrides = spec
    settings = overrides[0] if overrides else {}
    e = runtime_env(args, budget)
    e.update(settings)
    if mode == 'bench':
        cmd, prompt = [binary, 'bench', '1024'], out / f'{lang}.1280'
    else:
        cmd, prompt = [binary, 'generate', '256'], out / f'{lang}.1024'
        if mode == 'off':
            e['MODEL_DRAFT'] = '0'
        else:
            e.pop('MODEL_DRAFT', None)
            e.pop('QWEN_DRAFT', None)
    gate(budget, args.max_load)
    load, swap, avail, t0 = os.getloadavg()[0], swap_mb(), avail_gib(), time.time()
    with open(prompt) as f:
        p = subprocess.run(cmd, stdin=f, capture_output=True, text=True, env=e)
    assert p.returncode == 0, p.stderr
    m = json.loads(p.stdout[p.stdout.index('METRICS') + 8:].splitlines()[0])
    d = m['decode_experts']
    steps = max(m['decode_steps'], 1)
    tokens = m['decode_steps'] + (0 if mode == 'bench' else m['accepted_drafts'] + 1)
    uses = d['hits'] + d['slot_hits'] + d['misses']
    out_lines = ''.join(l for l in p.stdout.splitlines(True) if l.startswith(('TOKEN', 'SCORE')))
    return dict(label=label, binary=str(binary), budget=budget, lang=lang, mode=mode,
                env=','.join(f'{key}={value}' for key, value in settings.items()),
                load=round(load, 1), avail_gib=round(avail, 1), swap_delta=round(swap_mb() - swap),
                wall=round(time.time() - t0, 1), prefill_tps=round(m['prompt_tokens'] / m['prefill_ms'] * 1000, 1),
                tps=round(tokens / m['decode_ms'] * 1000, 2), hit=round((d['hits'] + d['slot_hits']) / max(uses, 1), 4),
                mb_tok=round(d['read_bytes'] / 1e6 / steps, 1), wait_ms_tok=round(d.get('wait_ms', 0) / steps, 1),
                read_ms_tok=round(d['read_ms'] / steps, 1), misses_tok=round(d['misses'] / steps, 1),
                prefetch_tok=round(d.get('prefetches', 0) / steps, 1), drafts=m['accepted_drafts'],
                rss_gib=round(m['peak_rss_bytes'] / 2**30, 2), skipped=d.get('skipped', 0),
                hash=hashlib.md5(out_lines.encode()).hexdigest()[:8] if out_lines else None)


def abba(out, name, specs, args):
    with open(out / f'{name}.jsonl', 'a') as f:
        for _ in range(args.pairs):
            for spec in specs + specs[::-1]:
                for _ in range(3):
                    r = run_one(out, spec, args)
                    if r['swap_delta'] < 200:
                        break
                    print('redo (swap grew)', json.dumps(r), file=sys.stderr, flush=True)
                print(json.dumps(r), flush=True)
                f.write(json.dumps(r) + '\n')
                f.flush()


def kl_part(out, args, vocab):
    def capture(lang, tau, target):
        gate(args.budgets[0], args.max_load)
        env = dict(runtime_env(args, args.budgets[0]), MODEL_SKIP=tau)
        with (out / f'{lang}.257').open('rb') as prompt:
            subprocess.run([args.new, 'logits', '1'], stdin=prompt, stdout=target, env=env, check=True)
        if target.tell() != 257 * vocab * 4:
            raise ValueError(f'{lang}: expected exactly 257 full vocabulary rows')
        target.seek(0)

    with (out / 'D.jsonl').open('a') as report:
        for lang in ('en', 'it'):
            with tempfile.TemporaryFile(dir=out) as baseline:
                capture(lang, '0', baseline)
                for tau in args.taus:
                    baseline.seek(0)
                    with tempfile.TemporaryFile(dir=out) as candidate:
                        capture(lang, tau, candidate)
                        summary = compare_logit_rows(baseline, candidate, vocab, 257)
                    result = dict(lang=lang, budget=args.budgets[0], tau=tau, positions=257, **summary)
                    print(json.dumps(result, allow_nan=False), flush=True)
                    report.write(json.dumps(result, allow_nan=False) + '\n')


def compare_logit_rows(baseline, candidate, vocab, rows):
    import numpy as np

    total = peak = 0.0
    hits = 0
    for _ in range(rows):
        probabilities = []
        winners = []
        for source in (baseline, candidate):
            raw = source.read(vocab * 4)
            if len(raw) != vocab * 4:
                raise ValueError('incomplete vocabulary row')
            values = np.frombuffer(raw, dtype=np.float32).astype(np.float64)
            best = int(values.argmax())
            if not np.isfinite(values[best]):
                raise ValueError('invalid native logit row')
            values -= values[best]
            values -= np.log(np.exp(values).sum())
            probabilities.append(values)
            winners.append(best)
        ref, test = probabilities
        live = np.isfinite(ref)
        if not np.isfinite(test[live]).all():
            raise ValueError('candidate removed a token with positive reference probability')
        kl = float(np.dot(np.exp(ref[live]), ref[live] - test[live]))
        total += kl
        peak = max(peak, kl)
        hits += winners[0] == winners[1]
    if baseline.read(1) or candidate.read(1):
        raise ValueError('unexpected trailing logit rows')
    return dict(kl=round(total / rows, 5), kl_max=round(peak, 4), top1=round(hits / rows, 4))


def run(out, args, vocab):
    base, new, langs, b0 = args.base, args.new, ('en', 'it'), args.budgets[0]
    if 'A' in args.parts:
        for g in args.budgets:
            abba(out, 'A', [(lab, b, g, l, 'bench') for l in langs for lab, b in (('base', base), ('new', new))], args)
    if 'B' in args.parts:
        variants = (('ov', {'MODEL_PREFETCH': '0', 'MODEL_DECAY': '0'}), ('pf', {'MODEL_DECAY': '0'}),
                    ('lfu', {'MODEL_PREFETCH': '0'}), ('new', {}), ('skip', {'MODEL_SKIP': '0.05'}))
        abba(out, 'B', [(lab, new, b0, l, 'bench', env) for l in langs for lab, env in variants], args)
    if 'C' in args.parts:
        for g in args.budgets:
            abba(out, 'C', [(lab, b, g, l, m) for l in langs for m in ('off', 'on')
                            for lab, b in (('base', base), ('new', new))], args)
    if 'D' in args.parts:
        kl_part(out, args, vocab)


def show(out):
    for part in 'ABC':
        path = out / f'{part}.jsonl'
        if not path.exists():
            continue
        groups = {}
        for line in path.read_text().splitlines():
            r = json.loads(line)
            groups.setdefault((r['lang'], r['budget'], r['mode'], r['label']), []).append(r)
        print(f'part {part}: label lang budget mode | n | tok/s median [min-max] | prefill | hit | MB/tok | '
              'wait ms/tok | drafts | load | hashes')
        for (lang, budget, mode, label), rs in sorted(groups.items()):
            tps = [r['tps'] for r in rs]
            med = lambda k: statistics.median(r[k] for r in rs)
            print(f'  {label:5} {lang} {budget:5} {mode:5} | {len(rs)} | {statistics.median(tps):6.2f} '
                  f'[{min(tps):.2f}-{max(tps):.2f}] | {med("prefill_tps"):6.1f} | {med("hit"):.4f} | '
                  f'{med("mb_tok"):6.1f} | {med("wait_ms_tok"):5.1f} | {med("drafts"):4} | '
                  f'{min(r["load"] for r in rs)}-{max(r["load"] for r in rs)} | {sorted({r.get("hash") or "unverified" for r in rs})}')
        # Bit-identity: every runtime and drafts setting must give the same scores / tokens per (lang, budget, kind)
        # (MODEL_SKIP changes the output by design and is left out).
        kinds = {}
        for (lang, budget, mode, label), rs in groups.items():
            if label != 'skip':
                kinds.setdefault((lang, budget, mode == 'bench'), set()).update(r['hash'] for r in rs)
        # Older teacher-forced runs stored a truncated MD5 of empty stdout.
        unavailable = any(None in values or 'd41d8cd9' in values for values in kinds.values())
        bad = {k: v for k, v in kinds.items() if len(v - {None, 'd41d8cd9'}) > 1}
        verdict = f'NO {bad}' if bad else 'unverified (no output checksum)' if unavailable else 'yes'
        print('  bit-identical across runtimes:', verdict)
    if (out / 'D.jsonl').exists():
        print('part D (MODEL_SKIP KL against tau 0):')
        print((out / 'D.jsonl').read_text(), end='')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=('prepare', 'run', 'show'))
    p.add_argument('out', type=Path)
    p.add_argument('--parts', default='ABCD')
    p.add_argument('--pairs', type=int, default=2)
    p.add_argument('--budgets', default='4.7G,6G,8G')
    p.add_argument('--taus', default='0.02,0.05,0.1')
    p.add_argument('--max-load', type=float, default=12)
    p.add_argument('--build', type=Path, help='retained --keep-build directory for prepare')
    p.add_argument('--model', type=Path, help='checkpoint directory for prepare')
    p.add_argument('--corpora', type=Path, help='corpus directory for prepare')
    p.add_argument('--compiler', type=Path, default=ROOT / 'build/c2si')
    p.add_argument('--base', type=Path, help='baseline binary for parts A and C')
    p.add_argument('--new', type=Path, help='candidate binary for run (default OUT/new)')
    p.add_argument('--experts', type=Path, help='common expert payload for run (default NEW.experts)')
    args = p.parse_args()
    out = args.out.resolve()
    if args.command == 'show':
        show(out)
        return
    if args.command == 'prepare':
        if not (args.build and args.model and args.corpora):
            p.error('prepare requires --build, --model and --corpora')
        args.build, args.model, args.corpora = (path.resolve() for path in (args.build, args.model, args.corpora))
        args.compiler = args.compiler.absolute()
        files = [args.build / name for name in ('schedule.h', 'forward.h', 'weights.bin', 'weights.bin.experts')]
        files += [args.compiler, args.model / 'tokenizer.json', args.corpora / 'wiki-test.txt', args.corpora / 'it-test.conllu']
        for path in files:
            if not path.is_file():
                p.error(f'missing input: {path}')
        try:
            prepare(out, args)
        except ValueError as exc:
            p.error(str(exc))
        return

    if not args.parts or set(args.parts) - set('ABCD'):
        p.error('--parts must contain A, B, C or D')
    if ('A' in args.parts or 'C' in args.parts) and args.base is None:
        p.error('parts A and C require --base')
    if not args.max_load >= 0 or (args.pairs < 1 and any(part in args.parts for part in 'ABC')):
        p.error('--max-load must be nonnegative and --pairs positive for parts A, B and C')
    args.budgets, args.taus = args.budgets.split(','), args.taus.split(',')
    try:
        if any(not budget.endswith('G') or not 0 < float(budget[:-1]) < math.inf for budget in args.budgets):
            raise ValueError('--budgets requires positive GiB values with a G suffix')
        if 'D' in args.parts and any(not 0 <= float(tau) <= 1 for tau in args.taus):
            raise ValueError('--taus must be between zero and one')
    except ValueError as exc:
        p.error(str(exc))
    args.new = (args.new or out / 'new').resolve()
    args.base = args.base.resolve() if args.base else None
    args.experts = (args.experts or Path(f'{args.new}.experts')).resolve()
    files = [args.new, args.experts] + ([args.base] if args.base else [])
    for length, parts in ((1280, 'AB'), (1024, 'C'), (257, 'D')):
        if any(part in args.parts for part in parts):
            files += [out / f'{lang}.{length}' for lang in ('en', 'it')]
    for path in files:
        if not path.is_file():
            p.error(f'missing input: {path}')
    info = json.loads(sh(args.new, 'info'))
    expert_bytes = args.experts.stat().st_size
    if info.get('expert_file_bytes', expert_bytes) != expert_bytes:
        p.error('expert payload size differs from the candidate schedule')
    if args.base and ('A' in args.parts or 'C' in args.parts):
        base = json.loads(sh(args.base, 'info'))
        for key in ('weights_bytes', 'vocab_size', 'readout_rows', 'layers', 'expert_file_bytes'):
            if key in info and key in base and info[key] != base[key]:
                p.error(f'baseline and candidate differ in {key}')
    run(out, args, info['vocab_size'])


if __name__ == '__main__':
    main()
