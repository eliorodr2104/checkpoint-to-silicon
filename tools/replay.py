#!/usr/bin/env python3
"""Replay of speculative decoding on a compiled binary's greedy answers.

Greedy output does not depend on the drafts, only the number of passes does. So the binary answers a fixed set of
EN/IT chat prompts once (`serve`, drafts off), its verification costs are measured (`bench` with MODEL_BENCH_STEP=K:
one pass of K tokens against one decode token), and every drafter is replayed on the answers with those costs:

- prompt lookup with a fixed draft length (0-7) and with the length chosen per step (`choose_depth`, the runtime's
  rule); the replay's passes and accepted drafts equal the runtime's own METRICS (--check runs it, and checks that
  the tokens equal the drafts-off answers);
- synthetic acceptance: a drafter that drafts k tokens every step, each kept with probability a given the earlier
  ones (an MTP head, say). Its speedup is (1 + a + ... + a^k) / (cost(k + 1) + k d), d its own cost per drafted
  token (--draft-cost); the break-even is the a where it is 1, and where it matches prompt lookup.

Answers go to --answers (reused when present: the binary is not run again). New prompts use the checkpoint template.
The compiled executable defaults to build/qwen. Use --binary to select another executable.
Long-context prompts read wiki-test.txt and it-train.conllu from --corpora (default data/corpora).
--context N asks instead for summaries of 16 texts of about N tokens (8 EN, 8 IT); the costs are then also measured
after N tokens, and the runtime's rule interpolates between the two contexts at each step's position, as
choose_depth does between TUNE_VERIFY_COST and TUNE_VERIFY_COST_LONG.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if __package__ in ('', None):
    sys.path.insert(0, str(ROOT))
from tools.model_spec import TextSpec, hashes, native_context, read_text_spec

SYSTEM = 'You are Qwen, created by Alibaba Cloud. You are a helpful assistant.'
PROMPTS = [
    'What is the difference between weather and climate? Answer in a short paragraph.',
    'Give me five tips to sleep better.',
    'Explain how a refrigerator keeps food cold.',
    'Write a short email to my landlord saying the kitchen tap is leaking and asking when it can be fixed.',
    'What are the pros and cons of working from home?',
    'Summarize the plot of Romeo and Juliet in a few sentences.',
    'How do I make a simple tomato sauce for pasta?',
    'Why is the sky blue? Explain it to a ten-year-old.',
    'Qual è la differenza tra un virus e un batterio? Rispondi in breve.',
    'Dammi cinque consigli per imparare una lingua straniera.',
    'Spiegami come funziona un pannello solare.',
    'Scrivi una breve email al mio capo per chiedere un giorno di ferie venerdì prossimo.',
    'Quali sono i vantaggi e gli svantaggi di vivere in una grande città?',
    'Riassumi la trama dei Promessi sposi in poche frasi.',
    'Come si prepara un buon risotto alla milanese?',
    'Perché le foglie cambiano colore in autunno? Spiegalo a un bambino.',
]
DEPTH = 7  # the runtime's DRAFT_MAX


def tokenize(model, text):
    out = subprocess.run([ROOT / 'build/c2si', 'tokenize', model], input=text, capture_output=True,
                         text=True, check=True).stdout.split()
    return [int(x) for x in out[1:]]


def serve(binary, requests, env):
    """(tokens, metrics) per (ids, limit) request, from one resident `serve` process."""
    lines = ''.join(f'generate {limit}\n{len(ids)} {" ".join(map(str, ids))}\n' for ids, limit in requests)
    out = subprocess.run([binary, 'serve'], input=lines, capture_output=True, text=True, check=True,
                         env={**os.environ, **env}).stdout
    answers, tokens = [], []
    for line in out.splitlines():
        if line.startswith('TOKEN '):
            tokens.append(int(line.split()[1]))
        elif line.startswith('METRICS '):
            answers.append((tokens, json.loads(line[8:])))
            tokens = []
    if len(answers) != len(requests) or tokens:
        raise ValueError(f'native serve returned {len(answers)} complete replies for {len(requests)} requests')
    return answers


def verify_costs(binary, ids, prompt, rounds):
    """Time of one pass of K = 1..DEPTH+1 tokens over one decode token: least of `rounds` runs, order reversed
    every other round (A B ... B A)."""
    best = {}
    request = f'{len(ids)} {" ".join(map(str, ids))}\n'
    for r in range(rounds):
        steps = range(1, DEPTH + 2) if r % 2 == 0 else range(DEPTH + 1, 0, -1)
        for k in steps:
            out = subprocess.run([binary, 'bench', str(prompt)], input=request, capture_output=True, text=True,
                                 check=True, env={**os.environ, 'MODEL_BENCH_STEP': str(k)}).stdout
            m = json.loads(out[out.index('METRICS ') + 8:])
            best[k] = min(best.get(k, float('inf')), m['decode_ms'] / m['decode_steps'])
    return [best[k] / best[1] for k in range(1, DEPTH + 2)]


def lookup(context, most):
    """The runtime's lookup_draft: what followed the latest earlier occurrence of the last 4, 3 or 2 tokens."""
    length = len(context)
    for n in (4, 3, 2):
        if length <= n:
            continue
        tail = context[-n:]
        for j in range(length - n - 1, -1, -1):
            if context[j:j + n] == tail:
                return n, context[j + n:min(j + n + most, length)]
    return 0, []


class Costs:
    """Verification costs at a position: short (measured after 256 tokens) up to 256, long (after `at` tokens)
    from `at` on, linear in between (native.c's verify_costs)."""

    def __init__(self, short, long=None, at=4096):
        self.short, self.long, self.at = short, long or short, at

    def __call__(self, position):
        f = 0.0 if position <= 256 else 1.0 if position >= self.at else (position - 256) / (self.at - 256)
        return [s + f * (l - s) for s, l in zip(self.short, self.long)]


class Depth:
    """The runtime's choose_depth and learn_depth (native.c), in the same double arithmetic: per match length, a
    running estimate of the chance that draft i is kept given drafts 1..i-1 were; the depth k maximizes
    (1 + a1 + a1 a2 + ... + a1..ak) / cost[k], cost at the step's position. One per process: a serve session learns
    across requests."""

    def __init__(self, cost):
        self.cost, self.keep = cost if isinstance(cost, Costs) else Costs(cost), [[0.5] * DEPTH for _ in range(5)]

    def choose(self, match, available, position):
        cost = self.cost(position)
        best, value, expected, chain = 0, 1.0, 1.0, 1.0
        for k in range(1, available + 1):
            chain *= self.keep[match][k - 1]
            expected += chain
            if expected / cost[k] > value:
                best, value = k, expected / cost[k]
        return best

    def learn(self, match, known, kept):
        for i in range(min(known, kept + 1)):
            self.keep[match][i] += ((i < kept) - self.keep[match][i]) / 16


def replay(prompt, answer, limit, cost, fixed, stats=None):
    """Passes, accepted drafts and relative cost of decoding `answer` after `prompt` with prompt lookup, as
    run_tokens does; cost(position)[k] is a pass that verifies k drafts there. fixed: at most that many drafts, or a
    Depth that chooses them per step."""
    depth = fixed if isinstance(fixed, Depth) else None
    ids, produced, steps, accepted, spent = list(prompt), 0, 0, 0, 0.0
    end = answer[-1] if len(answer) < limit else None  # the answer stopped on an end token
    while True:
        ids.append(answer[produced])
        produced += 1
        if produced == len(answer):
            break
        steps += 1
        room = limit - produced
        n, draft = lookup(ids, min(DEPTH, room))
        at = len(ids) - 1  # the pass's first position, as the runtime's choose_depth sees it
        k = depth.choose(n, len(draft), at) if depth else min(len(draft), fixed)
        kept, done = 0, False
        while kept < k and draft[kept] == answer[produced + kept]:
            kept += 1
            if answer[produced + kept - 1] == end or produced + kept == limit:
                done = True
                break
        if depth and draft and not done:  # the token after the kept drafts is known too
            depth.learn(n, min(kept + 1, len(draft)), kept + (kept < len(draft) and draft[kept] == answer[produced + kept]))
        if stats is not None and n:
            stats.setdefault(n, []).append((len(draft), sum(1 for _ in iter_match(draft, answer[produced:]))))
        spent += cost(at)[k]
        accepted += kept
        ids.extend(answer[produced:produced + kept])
        produced += kept
        if produced == len(answer):
            break
    return steps, accepted, spent


def iter_match(draft, rest):
    for a, b in zip(draft, rest):
        if a != b:
            return
        yield a


def break_even(cost, target, drafting):
    """Per k drafts, the per-token acceptance a at which (1 + a + ... + a^k) / (cost(k + 1) + k drafting)
    reaches target."""
    out = []
    for k in range(1, DEPTH + 1):
        lo, hi, spent = 0.0, 1.0, cost[k] + k * drafting
        if (k + 1) / spent < target:
            out.append(None)
            continue
        for _ in range(60):
            a = (lo + hi) / 2
            lo, hi = (a, hi) if sum(a ** i for i in range(k + 1)) / spent < target else (lo, a)
        out.append(hi)
    return out


def validate_rows(prompts, answers, limit, spec, context):
    if not isinstance(prompts, list) or not prompts or not isinstance(answers, list) or len(prompts) != len(answers):
        raise ValueError('replay requires one complete answer for each prompt')
    for row, (ids, answer) in enumerate(zip(prompts, answers), 1):
        for sequence in (ids, answer):
            if not isinstance(sequence, list) or not sequence or any(type(i) is not int or not 0 <= i < spec.vocab for i in sequence):
                raise ValueError(f'row {row}: empty sequence or token outside checkpoint vocabulary')
        if context and len(ids) + limit > context:
            raise ValueError(f'row {row}: requested generation exceeds context {context}')
        if len(answer) > limit or any(i in spec.stop_ids for i in answer[:-1]) or (len(answer) < limit and answer[-1] not in spec.stop_ids):
            raise ValueError(f'row {row}: answer length or stop token disagrees with the checkpoint')


def prompt_texts(args):
    texts = PROMPTS
    if args.context:  # about 4 characters per token in EN, 3.5 in IT
        en = (args.corpora / 'wiki-test.txt').read_text()
        treebank = args.corpora / 'it-train.conllu'
        if treebank.is_file():
            it = '\n'.join(line[9:] for line in treebank.read_text().splitlines() if line.startswith('# text = '))
        else:
            it = (args.corpora / 'it-train.txt').read_text()
        texts = [en[i * 4 * args.context:(i + 1) * 4 * args.context] + '\n\nSummarize the text above in a few sentences.'
                 for i in range(8)]
        texts += [it[i * 7 * args.context // 2:(i + 1) * 7 * args.context // 2]
                  + '\n\nRiassumi il testo qui sopra in poche frasi.' for i in range(8)]
    return texts


def replay_identity(args, texts):
    # Local cache identity. Replacing the binary or its sidecar invalidates a live replay.
    def stamp(path):
        status = path.stat()
        return [str(path.resolve()), status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns, status.st_ctime_ns]

    payload = Path(os.environ.get('MODEL_EXPERT_FILE') or os.environ.get('QWEN_EXPERT_FILE') or str(args.binary) + '.experts')
    files = [args.model / name for name in ('config.json', 'generation_config.json', 'tokenizer.json',
                                             'tokenizer_config.json', 'chat_template.jinja')]
    settings = {k: v for k, v in os.environ.items() if k.startswith(('MODEL_', 'QWEN_'))}
    digest = hashlib.sha256(json.dumps([SYSTEM, texts, settings], sort_keys=True).encode()).hexdigest()
    return {'binary': stamp(args.binary), 'experts': stamp(payload) if payload.is_file() else None,
            'metadata': hashes([f for f in files if f.is_file()]), 'context': args.context,
            'workload_sha256': digest}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--binary', type=Path, default=ROOT / 'build/qwen', help='compiled executable (default build/qwen)')
    p.add_argument('--model', type=Path, default=ROOT / 'data/models/qwen2.5-0.5b-instruct', help='tokenizer')
    p.add_argument('--corpora', type=Path, default=ROOT / 'data/corpora', help='corpus directory (default data/corpora)')
    p.add_argument('--answers', type=Path, required=True, help='greedy answers (JSON), written when missing')
    p.add_argument('--limit', type=int, help='tokens per answer (new answers default to 256)')
    p.add_argument('--costs', help='K = 1..8 verification costs, comma-separated (default: measured)')
    p.add_argument('--rounds', type=int, default=4, help='rounds of the cost measurement')
    p.add_argument('--draft-cost', type=float, default=0.0,
                   help='cost of drafting one token for the synthetic drafter, in decode tokens (an MTP forward)')
    p.add_argument('--check', action='store_true', help='run the binary with drafts and compare tokens and counts')
    p.add_argument('--context', type=int, default=0, help='summaries of texts of about this many tokens')
    p.add_argument('--costs-long', help='the costs after --context tokens (default: measured)')
    args = p.parse_args()
    args.binary = args.binary.resolve()
    cached = json.loads(args.answers.read_text()) if args.answers.is_file() else None
    if args.limit is None:
        args.limit = cached['limit'] if cached else 256
    if type(args.limit) is not int or args.limit < 1 or args.rounds < 1 or args.context < 0:
        p.error('limit and rounds must be positive and context must be nonnegative')
    live = cached is None or args.check or not args.costs or (args.context and not args.costs_long)
    if live or (args.model / 'config.json').is_file():
        spec = read_text_spec(args.model)
    elif cached.get('text_spec'):
        spec = TextSpec(**cached['text_spec'])
    else:
        p.error('legacy offline answers need --model to validate the vocabulary and stop IDs')
    info = json.loads(subprocess.check_output([args.binary, 'info'])) if live else {}
    context = native_context(spec, info)
    texts = prompt_texts(args) if live else None
    identity = replay_identity(args, texts) if live else None

    if cached is not None:
        data = cached
        if data['limit'] != args.limit or ('context' in data and data['context'] != args.context):
            p.error('cached workload differs from --limit or --context')
        if live and data.get('source') != identity:
            p.error('cached answers have a different or unknown source. Choose a new --answers path for live replay')
    else:
        from frontend.chat.template import template
        render = template(args.model)
        config = json.loads((args.model / 'config.json').read_text())
        system = [{'role': 'system', 'content': SYSTEM}] if config.get('model_type') == 'qwen2' else []
        prompts = [tokenize(args.model, render([*system, {'role': 'user', 'content': text}])) for text in texts]
        if any(not ids or any(i < 0 or i >= spec.vocab for i in ids) or (context and len(ids) + args.limit > context) for ids in prompts):
            p.error('prompt or requested generation is outside the vocabulary or context of this binary')
        answers = serve(args.binary, [(ids, args.limit) for ids in prompts], {'MODEL_DRAFT': '0'})
        data = {'source': identity, 'text_spec': vars(spec), 'context': args.context, 'limit': args.limit, 'prompts': prompts, 'answers': [tokens for tokens, _ in answers]}
        validate_rows(prompts, data['answers'], args.limit, spec, context)
        with args.answers.open('x') as out:
            json.dump(data, out)
    limit, prompts, answers = data['limit'], data['prompts'], data['answers']
    validate_rows(prompts, answers, limit, spec, context)
    wiki = None
    if not args.costs or (args.context and not args.costs_long):
        wiki = tokenize(args.model, (args.corpora / 'wiki-test.txt').read_text()[:5 * (args.context + 256) + 8000])
    if wiki is not None:
        required = max(384 if not args.costs else 0, args.context + 128 if args.context and not args.costs_long else 0)
        if len(wiki) < required or (context and required > context):
            p.error(f'verification cost probes require {required} in-range corpus tokens')
    short = [float(x) for x in args.costs.split(',')] if args.costs else verify_costs(args.binary, wiki[:256 + 128], 256, args.rounds)
    print('verify cost, K = 1..8:', ' '.join(f'{c:.3f}' for c in short))
    long = None
    if args.context:
        long = ([float(x) for x in args.costs_long.split(',')] if args.costs_long
                else verify_costs(args.binary, wiki[:args.context + 128], args.context, args.rounds))
        print(f'verify cost after {args.context} tokens:', ' '.join(f'{c:.3f}' for c in long))
    if any(len(row) != DEPTH + 1 or not all(math.isfinite(x) and x > 0 for x in row) for row in (short, long or short)):
        p.error('verification costs must contain eight positive finite values')
    cost = Costs(short, long, args.context or 4096)
    tokens = sum(len(a) for a in answers)
    print(f'{len(answers)} answers, {tokens} tokens, limit {limit}, prompts {sum(map(len, prompts)) / len(prompts):.0f} tokens on average')

    def run(fixed, cost=cost):
        steps = accepted = 0
        spent = base = 0.0
        for prompt, answer in zip(prompts, answers):
            s, a, c = replay(prompt, answer, limit, cost, fixed)
            steps, accepted, spent, base = steps + s, accepted + a, spent + c, base + s + a
        return steps, accepted, base / spent if spent else 1.0

    results = {}
    choices = [(f'K={k}', k) for k in range(DEPTH + 1)] + [('chosen', Depth(cost))]
    if args.context:  # the depth from the short costs alone, paying the costs at each position
        choices.append(('chosen, short costs', Depth(short)))
    for name, fixed in choices:
        steps, accepted, speedup = results[name] = run(fixed)
        print(f'{name:8s} passes {steps:5d}  accepted {accepted:5d}  speedup {speedup:.3f}')

    stats = {}
    for prompt, answer in zip(prompts, answers):
        replay(prompt, answer, limit, cost, DEPTH, stats)
    print('prompt lookup by match length: steps with a draft, kept per position (draft 1..7, given the earlier kept)')
    for n in sorted(stats):
        rows = stats[n]
        line = []
        for i in range(DEPTH):
            reached = [kept for size, kept in rows if size > i and kept >= i]
            line.append(f'{sum(k > i for k in reached) / len(reached):.2f}' if reached else '  - ')
        print(f'  n={n}: {len(rows):4d} steps  ' + ' '.join(line))

    lookup_best = max(v[2] for v in results.values())
    print(f'break-even acceptance per drafted token, a drafter that drafts every step '
          f'(drafting {args.draft_cost:g} of a token per draft):')
    for label, target in (('speedup 1', 1.0), (f'prompt lookup ({lookup_best:.2f}x)', lookup_best)):
        row = break_even(cost(args.context), target, args.draft_cost)
        print(f'  {label:26s}' + ' '.join(f'k={k + 1}: {"-" if a is None else f"{a:.2f}"}' for k, a in enumerate(row)))

    if args.check:  # the depth chosen per step with the binary's own costs (info), as one serve session
        own = Costs(info['verify'], info.get('verify_long'), info.get('verify_at', 4096))
        for fixed in ['4', None]:
            got = serve(args.binary, [(ids, limit) for ids in prompts], {'MODEL_DRAFT': fixed} if fixed else {})
            same = all(t == a for (t, _), a in zip(got, answers))
            steps = sum(m['decode_steps'] for _, m in got)
            accepted = sum(m['accepted_drafts'] for _, m in got)
            want = run(int(fixed)) if fixed else run(Depth(own), own)
            print(f'check MODEL_DRAFT={fixed or "unset"}: tokens {"identical" if same else "DIFFERENT"}, '
                  f'runtime passes {steps} accepted {accepted}, replay {want[0]} {want[1]}')
            if not same or (steps, accepted) != want[:2]:
                raise ValueError('native token stream or draft counters differ from replay')


if __name__ == '__main__':
    try:
        main()
    except (OSError, KeyError, ValueError, subprocess.SubprocessError) as error:
        raise SystemExit(f'replay: {error}') from None
