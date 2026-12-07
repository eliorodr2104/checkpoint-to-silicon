#!/usr/bin/env python3
"""Long-context evaluation panels: generate them from local data, score a binary on them.

generate: rows of about LENGTH tokens (the model's tokenizer counts them) from data/corpora only, nothing downloaded:
  needle  RULER-style retrieval: passkeys, UUID-like values, multi-key and multi-value needles at depths 5-95% of a
          wiki EN or Italian UD haystack, plus one near the sink and one 4,096 tokens before the question;
  qasc    multi-hop QA: a QASC question's two facts far apart among other QASC facts and wiki paragraphs, the answer
          letter as target;
  code    CPython stdlib (test and valid splits) concatenated by package: the NLL of the last ~512 tokens, and
          "recall the function": the first lines of a function defined in the first half, after its signature;
  math    GSM8K many-shot (worked solutions of the valid split, a test problem's reference solution as target) and
          RULER's variable tracking (a chain of assignments in noise; the variables as target);
  wiki/it long perplexity: continuous EN wiki or Italian UD text, the second half as target.
Each panel and length goes to OUT/<panel>-<k>k.jsonl, one row per line: panel, kind, length, prefix, target (and the
needle's depth). Files that exist are never overwritten.

score: tokenizes prefix and target separately (ids = prefix's + target's), feeds the binary's multi-variant score
("COUNT TARGET IDS", MODEL_SCORE_VARIANTS), and prints per panel, kind and variant the NLL per target token, the exact
matches (every target token the argmax: the greedy answer is the target) and the paired NLL difference to the first
variant. --step scores the targets one token at a time (the decode path).
"""
import argparse
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CORPORA = ROOT / 'data' / 'corpora'


class Tokenizer:
    def __init__(self, modelc, model):
        self.command = [str(modelc), 'tokenize', str(model)]

    def ids(self, text):
        out = subprocess.run(self.command, input=text.encode(), capture_output=True, check=True).stdout.split()
        return [int(x) for x in out[1:]]

    def count(self, text):
        return len(self.ids(text))


# ---- sources ----

def wiki_paragraphs():
    text = (CORPORA / 'wiki-test.txt').read_text()
    return [p.strip() for p in text.split('\n') if len(p.strip()) > 200 and not p.strip().startswith('=')]


def italian_paragraphs():
    # UD sentences joined in order into ~1 KB pieces (the treebank marks few paragraphs).
    pieces, piece = [], ''
    for name in ('it-test.conllu', 'it-dev.conllu'):
        for line in (CORPORA / name).read_text().split('\n'):
            if line.startswith('# text = '):
                piece = (piece + ' ' + line[9:]).strip()
                if len(piece) > 1000: pieces.append(piece); piece = ''
    return pieces


def code_files():
    files = []
    for name in ('code-test.txt', 'code-valid.txt'):
        for chunk in re.split(r'(?m)^(?=# file: )', (CORPORA / name).read_text()):
            if chunk.startswith('# file: '):
                files.append((chunk.split('\n', 1)[0][8:].strip(), chunk))
    files.sort(key=lambda f: f[0])  # by package
    return files


def qa_blocks(name):
    return [b.strip() for b in (CORPORA / name).read_text().split('\n\n') if b.strip().startswith('Question:')]


# ---- row builders: (budget in characters, rng, length in tokens) -> (prefix, target, extra fields) or None ----

def fill(paragraphs, chars, rng):
    start = rng.randrange(len(paragraphs))
    out, used, i = [], 0, start
    while used < chars:
        p = paragraphs[i % len(paragraphs)]
        out.append(p)
        used += len(p) + 2
        i += 1
    return out


def words(rng, n):
    vocabulary = ['amber', 'basil', 'cobalt', 'delta', 'ember', 'fjord', 'garnet', 'harbor', 'indigo', 'juniper',
                  'kestrel', 'lantern', 'meadow', 'nickel', 'orchid', 'pepper', 'quartz', 'raven', 'saffron', 'tundra',
                  'umber', 'violet', 'willow', 'yarrow', 'zephyr', 'falcon', 'granite', 'hazel', 'iris', 'lotus']
    return [rng.choice(vocabulary) + '-' + rng.choice(vocabulary) for _ in range(n)]


def needle_row(kind, depth, italian):  # depth < 0: that many tokens before the question
    def build(chars, rng, length):
        paragraphs = italian_paragraphs() if italian else wiki_paragraphs()
        noun = 'uuid' if kind == 'uuid' else 'number'
        def value():
            if kind == 'uuid': return '%08x-%04x-%04x-%04x-%012x' % tuple(rng.getrandbits(b) for b in (32, 16, 16, 16, 48))
            return str(rng.randrange(1000000, 9999999))
        keys = words(rng, 4 if kind == 'multikey' else 1)
        needles = [(k, value()) for k in keys] if kind != 'multivalue' else [(keys[0], value()) for _ in range(3)]
        intro = ('Some special magic %ss are hidden within the following text. Make sure to memorize them. I will quiz '
                 'you about the %ss afterwards.\n\n' % (noun, noun))
        hay = fill(paragraphs, chars - len(intro) - 400, rng)
        total = sum(len(p) + 2 for p in hay)
        place = depth if depth >= 0 else 1 + depth / length
        # Needles at the depth (fraction of the haystack's characters); several needles spread from it.
        spots = [place] if len(needles) == 1 else [min(0.95, place + 0.15 * i) % 1 for i in range(len(needles))]
        for (k, v), spot in sorted(zip(needles, spots), key=lambda x: -x[1]):
            at, used = 0, 0
            while at < len(hay) and used + len(hay[at]) < spot * total: used += len(hay[at]) + 2; at += 1
            hay.insert(at, 'One of the special magic %ss for %s is: %s.' % (noun, k, v))
        key = keys[0] if kind != 'multikey' else rng.choice(keys)
        answers = [v for k, v in needles if k == key]
        if kind == 'multivalue':
            question = ('\n\nWhat are all the special magic %ss for %s mentioned in the provided text? The special magic '
                        '%ss for %s mentioned in the provided text are' % (noun, key, noun, key))
            # in the order they appear in the text
            order = sorted(answers, key=lambda v: next(i for i, p in enumerate(hay) if v in p))
            target = ' ' + ', '.join(order)
        else:
            question = ('\n\nWhat is the special magic %s for %s mentioned in the provided text? The special magic %s '
                        'for %s mentioned in the provided text is' % (noun, key, noun, key))
            target = ' ' + answers[0]
        return intro + '\n\n'.join(hay) + question, target, {'depth': depth, 'haystack': 'it' if italian else 'en'}
    return build


def qasc_row():
    def build(chars, rng, length):
        items = qa_blocks('reasoning-test.txt')
        item = rng.choice(items)
        lines = item.split('\n')
        get = lambda tag: [l[len(tag):].strip() for l in lines if l.startswith(tag)]
        question, choices, facts, answer = get('Question:')[0], get('Choices:')[0], get('Fact:'), get('Answer:')[0]
        others = [f[5:].strip() for b in items if b != item for f in b.split('\n') if f.startswith('Fact:')]
        wiki = wiki_paragraphs()
        intro = 'Read the facts and passages below, then answer the question.\n\n'
        tail = '\n\nQuestion: %s\nChoices: %s\nAnswer: (' % (question, choices)
        body, used = [], 0
        while used < chars - len(intro) - len(tail):
            p = rng.choice(others) if rng.random() < 0.7 else rng.choice(wiki)
            body.append(p)
            used += len(p) + 1
        # The two facts far apart: one in the first fifth, one in the last fifth.
        body.insert(rng.randrange(len(body) * 4 // 5, len(body)), facts[1])
        body.insert(rng.randrange(0, max(1, len(body) // 5)), facts[0])
        return intro + '\n'.join(body) + tail, answer[1], {}
    return build


def code_row(kind):
    def build(chars, rng, length):
        files = code_files()
        start = rng.randrange(len(files))
        while start > 0 and files[start - 1][0].split('/')[0] == files[start][0].split('/')[0]: start -= 1
        text, i = '', start
        while len(text) < chars:
            text += files[i % len(files)][1] + '\n'
            i += 1
        text = text[:text.rfind('\n', 0, chars) + 1]
        if kind == 'nll':  # the last ~1,800 characters (~512 tokens), cut at a line
            cut = text.rfind('\n', 0, len(text) - 1800) + 1
            return text[:cut], text[cut:], {}
        # recall: a function or method of the first half with at least 3 body lines; its signature after the request
        defs = list(re.finditer(r'(?m)^( *)def ([a-z]\w*)\(.*\):[ \t]*\n', text[:len(text) // 2]))
        rng.shuffle(defs)
        for m in defs:
            indent, body = len(m.group(1)), []
            for line in text[m.end():].split('\n'):
                if line.strip() and len(line) - len(line.lstrip()) <= indent: break
                if line.strip(): body.append(line)
                if len(body) == 3: break
            if len(body) == 3:
                prompt = text[:text.rfind('\n', 0, chars - 600) + 1] + '\n# Recall: the function %s, exactly as defined above.\n%s\n' % (
                    m.group(2), m.group(0).strip())
                return prompt, '\n'.join(l[indent:] for l in body), {'function': m.group(2)}
        return None
    return build


def math_row(kind):
    def build(chars, rng, length):
        if kind == 'manyshot':
            shots, test = qa_blocks('math-valid.txt'), rng.choice(qa_blocks('math-test.txt'))
            question, solution = test.split('\nAnswer:', 1)
            rng.shuffle(shots)
            context, used = [], len(question) + 20
            for s in shots:
                if used + len(s) > chars: break
                context.append(s)
                used += len(s) + 2
            return '\n\n'.join(context) + '\n\n' + question + '\nAnswer:', solution, {}
        # variable tracking: one chain of 5 assignments in repeated noise, as RULER's
        names = [''.join(rng.choice('ABCDEFGHIJKLMNOPQRSTUVWXYZ') for _ in range(5)) for _ in range(5)]
        value = str(rng.randrange(10000, 99999))
        chain = ['VAR %s = %s' % (names[0], value)] + ['VAR %s = VAR %s' % (names[i], names[i - 1]) for i in range(1, 5)]
        noise = 'The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. '
        tail = ('\n\nQuestion: Find all variables that are assigned the value %s in the text above.\nAnswer: According to '
                'the chain of variable assignments in the text above, 5 variables are assigned the value %s, they are:'
                % (value, value))
        pieces = [noise] * max(10, (chars - len(tail)) // len(noise))
        for i, line in enumerate(chain):  # spread in order over the noise
            pieces.insert((i * len(pieces)) // 5 + rng.randrange(max(1, len(pieces) // 6)) + i, '\n' + line + '\n')
        return ''.join(pieces) + tail, ' ' + ' '.join(names), {}
    return build


def perplexity_row(italian):
    def build(chars, rng, length):
        text = '\n\n'.join(fill(italian_paragraphs() if italian else wiki_paragraphs(), chars, rng))[:chars]
        cut = text.rfind(' ', 0, len(text) // 2) + 1
        return text[:cut], text[cut:], {}
    return build


PANELS = {
    'needle': lambda i, n: needle_row(['passkey', 'uuid', 'multikey', 'multivalue'][i % 4],
                                      [0.002, -4096][i - n + 2] if i >= n - 2 else 0.05 + 0.9 * i / max(1, n - 3), i % 2 == 1),
    'qasc': lambda i, n: qasc_row(),
    'code': lambda i, n: code_row('nll' if i % 2 == 0 else 'recall'),
    'math': lambda i, n: math_row('manyshot' if i % 2 == 0 else 'tracking'),
    'wiki': lambda i, n: perplexity_row(False),
    'it': lambda i, n: perplexity_row(True),
}
KINDS = {'code': ['nll', 'recall'], 'math': ['manyshot', 'tracking']}
RATIO = {'needle': 4.0, 'qasc': 4.5, 'code': 3.3, 'math': 3.8, 'wiki': 4.3, 'it': 3.5}  # first guess, chars per token


def generate(args):
    tokenizer = Tokenizer(args.modelc, args.model)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for length, rows in zip(args.lengths, args.rows):
        for panel in args.panels:
            path = out / ('%s-%dk.jsonl' % (panel, length // 1024))
            if path.exists():
                print('%s exists: kept' % path, file=sys.stderr)
                continue
            lines = []
            for i in range(rows):
                build = PANELS[panel](i, rows)
                ratio = RATIO[panel]
                for attempt in range(6):  # the budget scaled until the row fits in 90-100% of the length
                    built = build(int(length * ratio), random.Random(args.seed * 1000003 + i * 7919 + length), length)
                    if built is None: break
                    prefix, target, extra = built
                    n = tokenizer.count(prefix) + tokenizer.count(target)
                    if 0.9 * length <= n <= length: break
                    ratio *= 0.97 * length / n
                if built is None or not 0.9 * length <= n <= length:
                    print('%s row %d: skipped (%s tokens)' % (panel, i, n if built else 'no row'), file=sys.stderr)
                    continue
                kind = extra.pop('kind', None) or (KINDS[panel][i % 2] if panel in KINDS else
                                                   ['passkey', 'uuid', 'multikey', 'multivalue'][i % 4] if panel == 'needle' else panel)
                lines.append(json.dumps(dict(panel=panel, kind=kind, length=length, tokens=n, prefix=prefix,
                                             target=target, **extra)))
                print('%s-%dk row %d: %d tokens (%s)' % (panel, length // 1024, i, n, kind), file=sys.stderr)
            path.write_text('\n'.join(lines) + '\n')


def score(args):
    tokenizer = Tokenizer(args.modelc, args.model)
    rows = []
    for path in args.panels:
        lines = [json.loads(l) for l in Path(path).read_text().split('\n') if l.strip()]
        rows += lines[args.skip:args.skip + args.rows] if args.rows else lines
    variants = args.variants.split(',')
    feed = []
    for r in rows:
        prefix, target = tokenizer.ids(r['prefix']), tokenizer.ids(r['target'])
        ids = prefix + target
        feed.append('%d %d %s\n' % (len(ids), len(target), ' '.join(map(str, ids))))
    env = dict(os.environ, MODEL_SCORE_VARIANTS=args.variants)
    if args.step: env['MODEL_SCORE_STEP'] = '1'
    process = subprocess.Popen([args.binary, 'score'], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env, text=True)
    process.stdin.write(''.join(feed))
    process.stdin.close()
    results, n = {}, 0
    for line in process.stdout:
        if not line.startswith('ROW '): continue
        _, variant, nll, tokens, hits = line.split()
        r = rows[n // len(variants)]
        results.setdefault((r['panel'], r['kind'], r['length']), {}).setdefault(variant, []).append(
            (float(nll), int(tokens), int(hits)))
        print('row %d %s-%s %dk %s: nll/token %.4f, %s/%s hits' % (n // len(variants), r['panel'], r['kind'],
              r['length'] // 1024, variant, float(nll) / int(tokens), hits, tokens), file=sys.stderr, flush=True)
        n += 1
    if process.wait(): sys.exit('score failed')
    print('| panel | kind | length | variant | rows | NLL/token | EM | paired ΔNLL vs %s |' % variants[0])
    print('|---|---|---:|---|---:|---:|---:|---:|')
    for (panel, kind, length), by in sorted(results.items()):
        base = by[variants[0]]
        for v in variants:
            got = by[v]
            nll, tokens = sum(x[0] for x in got), sum(x[1] for x in got)
            em = sum(x[2] == x[1] for x in got)
            delta = (nll - sum(x[0] for x in base)) / tokens
            print('| %s | %s | %dk | %s | %d | %.4f | %d/%d | %+.5f |' % (panel, kind, length // 1024, v, len(got),
                  nll / tokens, em, len(got), delta))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    g = sub.add_parser('generate')
    g.add_argument('--model', required=True, help='model directory whose tokenizer counts the tokens')
    g.add_argument('--modelc', default=ROOT / 'build' / 'modelc')
    g.add_argument('--out', default=CORPORA / 'long')
    g.add_argument('--lengths', type=lambda s: [int(x) for x in s.split(',')], default=[8192, 32768])
    g.add_argument('--rows', type=lambda s: [int(x) for x in s.split(',')], default=[16, 4])
    g.add_argument('--panels', type=lambda s: s.split(','), default=list(PANELS))
    g.add_argument('--seed', type=int, default=1)
    s = sub.add_parser('score')
    s.add_argument('binary')
    s.add_argument('panels', nargs='+')
    s.add_argument('--model', required=True, help="model directory with the binary's tokenizer")
    s.add_argument('--modelc', default=ROOT / 'build' / 'modelc')
    s.add_argument('--variants', default='dense')
    s.add_argument('--rows', type=int, default=0, help='rows per panel file (0: all)')
    s.add_argument('--skip', type=int, default=0, help='rows skipped first in each file')
    s.add_argument('--step', action='store_true', help='targets one token at a time (the decode path)')
    args = parser.parse_args()
    generate(args) if args.command == 'generate' else score(args)


if __name__ == '__main__':
    main()
