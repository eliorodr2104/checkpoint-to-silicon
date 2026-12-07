#!/usr/bin/env python3
"""Checks `modelc tokenize` against the Hugging Face tokenizers library: whole corpus files, then random strings
built from characters that stress the pre-split regex, NFC and byte-level BPE. --model data/models/inkling-2-mini
checks the o200k-style pattern (each call loads its 26 MB tokenizer.json: use --random 300 or so)."""
import argparse
import random
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TRICKY = (list("aZ09 \t\n\r'.,!?-_()[]{}\"$€£%&/\\") + ["'s", "'LL", "'Re", " \n ", "\n\n", "  ", " ", "　",
          " ", "\u0085", "é", "é", "ñ", "Å", "ß", "ſ", "ﬁ", "日本語", "한국어", "中文", "Ελλάδα", "Россия",
          "العربية", "עברית", "हिन्दी", "١٢٣", "²", "Ⅻ", "½", "😀", "👍🏽", "🇮🇹", "​", "‍", "﻿",
          "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|im_start", "x" * 40, " " * 20, "\t\t", "1234567",
          "ǅ", "ʰ", "\u0301", "e\u0301", "DON'T", "Don'T", "ABCdef", "x/", "/\n", "\r\n", "ΣΑΣ"])  # o200k: case classes

def modelc(model, text, scratch):
    scratch.write_text(text, encoding='utf-8', newline='')
    out = subprocess.run([ROOT / 'build/modelc', 'tokenize', model, scratch], capture_output=True, text=True, check=True).stdout
    return [int(x) for x in out.split()[1:]]

def first_difference(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', default=str(ROOT / 'data/models/qwen2.5-0.5b-instruct'))
    p.add_argument('--corpora', type=Path, default=ROOT / 'data/corpora')
    p.add_argument('--scratch', type=Path, required=True, help='a temporary file for the text passed to modelc')
    p.add_argument('--random', type=int, default=3000)
    p.add_argument('--skip-corpora', action='store_true')
    args = p.parse_args()
    from tokenizers import Tokenizer
    reference = Tokenizer.from_file(str(Path(args.model) / 'tokenizer.json'))
    failures = 0
    for path in [] if args.skip_corpora else sorted(args.corpora.iterdir()):
        text = path.read_text(encoding='utf-8')
        want, got = reference.encode(text).ids, modelc(args.model, text, args.scratch)
        ok = want == got
        failures += not ok
        where = '' if ok else f' first difference at token {first_difference(want, got)}'
        print(f'{path.name:16} {len(text):>10} chars {len(want):>9} tokens  {"same" if ok else "DIFFERENT"}{where}', flush=True)
    rng = random.Random(1)
    bad = 0
    for _ in range(args.random):
        text = ''.join(rng.choice(TRICKY) for _ in range(rng.randint(1, 30)))
        if reference.encode(text).ids != modelc(args.model, text, args.scratch):
            bad += 1
            if bad <= 5: print('random mismatch:', repr(text))
    print(f'random strings: {args.random - bad}/{args.random} same')
    return 1 if failures or bad else 0

if __name__ == '__main__':
    raise SystemExit(main())
