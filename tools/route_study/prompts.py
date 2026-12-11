"""Serve input for a route capture or a timed A/B: 24 prompts (5 English wiki, 5 Italian, 5 code, 5 math, 4 reasoning
from the corpora), each as `generate STEPS` and its tokens. A capture is `MODEL_ROUTE_DUMP=routes.bin MODEL_MEMORY=8G
MODEL_PREFETCH=0 MODEL_DRAFT=0 MODEL_LOCK=0 BINARY serve < OUT`. FIRST skips the earlier prompts (9: from the code ones).
  prompts.py CORPORA_DIR TOKENIZER.json C2SI OUT [STEPS [FIRST]]"""
import json
import re
import subprocess
import sys

corpora, tokenizer, c2si, out = sys.argv[1:5]
steps = sys.argv[5] if len(sys.argv) > 5 else '128'
first = int(sys.argv[6]) if len(sys.argv) > 6 else 0


def chunks(text, n, size, skip):
    step = max(1, (len(text) - size) // (n + 1))
    return [text[skip + i * step:skip + i * step + size] for i in range(n)]


def read(name): return open(f'{corpora}/{name}', errors='ignore').read()


italian = ' '.join(re.findall(r'# text = (.*)', read('it-test.conllu')))
prompts = (chunks(read('wiki-test.txt'), 5, 500, 2000) + chunks(italian, 5, 500, 0) + chunks(read('code-test.txt'), 5, 500, 3000)
           + chunks(read('math-test.txt'), 5, 400, 0) + chunks(read('reasoning-test.txt'), 4, 400, 0))[first:]
with open(out, 'w') as file:
    for prompt in prompts:
        ids = subprocess.run([c2si, 'tokenize', tokenizer, '--segments', '-'], input=json.dumps([{'text': prompt, 'control': False}]),
                             capture_output=True, text=True, check=True).stdout.strip()
        file.write(f'generate {steps}\n{ids}\n')
print(len(prompts), 'prompts')
