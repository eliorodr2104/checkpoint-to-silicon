#!/usr/bin/env python3
"""Compiled binaries against Ollama on the same text, alternating engines round by round.

Each round takes a new excerpt of WikiText-2 test (so Ollama cannot reuse its prompt cache): the native
binaries get its token IDs (`bench PROMPT`, decode over the following tokens; with `:serve`, as requests to one
persistent `serve` process, loaded like Ollama's model), Ollama gets the same text
as a raw prompt and generates --decode tokens greedily. Engines run in a fixed order inside a round; the
order rotates between rounds. Prints best and median tok/s, and the load average seen during the rounds.

Use `bench_compare.py ablate --help` for a native-only fixed-payload ABBA comparison.
"""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]


def ollama(host, payload):
    with urlopen(Request(host + '/api/generate', data=json.dumps(payload).encode()), timeout=600) as response:
        return json.load(response)


def main():
    if sys.argv[1:2] == ["ablate"]:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from bench_ablation import main as ablate
        return ablate(sys.argv[2:])
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binary', action='append', default=[], metavar='LABEL=PATH[:ENV=VALUE][:serve]',
                   help='native binary to measure; may repeat')
    default_model = ROOT / 'data/models/qwen2.5-0.5b-instruct'
    p.add_argument('--model', type=Path, default=default_model, help='checkpoint providing the native tokenizer')
    p.add_argument('--ollama-model', help='corresponding Ollama model (required for a custom checkpoint)')
    p.add_argument('--ollama', nargs='*', default=['cpu', 'gpu'], choices=['cpu', 'gpu'])
    p.add_argument('--ollama-threads', type=int, help='num_thread for Ollama on CPU (default: its own choice)')
    p.add_argument('--host', default='http://127.0.0.1:11434')
    p.add_argument('--prompt', type=int, default=128)
    p.add_argument('--decode', type=int, default=128)
    p.add_argument('--rounds', type=int, default=5)
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    if not args.ollama_model:
        if args.ollama and args.model.resolve() != default_model.resolve():
            p.error('set --ollama-model to the matching checkpoint, or --ollama alone for a native-only run')
        args.ollama_model = 'qwen2.5:0.5b-instruct-q4_K_M'
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(args.model / 'tokenizer.json'))
    text = (ROOT / 'data/corpora' / 'wiki-test.txt').read_text()
    ids = tokenizer.encode(text[:400000], add_special_tokens=False).ids
    span = args.prompt + args.decode
    engines = []
    for spec in args.binary:
        label, rest = spec.split('=', 1)
        path, *env = rest.split(':')
        server = None
        if 'serve' in env:
            env.remove('serve')
            server = subprocess.Popen([path, 'serve'], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                      env={**os.environ, **dict(e.split('=', 1) for e in env)})
        engines.append(('native', label, (path, dict(e.split('=', 1) for e in env), server)))
    for device in args.ollama:
        options = {'num_gpu': 0 if device == 'cpu' else 99, 'temperature': 0, 'top_k': 1, 'seed': 1,
                   'repeat_penalty': 1.0, 'num_predict': args.decode, 'num_ctx': 2048}
        if device == 'cpu' and args.ollama_threads:
            options['num_thread'] = args.ollama_threads
        engines.append(('ollama', f'ollama {device}', options))
    results = {label: {'prefill': [], 'decode': [], 'prompt_tokens': [], 'decode_tokens': []} for _, label, _ in engines}
    loads, loaded = [], None
    for r in range(args.rounds + 1):  # round 0 warms every engine up and is discarded
        start = 7919 * (r + 1) * span % (len(ids) - span)
        window = ids[start:start + span]
        prompt_text = tokenizer.decode(window[:args.prompt])
        order = engines[r % len(engines):] + engines[:r % len(engines)]
        for kind, label, config in order:
            if kind == 'native':
                path, env, server = config
                request = f'{span} ' + ' '.join(map(str, window))
                if server:
                    server.stdin.write(f'bench {args.prompt}\n{request}\n')
                    server.stdin.flush()
                    while not (out := server.stdout.readline()).startswith('METRICS'):
                        assert out, 'serve process exited'
                else:
                    out = subprocess.run([path, 'bench', str(args.prompt)], input=request, capture_output=True,
                                         text=True, check=True, env={**os.environ, **env}).stdout
                m = json.loads(out.split(' ', 1)[1])
                row = (m['prompt_tokens'], m['prompt_tokens'] * 1000 / m['prefill_ms'],
                       m['decode_steps'], m['decode_steps'] * 1000 / m['decode_ms'])
            else:
                if loaded != label:  # switching device reloads the model: warm it with a short request
                    ollama(args.host, {'model': args.ollama_model, 'prompt': 'Hello', 'raw': True, 'stream': False,
                                       'options': {**config, 'num_predict': 4}, 'keep_alive': '10m'})
                    loaded = label
                m = ollama(args.host, {'model': args.ollama_model, 'prompt': prompt_text, 'raw': True,
                                       'stream': False, 'options': config, 'keep_alive': '10m'})
                row = (m['prompt_eval_count'], m['prompt_eval_count'] * 1e9 / m['prompt_eval_duration'],
                       m['eval_count'], m['eval_count'] * 1e9 / m['eval_duration'])
            if r:
                entry = results[label]
                for key, value in zip(('prompt_tokens', 'prefill', 'decode_tokens', 'decode'), row):
                    entry[key].append(value)
        if r:
            loads.append(os.getloadavg()[0])
        time.sleep(1)
    print(f'{args.prompt}+{args.decode} tokens, {args.rounds} rounds, load average {min(loads):.1f}-{max(loads):.1f}')
    print(f'{"engine":28s} {"prefill best / median":>24s} {"decode best / median":>24s}  tokens (prompt, decode)')
    for label, entry in results.items():
        print(f'{label:28s} {max(entry["prefill"]):10.0f} / {statistics.median(entry["prefill"]):6.0f} tok/s '
              f'{max(entry["decode"]):10.1f} / {statistics.median(entry["decode"]):6.1f} tok/s  '
              f'{min(entry["prompt_tokens"])}-{max(entry["prompt_tokens"])}, {min(entry["decode_tokens"])}-{max(entry["decode_tokens"])}')
    for kind, _, config in engines:
        if kind == 'native' and config[2]:
            config[2].stdin.close()
            config[2].wait()
    if args.out:
        args.out.write_text(json.dumps({'prompt': args.prompt, 'decode': args.decode, 'rounds': args.rounds,
                                        'load_average': loads, 'results': results}, indent=1) + '\n')


if __name__ == '__main__':
    main()
