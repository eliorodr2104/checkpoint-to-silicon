#!/usr/bin/env python3
"""Compare native binaries and Ollama on raw prompts from the same corpus.

With Ollama, both engines generate greedily. Native-only runs default to
teacher-forced continuation. Only rounds where every engine reports the
requested work enter the speed summary. JSON keeps the warm-up and rejected
rounds, as well as native and Ollama's different timing boundaries.

Use bench_compare.py ablate --help for the native-only fixed-payload ABBA mode.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import selectors
import statistics
import subprocess
import sys
import time
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
if __package__ in ('', None):
    sys.path.insert(0, str(ROOT))

from tools.model_spec import checkpoint_codec, hashes, native_context, read_text_spec
from tools.tokenizer_cli import Segment, encode as encode_segments


def ollama(host, payload=None, *, endpoint='/api/generate'):
    body = json.dumps(payload).encode() if payload is not None else None
    request = Request(host.rstrip('/') + endpoint, data=body, headers={'Content-Type': 'application/json'})
    with urlopen(request, timeout=600) as response:
        reply = json.load(response)
    if not isinstance(reply, dict):
        raise ValueError(f'Ollama {endpoint} did not return a JSON object')
    return reply


def ollama_artifact(host, tag):
    names = {tag} if ':' in tag.rsplit('/', 1)[-1] else {tag, tag + ':latest'}
    try:
        models = ollama(host, endpoint='/api/tags').get('models') or ()
    except (OSError, ValueError, AttributeError):
        models = []
    for model in (m for m in models if isinstance(m, dict)):
        name = model.get('name') or model.get('model')
        if name in names:
            return {'tag': name, 'digest': model.get('digest'), 'bytes': model.get('size'),
                    'quantization': (model.get('details') or {}).get('quantization_level')}
    return {'tag': tag, 'digest': None, 'bytes': None, 'quantization': None}


def native_response(lines):
    tokens = []
    for line in lines:
        if line.startswith('TOKEN '):
            tokens.append(int(line[6:]))
        elif line.startswith('METRICS '):
            metrics = json.loads(line[8:])
            if not isinstance(metrics, dict):
                raise ValueError('native METRICS must contain an object')
            return tokens, metrics
    raise ValueError('native decoder ended without a METRICS line')


def sha_text(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


@contextmanager
def meter_span(helper, pid=None):
    if helper is None:
        yield None
        return
    command = [str(helper), '--json', *(['--pid', str(pid)] if pid is not None else []), '--wait']
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as meter:
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(meter.stdout, selectors.EVENT_READ)
                if not selector.select(10) or meter.stdout.readline().strip() != 'ready':
                    raise ValueError('energy meter did not signal readiness')
            receipt = {}
            yield receipt
            output, _ = meter.communicate(timeout=10)
            prefix = 'ENERGY '
            if meter.returncode or not output.startswith(prefix):
                raise ValueError('energy meter returned no complete receipt')
            data = json.loads(output[len(prefix):])
            if not isinstance(data, dict) or type(data.get('pmgr_live')) is not bool:
                raise ValueError('invalid energy receipt')
            receipt.update(data)
        finally:
            if meter.poll() is None:
                meter.kill()


def phase_ms(metrics, key, scale=1):
    value = metrics.get(key)
    return value / scale if type(value) in (int, float) and math.isfinite(value) and value >= 0 else None


def native_sample(tokens, metrics, mode, decode, stop_ids, tokenizer):
    greedy = mode == 'greedy'
    stop = None
    if greedy:
        stop = 'eos' if tokens and tokens[-1] in stop_ids else 'length' if len(tokens) == decode else 'unknown'
    return {'prefill_tokens': metrics.get('prompt_tokens'), 'reused_tokens': metrics.get('reused_tokens', 0),
            'output_tokens': len(tokens) if greedy else None, 'decode_tokens': max(0, len(tokens) - 1) if greedy else decode,
            'decode_steps': metrics.get('decode_steps'), 'accepted_drafts': metrics.get('accepted_drafts'),
            'stop': stop, 'output_text_sha256': sha_text(tokenizer.decode(tokens)) if greedy else None,
            'sme_expert_batches': metrics.get('sme_expert_batches'),  # experts that ran on SME, and mixed ones among them
            'sme_mixed_expert_batches': metrics.get('sme_mixed_expert_batches'),
            'prefill_ms': phase_ms(metrics, 'prefill_ms'), 'decode_ms': phase_ms(metrics, 'decode_ms'),
            'memory': {key: metrics[key] for key in ('peak_rss_bytes', 'footprint_bytes', 'memory_bytes', 'memory_budget_bytes',
                                                    'kv_capacity_bytes', 'expert_prefix_bytes') if key in metrics}}


def external_sample(metrics):
    output = metrics.get('response')
    return {'prefill_tokens': metrics.get('prompt_eval_count'), 'output_tokens': metrics.get('eval_count'),
            'decode_tokens': metrics.get('eval_count'), 'stop': metrics.get('done_reason'),
            'done': metrics.get('done'), 'model': metrics.get('model'),
            'output_text_sha256': sha_text(output) if isinstance(output, str) else None,
            'reasoning_sha256': sha_text(metrics['thinking']) if isinstance(metrics.get('thinking'), str) else None,
            'prefill_ms': phase_ms(metrics, 'prompt_eval_duration', 1e6), 'decode_ms': phase_ms(metrics, 'eval_duration', 1e6),
            'load_ms': phase_ms(metrics, 'load_duration', 1e6), 'memory': {}}


def rejection_reasons(sample, kind, mode, prompt, decode):
    reasons = []
    if type(sample['prefill_tokens']) is not int or sample['prefill_tokens'] != prompt:
        reasons.append(f"prompt count {sample['prefill_tokens']} differs from {prompt} requested")
    if kind == 'native':
        if sample['reused_tokens']:
            reasons.append(f"native reused {sample['reused_tokens']} prompt tokens")
        steps = sample['decode_steps']
        if type(steps) is not int or (mode == 'teacher-forced' and not 0 < steps <= decode):
            reasons.append('native decode pass count is missing or out of range')
        if mode == 'greedy' and steps != sample['decode_tokens']:
            reasons.append('native decode pass count differs from emitted tokens after the first')
        if mode == 'greedy' and sample['accepted_drafts']:
            reasons.append('native accepted drafts despite the fixed greedy configuration')
    elif sample['done'] is not True:
        reasons.append('Ollama did not confirm completion')
    if mode == 'greedy':
        if type(sample['output_tokens']) is not int or sample['output_tokens'] != decode:
            reasons.append(f"output count {sample['output_tokens']} differs from {decode} requested")
        if sample['stop'] != 'length':
            reasons.append(f"generation ended by {sample['stop'] or 'an unknown reason'} instead of the token limit")
    if not sample['prefill_ms'] or (sample['decode_tokens'] and not sample['decode_ms']):
        reasons.append('missing or zero elapsed time for measured work')
    return reasons


def binary_spec(text):
    label, _, rest = text.partition('=')
    path, *settings = rest.split(':')
    resident = 'serve' in settings
    env = {}
    for setting in (s for s in settings if s != 'serve'):
        key, sep, value = setting.partition('=')
        if not sep or not key or not value or key in env:
            raise ValueError(f'{label}: expected unique NAME=VALUE settings')
        env[key] = value
    if not label or not path:
        raise ValueError('expected LABEL=PATH[:ENV=VALUE][:serve]')
    return label, path, env, resident


def native_request(path, env, server, window, prompt, decode, mode):
    command, count = ('generate', decode) if mode == 'greedy' else ('bench', prompt)
    request = f'{len(window)} ' + ' '.join(map(str, window)) + '\n'
    if server:
        server.stdin.write(f'{command} {count}\n' + request)
        server.stdin.flush()
        return native_response(server.stdout)
    out = subprocess.run([path, command, str(count)], input=request, capture_output=True, text=True, check=True, env=env)
    return native_response(out.stdout.splitlines())


def rate(values):
    numeric = [value for value in values if value is not None]
    return f'{max(numeric):7.1f} / {statistics.median(numeric):7.1f}' if numeric else 'unavailable'


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ['ablate']:
        from tools.bench_ablation import main as ablate
        return ablate(argv[1:])
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binary', action='append', default=[], metavar='LABEL=PATH[:ENV=VALUE][:serve]')
    default_model = ROOT / 'data/models/qwen2.5-0.5b-instruct'
    p.add_argument('--model', type=Path, default=default_model, help='checkpoint providing the native tokenizer')
    p.add_argument('--corpus', type=Path, default=ROOT / 'data/corpora/wiki-test.txt')
    p.add_argument('--ollama-model', help='local Ollama tag for the intended baseline (required for a custom checkpoint)')
    p.add_argument('--ollama', nargs='*', default=['cpu', 'gpu'], choices=['cpu', 'gpu'])
    p.add_argument('--ollama-threads', type=int, help='num_thread for Ollama on CPU')
    p.add_argument('--host', default='http://127.0.0.1:11434')
    p.add_argument('--mode', choices=['teacher-forced', 'greedy'], help='greedy with Ollama; native-only defaults to teacher-forced')
    p.add_argument('--energy-meter', type=Path, help='local energy helper built from tools/energy.c, measured per request')
    p.add_argument('--match-output', action='store_true',
                   help='only summarize greedy rounds with matching visible output and no separate reasoning stream')
    p.add_argument('--prompt', type=int, default=128)
    p.add_argument('--decode', type=int, default=128, help='continuation tokens or maximum generated tokens (including the first)')
    p.add_argument('--context', type=int, help='request context cap (Ollama default: 2048)')
    p.add_argument('--rounds', type=int, default=5)
    p.add_argument('--out', type=Path)
    args = p.parse_args(argv)
    mode = args.mode or ('greedy' if args.ollama else 'teacher-forced')
    if args.ollama and mode != 'greedy':
        p.error('Ollama requests require greedy mode. Pass --ollama alone for native-only teacher-forced runs.')
    if not args.binary and not args.ollama:
        p.error('select a native binary or an Ollama engine')
    if min(args.prompt, args.decode, args.rounds) < 1:
        p.error('prompt, decode and rounds must be positive')
    if args.ollama_threads is not None and args.ollama_threads < 1:
        p.error('Ollama thread count must be positive')
    if args.ollama and not args.ollama_model and args.model.resolve() != default_model.resolve():
        p.error('set --ollama-model to the matching checkpoint, or --ollama alone for a native-only run')
    tag = args.ollama_model or 'qwen2.5:0.5b-instruct-q4_K_M'
    total = args.prompt + args.decode
    context = args.context if args.context is not None else 2048 if args.ollama else None
    if context is not None and total > context:
        p.error(f'{total} requested tokens exceed the context cap of {context}')
    try:
        spec = read_text_spec(args.model)
        codec, policy = checkpoint_codec(args.model)
        native = [binary_spec(s) for s in args.binary]
    except (OSError, ValueError) as error:
        p.error(str(error))
    if spec.context is not None and total > spec.context:
        p.error(f'{total} requested tokens exceed the checkpoint context of {spec.context}')
    if args.energy_meter and args.ollama and urlsplit(args.host).hostname not in ('localhost', '127.0.0.1', '::1'):
        p.error('system energy comparisons require a local Ollama server')
    labels = [engine[0] for engine in native] + [f'ollama {device}' for device in args.ollama]
    if args.match_output and (len(labels) < 2 or mode != 'greedy'):
        p.error('--match-output requires at least two greedy engines')
    if len(set(labels)) != len(labels):
        p.error('engine labels must be unique')

    from tokenizers import Tokenizer
    tokenizer_file = codec / 'tokenizer.json'
    tokenizer = Tokenizer.from_file(str(tokenizer_file))

    def encode_text(raw):
        if policy == 'ordinary':
            return encode_segments(tokenizer_file, [Segment(raw, False)])
        return tokenizer.encode(raw, add_special_tokens=False).ids

    text = args.corpus.read_text()[:400000]
    ids = encode_text(text)
    span = total if mode == 'teacher-forced' else args.prompt
    if len(ids) < span or any(not 0 <= token < spec.vocab for token in ids):
        p.error('the corpus must supply a complete token window from the checkpoint vocabulary')
    source_files = [args.model / name for name in ('config.json', 'generation_config.json', 'tokenizer-source.json')]
    source_files.extend((tokenizer_file, codec / 'tokenizer_config.json'))
    source = {'directory': str(args.model), 'codec_directory': str(codec), 'corpus_encoding': policy, 'metadata_sha256': hashes([f for f in source_files if f.is_file()]),
              'corpus': str(args.corpus), 'corpus_prefix_sha256': sha_text(text)}

    engine_config, servers = {}, {}
    for label, path, env, resident in native:
        if mode == 'greedy':
            if any(env.get(k, '0') != '0' for k in ('MODEL_DRAFT', 'MODEL_REUSE')):
                p.error(f'{label}: greedy comparison requires MODEL_DRAFT=0 and MODEL_REUSE=0')
            env.update(MODEL_DRAFT='0', MODEL_REUSE='0')
        settings = {**os.environ, **env}
        try:
            info = subprocess.run([path, 'info'], capture_output=True, text=True, check=True, env=settings)
            info = json.loads(info.stdout)
            if not isinstance(info, dict):
                raise ValueError('native info must contain an object')
        except (OSError, subprocess.SubprocessError, ValueError):
            info = {}  # old native binaries can still report observed request counters
        try:
            limit = native_context(spec, info)
        except ValueError as error:
            p.error(f'{label}: {error}')
        if type(limit) is int and total > limit:
            p.error(f'{label}: {total} requested tokens exceed the binary context of {limit}')
        engine_config[label] = {'kind': 'native', 'path': path, 'resident': resident, 'info': info,
                                'binary_bytes': Path(path).stat().st_size if Path(path).is_file() else None,
                                'settings': {k: v for k, v in settings.items() if k.startswith(('MODEL_', 'QWEN_'))}}
    artifact = ollama_artifact(args.host, tag) if args.ollama else None
    for device in args.ollama:
        settings = {'num_gpu': 0 if device == 'cpu' else 99, 'temperature': 0, 'top_k': 1, 'seed': 1,
                    'repeat_penalty': 1.0, 'num_predict': args.decode, 'num_ctx': context}
        if device == 'cpu' and args.ollama_threads:
            settings['num_thread'] = args.ollama_threads
        engine_config[f'ollama {device}'] = {'kind': 'ollama', 'resident': True, 'settings': settings}

    trials, loaded, external_prompts = [], None, set()
    try:
        for label, path, env, resident in native:
            if resident:
                servers[label] = subprocess.Popen([path, 'serve'], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                                  text=True, env={**os.environ, **env})
        for r in range(args.rounds + 1):
            start = 7919 * (r + 1) * span % (len(ids) - span + 1)
            window = ids[start:start + span]
            text_prompt = tokenizer.decode(window[:args.prompt], skip_special_tokens=False) if mode == 'greedy' else None
            order = labels[r % len(labels):] + labels[:r % len(labels)]
            trial = {'round': r, 'warmup': r == 0, 'corpus_token_offset': start, 'input_ids_sha256': sha_text(json.dumps(window)),
                     'prompt_text_sha256': sha_text(text_prompt) if text_prompt is not None else None,
                     'load_average': os.getloadavg()[0], 'samples': {}, 'excluded': []}
            if args.ollama and encode_text(text_prompt) != window[:args.prompt]:
                trial['excluded'].append('raw prompt text does not round-trip to the source token IDs')
                trials.append(trial)
                continue
            if args.ollama and trial['prompt_text_sha256'] in external_prompts:
                trial['excluded'].append('raw prompt repeats an earlier request in this session')
                trials.append(trial)
                continue
            if args.ollama:
                external_prompts.add(trial['prompt_text_sha256'])
            for label in order:
                config = engine_config[label]
                try:
                    if config['kind'] == 'ollama' and loaded != label:
                        ollama(args.host, {'model': tag, 'prompt': '', 'raw': True, 'stream': False,
                                           'options': config['settings'], 'keep_alive': '10m'})
                        loaded = label
                    pid = servers[label].pid if args.energy_meter and label in servers else None
                    with meter_span(args.energy_meter, pid) as energy:
                        t = time.monotonic()
                        if config['kind'] == 'native':
                            _, path, env, _ = next(e for e in native if e[0] == label)
                            tokens, metrics = native_request(path, {**os.environ, **env}, servers.get(label), window,
                                                             args.prompt, args.decode, mode)
                        else:
                            metrics = ollama(args.host, {'model': tag, 'prompt': text_prompt, 'raw': True, 'stream': False,
                                                        'options': config['settings'], 'keep_alive': '10m'})
                        elapsed = time.monotonic() - t
                    sample = (native_sample(tokens, metrics, mode, args.decode, spec.stop_ids, tokenizer)
                              if config['kind'] == 'native' else external_sample(metrics))
                    if energy is not None:
                        sample['energy'] = energy
                    sample['client_elapsed_ms'] = elapsed * 1000
                    sample['excluded'] = rejection_reasons(sample, config['kind'], mode, args.prompt, args.decode)
                except (OSError, ValueError, subprocess.SubprocessError) as error:
                    sample = {'excluded': [str(error)]}
                trial['samples'][label] = sample
                trial['excluded'].extend(f'{label}: {reason}' for reason in sample['excluded'])
            output = [sample.get('output_text_sha256') for sample in trial['samples'].values()]
            trial['output_text_equal'] = len(set(output)) == 1 if len(output) > 1 and all(output) else None
            if args.match_output:
                if not trial['output_text_equal']:
                    trial['excluded'].append('output texts differ or are unknown')
                if any(s.get('reasoning_sha256') not in (None, sha_text('')) for s in trial['samples'].values()):
                    trial['excluded'].append('separate reasoning stream has no matched native boundary')
            trials.append(trial)
            time.sleep(1)
    finally:
        for server in servers.values():
            server.stdin.close()
            server.wait()

    artifact_after = ollama_artifact(args.host, tag) if artifact and artifact['digest'] else None
    if artifact_after and artifact_after['digest'] != artifact['digest']:
        for trial in trials:
            trial['excluded'].append('Ollama tag digest changed or could not be rechecked')
    timed = [t for t in trials if not t['warmup'] and not t['excluded']]
    results = {}
    print(f'{args.prompt}+{args.decode} tokens, {mode}, {len(timed)}/{args.rounds} budget-aligned timed rounds')
    print('Decode rates use each engine’s reported interval. Quality remains unverified.')
    for label in labels:
        rows = [trial['samples'][label] for trial in timed]
        results[label] = {'prefill': [s['prefill_tokens'] * 1000 / s['prefill_ms'] for s in rows],
                          'decode': [s['decode_tokens'] * 1000 / s['decode_ms'] if s['decode_tokens'] else None for s in rows],
                          'prompt_tokens': [s['prefill_tokens'] for s in rows], 'decode_tokens': [s['decode_tokens'] for s in rows]}
        print(f'{label:28s} prefill {rate(results[label]["prefill"])} · decode {rate(results[label]["decode"])} tok/s (best / median)')
    for trial in trials:
        if trial['excluded']:
            print(f'round {trial["round"]} excluded (' + ', '.join(trial['excluded']) + ')', file=sys.stderr)
    if args.out:
        host = os.uname()
        report = {'version': 2, 'mode': mode, 'prompt': args.prompt, 'decode': args.decode, 'context': context,
                  'rounds': args.rounds, 'source': source, 'require_matching_output_text': args.match_output,
                  'host': {'system': host.sysname, 'release': host.release, 'machine': host.machine},
                  'engines': engine_config,
                  'ollama_artifact': artifact, 'ollama_artifact_after': artifact_after, 'results': results, 'trials': trials,
                  'load_average': [trial['load_average'] for trial in trials],
                  'energy_scope': 'local system during each request; optional pid field covers only a resident native process' if args.energy_meter else None,
                  'scope': {'external_checkpoint_and_token_ids_verified': False, 'quality_matched': False,
                            'ollama_prompt_cache_verifiable': False,
                            'output_text_comparison': 'native decoded token stream and Ollama response text',
                            'native_greedy_decode': 'generated tokens after the first, which is predicted in prefill',
                            'ollama_decode': 'eval_count over eval_duration as reported by Ollama'}}
        args.out.write_text(json.dumps(report, indent=1) + '\n')
    return 0 if len(timed) == args.rounds else 1


if __name__ == '__main__':
    raise SystemExit(main())
