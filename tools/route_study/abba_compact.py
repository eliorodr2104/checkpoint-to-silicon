"""A/B of MODEL_EXPERT_COMPACT=0 (fixed slots) against 1 (slots of the experts' real sizes) on one binary: per arm one serve
process and four decode requests (the first prompt, the same again, the 7th and the 13th of prompts.py output), tokens
compared across arms, METRICS summarised. Check `uptime` first; the arms use ABBA_MEMORY (default 8G) one at a time.
  abba_compact.py BINARY SERVE_INPUT OUT.json 0,1,1,0 [STEPS]"""
import json
import os
import re
import subprocess
import sys
import time

binary, source, out, arms = sys.argv[1:5]
steps = sys.argv[5] if len(sys.argv) > 5 else '128'
memory = os.environ.get('ABBA_MEMORY', '8G')
lines = open(source).read().split('\n')
prompts = [lines[2 * i + 1] for i in range(len(lines) // 2)]
request = ''.join(f'generate {steps}\n{prompts[i]}\n' for i in (0, 0, 6, 12))
results = []
for n, arm in enumerate(arms.split(',')):
    env = dict(os.environ, MODEL_MEMORY=memory, MODEL_PREFETCH='0', MODEL_DRAFT='0', MODEL_LOCK='0', MODEL_EXPERT_COMPACT=arm)
    load, started = os.getloadavg()[0], time.time()
    run = subprocess.run([binary, 'serve'], input=request, capture_output=True, text=True, env=env)
    tokens = re.findall(r'^TOKEN (\d+)', run.stdout, re.M)
    metrics = [json.loads(m) for m in re.findall(r'^METRICS (.*)$', run.stdout, re.M)]
    assert len(metrics) == 4, (run.returncode, run.stderr[-400:])
    rows = [{'tok_s': 1000 * m['decode_steps'] / m['decode_ms'], 'decode_ms': m['decode_ms'], 'misses': m['decode_experts']['misses'],
             'slot_hits': m['decode_experts']['slot_hits'], 'hits': m['decode_experts']['hits'],
             'read_MB': m['decode_experts']['read_bytes'] / 1e6, 'wait_ms': m['decode_experts']['wait_ms'],
             'rounds': m['decode_experts']['rounds']} for m in metrics]
    first = metrics[0]
    results.append({'arm': arm, 'order': n, 'load_before': load, 'seconds': time.time() - started, 'tokens': tokens, 'requests': rows,
                    'slots': first['expert_slots'], 'slot_bytes': first.get('expert_slot_bytes'), 'classes': first.get('expert_slot_classes'),
                    'prefix_bytes': first['expert_prefix_bytes'], 'budget': first['expert_budget_bytes'],
                    'peak_rss': max(m['peak_rss_bytes'] for m in metrics)})
    print(n, arm, 'load', round(load, 1), 'tok/s', [round(r['tok_s'], 2) for r in rows], 'misses', [r['misses'] for r in rows],
          'slots', first['expert_slots'], flush=True)
same = all(r['tokens'] == results[0]['tokens'] for r in results)
print('tokens identical across arms:', same, len(results[0]['tokens']))
json.dump({'results': [{k: v for k, v in r.items() if k != 'tokens'} for r in results], 'tokens_identical': same,
           'token_count': len(results[0]['tokens'])}, open(out, 'w'), indent=1)
