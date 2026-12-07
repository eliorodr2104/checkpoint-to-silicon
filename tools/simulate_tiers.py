#!/usr/bin/env python3
"""Expert-tier simulation: the runtime's prefix + LRU slots replayed on
routing traces.

Inputs: a `modelc route --trace` result (its JSON and trace file: per token and MoE layer the chosen experts) and a
MoE build's schedule.h (each expert's offset in the expert file, the extent size, MODEL_LAYERS, MODEL_EXPERTS).
Per budget the split is the runtime's (open_experts): slots = budget / 2 / extent, the prefix the rest, an expert in
the prefix when its extent ends inside it. Each language's rows are joined into one token stream and cut into requests
of --prefill + --decode tokens, each a fresh process (empty slots), as `bench`: the prefill one batch per layer (the
experts its tokens chose, in id order, as moe_block), then one batch per token and layer (load_experts: LRU over the
slots the batch does not hold). Prints per budget and language the decode hit rate (prefix + slot hits over uses), the
slot share of the hits, MB read and read rounds (layers with a miss) per decoded token, and the prefill reads.

--policy lfu [--decay D]: least frequently used instead, seeded by the prompt's routing counts.

Usage: simulate_tiers.py ROUTE.json TRACE schedule.h BUDGET... (bytes, or with K, M or G as MODEL_BUDGET)
"""
import argparse
from collections import OrderedDict
import json
import re


def parse_budget(text):
    units = {'K': 1 << 10, 'M': 1 << 20, 'G': 1 << 30}
    return int(float(text[:-1]) * units[text[-1].upper()]) if text[-1].upper() in units else int(text)


def read_schedule(path):
    text = open(path).read()
    define = lambda name: int(re.search(r'#define %s (\d+)' % name, text).group(1))
    layers, experts, slot = define('MODEL_LAYERS'), define('MODEL_EXPERTS'), define('MODEL_EXPERT_SLOT_BYTES')
    table = text[text.index('model_experts[MODEL_LAYERS][MODEL_EXPERTS]'):]
    table = table[:table.index('};')]
    pairs = [(int(o), int(b)) for o, b in re.findall(r'\{(\d+), (\d+)\}', table)]
    assert len(pairs) == layers * experts, 'schedule.h: expert table size'
    offsets = [[pairs[l * experts + e][0] for e in range(experts)] for l in range(layers)]
    return layers, experts, slot, offsets


def simulate(stream, layers, experts, slot, offsets, budget, prefill, decode, policy='lru', decay=1.0):
    """stream: per token a list over layers of the chosen experts. policy: lru, or lfu (victim: the fewest uses, the
    prompt's routing counts as the seed, each decoded use adds one, older uses fade by `decay` per token; ties LRU)."""
    count = max(budget // 2 // slot, len(stream[0][0])) if budget < slot * layers * experts else 0
    prefix = max(budget - count * slot, 0) // 16384 * 16384 if count else budget
    in_prefix = [[offsets[l][e] + slot <= prefix for e in range(experts)] for l in range(layers)]
    totals = dict(uses=0, hits=0, slot_hits=0, misses=0, rounds=0, tokens=0, prefill_misses=0, requests=0)
    for start in range(0, len(stream) - prefill - decode + 1, prefill + decode):
        slots = OrderedDict()  # (layer, expert) -> None, least recently used first
        uses, gain = {}, [1.0]  # lfu: (layer, expert) -> uses in units of the current gain (gain grows 1/decay per token)
        if policy == 'lfu':
            for t in range(start, start + prefill):
                for l in range(layers):
                    for e in stream[t][l]: uses[(l, e)] = uses.get((l, e), 0) + 1

        def batch(layer, chosen, counted):
            missed, held = 0, set()  # held: the slots of this read batch (load_experts: as many as the slots hold)
            for e in chosen:
                if in_prefix[layer][e]:
                    if counted: totals['hits'] += 1
                    continue
                key = (layer, e)
                if len(held) == count: held = set()  # the next batch
                held.add(key)
                if key in slots:
                    slots.move_to_end(key)
                    if counted: totals['slot_hits'] += 1
                    continue
                if len(slots) == count:  # the least recently used slot this batch does not hold
                    if policy == 'lfu':
                        victim, low = None, None
                        for old in slots:  # LRU order: the first of the fewest uses
                            if old not in held and (low is None or uses.get(old, 0) < low): victim, low = old, uses.get(old, 0)
                        del slots[victim]
                    else:
                        del slots[next(old for old in slots if old not in held)]
                slots[key] = None
                missed += 1
            return missed

        totals['requests'] += 1
        for l in range(layers):
            chosen = sorted({e for t in range(start, start + prefill) for e in stream[t][l]})
            totals['prefill_misses'] += batch(l, chosen, False)
        for t in range(start + prefill, start + prefill + decode):
            totals['tokens'] += 1
            gain[0] /= decay
            for l in range(layers):
                for e in stream[t][l]: uses[(l, e)] = uses.get((l, e), 0) + gain[0]
                missed = batch(l, stream[t][l], True)
                totals['uses'] += len(stream[t][l])
                totals['misses'] += missed
                totals['rounds'] += missed > 0
    return count, prefix, totals


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('route')
    parser.add_argument('trace')
    parser.add_argument('schedule')
    parser.add_argument('budgets', nargs='+')
    parser.add_argument('--prefill', type=int, default=1024)
    parser.add_argument('--decode', type=int, default=256)
    parser.add_argument('--policy', choices=['lru', 'lfu'], default='lru')
    parser.add_argument('--decay', type=float, default=1.0, help='lfu: weight kept per decoded token by older uses')
    a = parser.parse_args()
    route = json.load(open(a.route))
    layers, experts, slot, offsets = read_schedule(a.schedule)
    K, T = route['experts_per_token'], route['row_tokens']
    assert route['layers'] == layers and route['experts'] == experts, 'route and schedule.h: other models'
    data = open(a.trace, 'rb').read()
    row_bytes = layers * T * K
    first = 0
    for language in ('en', 'it'):
        rows = route['languages'][language]['tokens'] // T
        stream = []
        for r in range(first, first + rows):
            base = r * row_bytes
            for t in range(T):
                stream.append([list(data[base + (l * T + t) * K: base + (l * T + t + 1) * K]) for l in range(layers)])
        first += rows
        for text in a.budgets:
            count, prefix, s = simulate(stream, layers, experts, slot, offsets, parse_budget(text), a.prefill, a.decode,
                                         a.policy, a.decay)
            uses = s['uses'] or 1
            print(json.dumps({'budget': text, 'language': language, 'slots': count, 'prefix_bytes': prefix,
                              'requests': s['requests'], 'decode_hit': round((s['hits'] + s['slot_hits']) / uses, 4),
                              'slot_share': round(s['slot_hits'] / uses, 4),
                              'mb_read_per_token': round(s['misses'] * slot / 1e6 / max(s['tokens'], 1), 2),
                              'rounds_per_token': round(s['rounds'] / max(s['tokens'], 1), 2),
                              'prefill_gb_read': round(s['prefill_misses'] * slot / 1e9 / max(s['requests'], 1), 2)}))


if __name__ == '__main__':
    main()
