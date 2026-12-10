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
from collections import Counter, OrderedDict
import json
from pathlib import Path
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


EXPERT_PAGE = 16384
EXPERT_PROJECTION_V1 = 256


def width_spec(bits):
    if not bits & EXPERT_PROJECTION_V1:
        return bits
    gate, down = bits & 31, (bits >> 5) & 7
    if gate not in (1, 2, 3, 4) or down not in (1, 2, 3, 4) or gate == down or bits != EXPERT_PROJECTION_V1 | (down << 5) | gate:
        raise ValueError(f"invalid projection expert descriptor {bits}")
    return {"gate": gate, "up": gate, "down": down}


def ternary_matrices(bits):
    """The share of an expert's elements held ternary (base-3 in the file): gate and up two thirds, down one third."""
    gate, down = (bits & 31, (bits >> 5) & 7) if bits & EXPERT_PROJECTION_V1 else (bits, bits)
    return (2 * (gate == 1) + (down == 1)) / 3


def compute_format(bits):
    """The descriptor the kernels read: a ternary matrix runs as 2-bit codes (equal widths collapse to the scalar)."""
    if not bits & EXPERT_PROJECTION_V1:
        return 2 if bits == 1 else bits
    gate, down = (2 if w == 1 else w for w in (bits & 31, (bits >> 5) & 7))
    return gate if gate == down else EXPERT_PROJECTION_V1 | (down << 5) | gate


def stored_expert_bytes(spec, width, hidden):
    gate, down = (spec["gate"], spec["down"]) if isinstance(spec, dict) else (spec, spec)

    def matrix(rows, columns, bits):  # T1 packs each four-row tile's units and 56 bytes per quantization group
        if bits == 1:
            return (rows // 4) * (8 + columns // 64 * 56)
        return rows * (2 + columns // 64 * (2 + 8 * bits))

    return 2 * matrix(hidden, width, gate) + matrix(width, hidden, down)


class PrunedRouteError(ValueError):
    """The supplied route chooses an expert that is absent from this payload."""


class MixedSchedule:
    """The extent table and execution order of a retained single-collection MoE build."""

    def __init__(self, path: Path):
        text = path.read_text()

        def define(name, default=None):
            found = re.search(rf"(?m)^#define {name} (\d+)(?:[uUlL]+)?$", text)
            if not found:
                if default is not None:
                    return default
                raise ValueError(f"{path}: missing {name}")
            return int(found[1])

        first = text.index("model_experts[MODEL_LAYERS][MODEL_EXPERTS]")
        table = text[first:text.index("};", first)]
        layers = define("MODEL_LAYERS")
        self.experts, self.top_k = define("MODEL_EXPERTS"), define("MODEL_EXPERTS_PER_TOKEN")
        self.slot, self.file_bytes = define("MODEL_EXPERT_SLOT_BYTES"), define("MODEL_EXPERT_FILE_BYTES")
        self.weight_bytes = self.file_bytes + define("OPERAND_BYTES")
        self.shape = (define("MODEL_WIDTH"), define("MODEL_HIDDEN"))
        self.projection = define("MODEL_EXPERT_PROJECTION_V2", 0) and 2 or define("MODEL_EXPERT_PROJECTION_V1", 0)
        pairs = [(int(offset), int(bits)) for offset, bits in re.findall(r"\{(\d+),\s*(\d+)\}", table)]
        if (define("MODEL_EXPERT_COLLECTIONS") != 1 or len(pairs) != layers * self.experts
                or not 0 < self.top_k <= self.experts or not layers or not self.slot
                or any(not axis or axis % 64 for axis in self.shape) or self.projection not in (0, 1, 2)):
            raise ValueError(f"{path}: unsupported expert table")
        specs = [width_spec(bits) for _, bits in pairs]
        if any(spec not in (0, 1, 2, 3, 4) and (not isinstance(spec, dict) or not self.projection) for spec in specs):
            raise ValueError(f"{path}: replay requires P0, T1, affine 2–4 bit or projection experts")
        self.low = bool(define("MODEL_EXPERT_LOW_WIDTHS", 0))
        if self.low != any(bits < 2 or ternary_matrices(bits) for _, bits in pairs):
            raise ValueError(f"{path}: P0/T1 expert table disagrees with MODEL_EXPERT_LOW_WIDTHS")
        identity = define("MODEL_EXPERT_LAYOUT_OFFSET", -1)
        if (self.projection == 2) != any(bits & EXPERT_PROJECTION_V1 and ternary_matrices(bits) for _, bits in pairs):
            raise ValueError(f"{path}: projection version 2 disagrees with the expert table")
        if identity >= 0 and (not self.projection or identity + 40 > self.file_bytes):
            raise ValueError(f"{path}: invalid expert layout record")
        trailing_record = identity >= 0 and identity == self.file_bytes - EXPERT_PAGE
        self.data_bytes = self.file_bytes - EXPERT_PAGE if trailing_record else self.file_bytes
        stored = {offset: stored_expert_bytes(spec, *self.shape) for (offset, bits), spec in zip(pairs, specs) if bits}
        ordered = sorted(offset for offset, bits in pairs if bits) + [self.data_bytes]
        extents = {lo: hi - lo for lo, hi in zip(ordered, ordered[1:])}
        if (len(extents) != len(ordered) - 1 or not extents or ordered[0] != 0
                or any(lo % EXPERT_PAGE or not 0 < extent <= self.slot
                       or extent != (stored[lo] + EXPERT_PAGE - 1) // EXPERT_PAGE * EXPERT_PAGE
                       for lo, extent in extents.items())
                or any(offset % EXPERT_PAGE or offset > self.data_bytes for offset, bits in pairs if not bits)):
            raise ValueError(f"{path}: invalid expert extents")
        if identity >= 0 and self.data_bytes == self.file_bytes and not any(
                offset + stored[offset] <= identity and identity + 40 <= offset + extent
                for offset, extent in extents.items()):
            raise ValueError(f"{path}: expert layout record is outside extent padding")
        self.table = [(offset, bits, extents[offset] if bits else 0) for offset, bits in pairs]
        self.widths = [specs[i:i + self.experts] for i in range(0, len(specs), self.experts)]
        if any(sum(bits != 0 for bits in layer) < self.top_k for layer in self.widths):
            raise ValueError(f"{path}: a layer has fewer active experts than top-k")
        self.tuned_slots = (define("TUNE_EXPERT_BUDGET", 0), define("TUNE_EXPERT_BUDGET_LIMIT", 0),
                            define("TUNE_EXPERT_SLOTS", 0))
        forward = path.with_name("forward.h").read_text()
        if "model_run[MODEL_RUN]" in forward:
            run = forward.split("model_run[MODEL_RUN]", 1)[1].split("};", 1)[0]
            self.visits = [int(l) for l in re.findall(r"(?m)^    \{\d+, \d+, (\d+), ", run)]
            if not self.visits or min(self.visits) < 0 or max(self.visits) >= layers:
                raise ValueError(f"{path}: invalid application order")
        else:
            self.visits = list(range(layers))

    def placement(self, budget):
        if not self.low and self.file_bytes <= budget:
            return 0, self.file_bytes
        if budget < self.top_k * self.slot:
            raise ValueError("expert budget cannot hold one token's slots")
        lo, hi, tuned = self.tuned_slots
        chosen = tuned if tuned and lo <= budget < min(hi, self.file_bytes) else budget // (2 * self.slot)
        slots = min(len(self.table), max(self.top_k, chosen), budget // self.slot)
        prefix = (budget - slots * self.slot) // EXPERT_PAGE * EXPERT_PAGE
        return slots, min(self.file_bytes, prefix)


def replay_mixed(trace, layout, language, row, prompt, slots, prefix):
    """One fresh bench request: prefix and LRU slots, no prefetch or MODEL_SKIP; count decode separately."""
    if trace.layers != layout.visits or trace.visits != list(range(len(layout.visits))) or (trace.E, trace.K) != (
            layout.experts, layout.top_k):
        raise ValueError("route trace and schedule have different expert applications")
    if not 0 <= row < len(trace.groups[language]) or not 0 < prompt < trace.T:
        raise ValueError("bench row or prompt outside the trace")
    if slots < 0 or slots > len(layout.table) or not 0 <= prefix <= layout.file_bytes or (not slots and layout.low):
        raise ValueError("unsupported slot or prefix configuration")
    request = f"{language} row {row}"
    row = trace.groups[language][row]
    stamp = 0
    owners, used = [None] * slots, [0] * slots
    owner_slot = {}
    counts = {name: Counter() for name in ("uses", "prefix_hits", "slot_hits", "misses", "read_bytes")}
    rounds = 0

    def batch(layer, choices, decode):
        nonlocal stamp, rounds
        misses = held = 0
        while choices:
            stamp += 1
            length = 0
            for expert in choices:
                key = layer * layout.experts + expert
                offset, bits, extent = layout.table[key]
                if not bits:
                    raise PrunedRouteError(f"{request} routes to P0 expert {layer}.{expert}; an active routing trace is required")
                if bits >= 2 and not ternary_matrices(bits) and offset + extent <= prefix:
                    length += 1
                    continue
                if held == slots:
                    break
                length += 1
                held += 1
                if key in owner_slot:
                    used[owner_slot[key]] = stamp
            if not length:
                raise ValueError("expert request has no available slots")
            for expert in choices[:length]:
                key = layer * layout.experts + expert
                offset, bits, extent = layout.table[key]
                if bits >= 2 and not ternary_matrices(bits) and offset + extent <= prefix:
                    counter = "prefix_hits"
                elif key in owner_slot:
                    counter = "slot_hits"
                else:
                    counter = "misses"
                    # The runtime marks hits for the whole sub-batch before assigning any misses.
                    i = min((i for i in range(slots) if used[i] != stamp),
                            key=lambda i: (-1 if owners[i] is None else used[i], i))
                    if owners[i] is not None:
                        del owner_slot[owners[i]]
                    owners[i], owner_slot[key], used[i] = key, i, stamp
                    misses += 1
                    if decode:
                        counts["read_bytes"][bits] += extent
                if decode:
                    counts["uses"][bits] += 1
                    counts[counter][bits] += 1
            choices = choices[length:]
            if decode:
                rounds += bool(misses)
            misses = held = 0

    for visit, layer in enumerate(layout.visits):
        batch(layer, sorted({expert for t in range(prompt) for expert in trace.choice(row, visit, t)}), False)
    for t in range(prompt, trace.T):
        for visit, layer in enumerate(layout.visits):
            batch(layer, sorted(trace.choice(row, visit, t)), True)
    return rounds, counts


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
