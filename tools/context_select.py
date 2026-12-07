#!/usr/bin/env python3
"""Replay selected FP16 KV attention in RAM for one layer application.

Usage: python3 tools/context_select.py TRACE.jsonl --top-pages 4 --recent-pages 1
Use "-" for stdin and "all" for unlimited top pages. The first JSON line is
{"schema":1,"capacity":128,"query_heads":4,"kv_heads":2,"width":16,"page_tokens":16}
Optionally add "window" (0 means causal without a sliding limit) and "scale"
(defaults to 1/sqrt(width)). A window uses a page-aligned ring with capacity
at least the window. Keep separate traces for distinct visits of a shared layer.
Following lines are:
  {"op":"write","position":0,"key":[...],"value":[...]}
    Append exactly one token. Both rows are post-transform, head-major within
    the token, with kv_heads * width values converted to the native FP16 layout.
  {"op":"query","position":0,"query":[...]}
    Post-transform query in query-head order, query_heads * width FP32 values.
    Optional "bias": an array per query head indexed by distance to the key;
    missing distances contribute zero. Optional "sink": one additive logit
    per head with no value. A query may precede the last written position.
  {"op":"rewind","keep":0}
    Truncate before writing replacement tokens, or reset with keep=0. Ring
    history overwritten by a speculative write must be regenerated.
Only earlier complete pages compete for top-K. Recent and clipped boundary
pages are kept, and a query below --threshold eligible tokens uses all
pages. Reports compare separately computed selected and full attention;
errors refer to the scalar attention oracle, independent of LM readout.
The best pages by oracle mass use the same budget averaged over each
GQA group's heads. Token mass excludes the sink from normalization.
Logged payload bytes count the logical FP16 group rows read by selection.

Use --locality-only for a summary of 64, 128, 256, 512 and 1024 MiB LRU
caches without computing either attention output. --lru-budgets can choose
different byte capacities (for example 8,64M,512M) and can also add locality
to the normal attention replay. The cache uses full logical FP16 page slots
per KV head. Miss payload counts all already-written live rows in that page,
including any masked rows. Writes and rewind invalidate copies. Each trace
starts cold and rewind to zero starts a new session. These are demand-only
simulation counters; the capacity covers the working set when all concurrently
live referenced versions fit without capacity eviction.

Use --previous-token to forecast optional pages for token t+1 from pages
selected at token t, separately for each KV head in this trace's one attention
state. The forecast uses the same optional page budget as the selector and
only complete pages visible at t. It uses no query or scores from t+1. A rewind
clears the forecast, and gaps or repeated positions do not form scored pairs.
With LRU budgets, the report also counts which demand misses were forecast.
This measures opportunities against the demand-only LRU, without warming it
or assuming any observed I/O or latency benefit.
"""
import argparse
from collections import OrderedDict
import json
import math
import struct
import sys


def integer(value, label, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


def numbers(values, count, label):
    if not isinstance(values, list) or len(values) != count:
        raise ValueError(f"{label}: expected {count} values")
    if any(type(x) not in (int, float) or not math.isfinite(x) for x in values):
        raise ValueError(f"{label}: values must be finite numbers")
    return values


class KV:
    def __init__(self, header, payload_limit=128 << 20):
        if integer(header["schema"], "schema") != 1:
            raise ValueError("unsupported trace schema")
        self.capacity = integer(header["capacity"], "capacity", 1)
        self.heads = integer(header["query_heads"], "query_heads", 1)
        self.groups = integer(header["kv_heads"], "kv_heads", 1)
        self.width = integer(header["width"], "width", 1)
        self.page = integer(header.get("page_tokens", 16), "page_tokens", 1)
        self.window = integer(header.get("window", 0), "window")
        self.scale, = numbers([header.get("scale", 1 / math.sqrt(self.width))], 1, "scale")
        if self.heads % self.groups or self.scale <= 0 or self.page > self.capacity:
            raise ValueError("invalid GQA, scale or page dimensions")
        if self.window and (self.capacity < self.window or self.capacity % self.page):
            raise ValueError("a ring needs a page-aligned capacity at least as large as its window")
        self.row = struct.Struct(f"<{self.groups * self.width}e")
        self.head = struct.Struct(f"<{self.width}e")
        self.bounds = struct.Struct(f"<f{2 * self.width}b")
        self.summary_bytes = self.groups * self.bounds.size
        kv_bytes = self.capacity * self.row.size * 2
        if kv_bytes + ((self.capacity + self.page - 1) // self.page) * self.summary_bytes > payload_limit:
            raise ValueError("KV plus page summary payload exceeds --payload-mib")
        self.keys, self.values = bytearray(kv_bytes // 2), bytearray(kv_bytes // 2)
        self.start = self.end = 0
        self.summaries = {}

    def append(self, position, key, value):
        if integer(position, "position") != self.end or (not self.window and self.end >= self.capacity):
            raise ValueError("write outside the next available position")
        row_size = self.groups * self.width
        packed_key = self.row.pack(*numbers(key, row_size, "key"))
        packed_value = self.row.pack(*numbers(value, row_size, "value"))
        # Pack both planes before writing a slot. The next reader cannot observe a partial invalid input.
        if not all(math.isfinite(x) for packed in (packed_key, packed_value) for x in self.row.unpack(packed)):
            raise ValueError("K/V values must fit finite FP16")
        offset = position % self.capacity * self.row.size
        self.keys[offset:offset + self.row.size] = packed_key
        self.values[offset:offset + self.row.size] = packed_value
        self.end += 1
        oldest = max(self.start, self.end - self.capacity)
        if self.start < oldest:
            self.summaries.pop(self.start // self.page, None)
            self.start = oldest
        if self.end % self.page == 0:
            self.close_page((self.end - 1) // self.page)

    def rewind(self, keep):
        keep = integer(keep, "keep")
        if keep > self.end or (keep and keep < self.start):
            raise ValueError("cannot rewind into unwritten or overwritten history")
        if not keep:
            self.start = 0
        self.end = keep
        for page in list(self.summaries):
            if (page + 1) * self.page > keep:
                del self.summaries[page]

    def offset(self, position, group):
        if not self.start <= position < self.end:
            raise ValueError("position has no live KV row")
        return position % self.capacity * self.row.size + group * self.head.size

    def close_page(self, page):
        packed = bytearray(self.summary_bytes)
        for group in range(self.groups):
            rows = [self.head.unpack_from(self.keys, self.offset(p, group))
                    for p in range(page * self.page, (page + 1) * self.page)]
            lo, hi = [], []
            for col in zip(*rows):
                lo.append(min(col))
                hi.append(max(col))
            peak = max(-min(lo), max(hi))
            scale = math.ldexp(1., math.frexp(peak)[1] - 7) if peak else 1.
            if peak > 127 * scale:
                scale *= 2
            self.bounds.pack_into(packed, group * self.bounds.size, scale,
                                  *(math.floor(x / scale) for x in lo), *(math.ceil(x / scale) for x in hi))
        self.summaries[page] = packed

    def upper(self, page, group, query):
        scale, *bounds = self.bounds.unpack_from(self.summaries[page], group * self.bounds.size)
        return self.scale * math.fsum(q * scale * bounds[i if q < 0 else self.width + i] for i, q in enumerate(query))

    def read(self, position, group):
        offset = self.offset(position, group)
        return self.head.unpack_from(self.keys, offset), self.head.unpack_from(self.values, offset)


class PageLRU:
    def __init__(self, budget, page_bytes):
        self.budget = budget
        self.slots = budget // page_bytes
        self.entries = OrderedDict()
        self.hits = self.misses = self.evictions = self.peak = 0
        self.hit_bytes = self.miss_bytes = 0
        self.forecast_misses = {"capacity": 0, "cold_or_invalidated": 0}
        self.covered_misses = self.forecast_misses.copy()

    def access(self, key, payload_bytes):
        if key in self.entries:
            self.entries.move_to_end(key)
            self.hits += 1
            self.hit_bytes += payload_bytes
            return True
        self.misses += 1
        self.miss_bytes += payload_bytes
        if self.slots:
            if len(self.entries) == self.slots:
                self.entries.popitem(last=False)
                self.evictions += 1
            self.entries[key] = None
            self.peak = max(self.peak, len(self.entries))
        return False

    def forecast_summary(self):
        misses, covered = sum(self.forecast_misses.values()), sum(self.covered_misses.values())
        return {"target_demand_misses": misses, "covered_demand_misses": covered,
                "uncovered_demand_misses": misses - covered, "recall": covered / misses if misses else None,
                "misses_by_class": self.forecast_misses, "covered_misses_by_class": self.covered_misses}


class PageLocality:
    def __init__(self, kv, budgets, previous_token=False):
        self.row_bytes = 2 * kv.head.size
        self.page_bytes = kv.page * self.row_bytes
        self.groups = kv.groups
        self.caches = [PageLRU(budget, self.page_bytes) for budget in budgets]
        self.live = set()  # pages ever demanded in their current live version, without capacity evictions
        self.peak = self.version_misses = 0
        self.previous_token = previous_token

    def invalidate(self, key):
        if key in self.live:
            self.live.remove(key)
            for cache in self.caches:
                cache.entries.pop(key, None)

    def write(self, kv, position, previous_start):
        for group in range(self.groups):
            self.invalidate((position // kv.page, group))
            if kv.start > previous_start:
                self.invalidate((previous_start // kv.page, group))

    def rewind(self, kv, previous_end):
        if kv.end != previous_end:
            for key in [key for key in self.live if key[0] >= kv.end // kv.page]:
                self.invalidate(key)

    def query(self, kv, pages_by_group, forecast=None):
        targets, predicted = forecast if forecast is not None else (None, None)
        for group, pages in enumerate(pages_by_group):
            for page in pages:
                first = max(kv.start, page * kv.page)
                end = min(kv.end, (page + 1) * kv.page)
                assert end > first  # selection only returns pages with live K/V
                key = (page, group)
                first_use = key not in self.live
                if first_use:
                    self.live.add(key)
                    self.peak = max(self.peak, len(self.live))
                    self.version_misses += 1
                targeted = targets is not None and page in targets[group]
                for cache in self.caches:
                    hit = cache.access(key, (end - first) * self.row_bytes)
                    if targeted and not hit:
                        kind = "cold_or_invalidated" if first_use else "capacity"
                        cache.forecast_misses[kind] += 1
                        cache.covered_misses[kind] += page in predicted[group]

    def summary(self):
        working_set = self.peak * self.page_bytes
        caches = []
        for cache in self.caches:
            requests = cache.hits + cache.misses
            caches.append({"capacity_bytes": cache.budget, "slots": cache.slots, "page_requests": requests,
                           "hits": cache.hits, "misses": cache.misses, "miss_rate": cache.misses / requests,
                           "cold_or_invalidated_misses": self.version_misses,
                           "capacity_misses": cache.misses - self.version_misses, "capacity_evictions": cache.evictions,
                           "hit_payload_bytes": cache.hit_bytes, "miss_payload_bytes": cache.miss_bytes,
                           "peak_slot_bytes": cache.peak * self.page_bytes,
                           "capacity_covers_working_set": cache.budget >= working_set})
            if self.previous_token:
                caches[-1]["previous_token"] = cache.forecast_summary()
        return {"scope": "single_attention_state", "object": "logical_fp16_kv_head_page", "bytes_per_slot": self.page_bytes,
                "peak_referenced_working_set_bytes": working_set, "caches": caches}


def bias_at(bias, distance):
    return bias[distance] if distance < len(bias) else 0.


def page_geometry(cache, end, top, recent, threshold):
    first = max(0, end - cache.window) if cache.window else 0
    page = cache.page
    visible = range(first // page, (end - 1) // page + 1)
    # Complete older pages exclude the clipped first page and at least the last (possibly partial) page.
    older = range((first + page - 1) // page, visible.stop - max(1, recent))
    take = len(older) if top is None or end - first < threshold else min(top, len(older))
    return first, visible, older, take


def forecast_summary(targets, predicted, correct):
    return {"target_page_requests": targets, "predicted_page_requests": predicted, "correct_page_requests": correct,
            "uncovered_page_requests": targets - correct, "unused_predictions": predicted - correct,
            "recall": correct / targets if targets else None, "precision": correct / predicted if predicted else None}


class PreviousPages:
    def __init__(self, cache, header, top, recent, threshold):
        self.layer = integer(header["layer"], "layer") if "layer" in header else None
        self.visit = integer(header["visit"], "visit") if "visit" in header else None
        self.settings = top, recent, threshold
        self.targets = [0] * cache.groups
        self.predicted = [0] * cache.groups
        self.correct = [0] * cache.groups
        self.pairs = self.no_previous = self.unscored_targets = 0
        self.rewind()

    def rewind(self):
        self.next_position = None
        self.forecast = None

    def query(self, cache, position, selected):
        _, _, older, _ = page_geometry(cache, position + 1, *self.settings)
        actual = [{p for p in pages if p in older} for pages in selected]
        assessed = None
        if position == self.next_position:
            self.pairs += 1
            for group, (wanted, forecast) in enumerate(zip(actual, self.forecast)):
                self.targets[group] += len(wanted)
                self.predicted[group] += len(forecast)
                self.correct[group] += len(wanted & forecast)
            assessed = actual, self.forecast
        else:
            self.no_previous += 1
            self.unscored_targets += sum(map(len, actual))

        # Determine next eligibility from position alone. The producer may have written a tile ahead of this query.
        # Prefer today's optional pages; if there is room, retain completed mandatory pages aging into eligibility.
        _, _, next_older, take = page_geometry(cache, position + 2, *self.settings)
        complete = (position + 1) // cache.page
        self.forecast = [
            set(sorted((p for p in pages if p < complete and p in next_older), key=lambda p: (p not in older, -p))[:take])
            if take else set() for pages in selected
        ]
        self.next_position = position + 1
        return assessed

    def summary(self):
        top, recent, threshold = self.settings
        return {"scope": "single_attention_state", "layer": self.layer, "visit": self.visit,
                "target": "optional_kv_head_pages", "top_pages": top, "recent_pages": recent, "threshold": threshold,
                "adjacent_query_pairs": self.pairs, "queries_without_previous_token": self.no_previous,
                "unscored_target_page_requests": self.unscored_targets,
                "by_kv_head": [forecast_summary(*counts) for counts in zip(self.targets, self.predicted, self.correct)],
                **forecast_summary(sum(self.targets), sum(self.predicted), sum(self.correct))}


def attention(cache, queries, biases, sinks, group_pages, first, end):
    """Return one output per query head and count actual K/V group-row reads."""
    group_size = cache.heads // cache.groups
    heads, reads = [], 0
    for group, pages in enumerate(group_pages):
        group_heads = range(group * group_size, (group + 1) * group_size)
        peaks = [-math.inf] * group_size
        denominators = [0.] * group_size
        sums = [[0.] * cache.width for _ in group_heads]
        page_weights = [{} for _ in group_heads]
        for page in pages:
            positions = range(max(first, page * cache.page), min(end, (page + 1) * cache.page))
            keys, values = zip(*(cache.read(position, group) for position in positions))
            reads += len(positions)
            for i, h in enumerate(group_heads):
                query, bias = queries[h], biases[h]
                logits = [cache.scale * math.fsum(a * b for a, b in zip(query, key)) + bias_at(bias, end - 1 - p)
                          for p, key in zip(positions, keys)]
                local_peak = max(logits)
                weights = [math.exp(score - local_peak) for score in logits]
                local_sum = math.fsum(weights)
                peak = max(local_peak, peaks[i])
                previous = math.exp(peaks[i] - peak)
                scale = math.exp(local_peak - peak)
                for d, column in enumerate(zip(*values)):
                    local = math.fsum(w * v for w, v in zip(weights, column))
                    sums[i][d] = math.fsum((sums[i][d] * previous, local * scale))
                denominators[i] = math.fsum((denominators[i] * previous, local_sum * scale))
                peaks[i] = peak
                page_weights[i][page] = local_peak, local_sum
        for i, h in enumerate(group_heads):
            sink, peak = sinks[h], peaks[i]
            total_peak = max(sink, peak) if sink is not None else peak
            token_scale = math.exp(peak - total_peak)
            sink_weight = math.exp(sink - total_peak) if sink is not None else 0.
            denominator = math.fsum((denominators[i] * token_scale, sink_weight))
            by_page = {p: mass * math.exp(top - peak) / denominators[i] for p, (top, mass) in page_weights[i].items()}
            result = [x * token_scale / denominator for x in sums[i]]
            heads.append({"value": result, "token_mass": by_page, "sink_mass": sink_weight / denominator,
                          "log_normalizer": total_peak + math.log(denominator)})
    return heads, reads


def evaluate(cache, event, top, recent, threshold, selection_only=False):
    position = integer(event["position"], "position")
    end = position + 1
    first, visible, older, take = page_geometry(cache, end, top, recent, threshold)
    if end > cache.end or first < cache.start:
        raise ValueError("the query needs unwritten or overwritten history")
    flat = numbers(event["query"], cache.heads * cache.width, "query")
    packed = struct.pack(f"<{len(flat)}f", *flat)
    queries = list(struct.iter_unpack(f"<{cache.width}f", packed))
    if any(not math.isfinite(x) for q in queries for x in q):
        raise ValueError("query values must fit finite FP32")
    biases = event.get("bias", [[] for _ in queries])
    if not isinstance(biases, list) or len(biases) != len(queries):
        raise ValueError("bias must have one row per query head")
    for bias in biases:
        if not isinstance(bias, list):
            raise ValueError("each bias row must contain distance values")
        numbers(bias, len(bias), "bias")
    sinks = numbers(event["sink"], cache.heads, "sink") if "sink" in event else [None] * cache.heads

    visible = list(visible)
    mandatory = {p for p in visible if p not in older}
    group_size = cache.heads // cache.groups
    selected = []
    for group in range(cache.groups):
        if take == len(older):
            selected.append(visible)
            continue

        def rank(page):
            lo, hi = page * cache.page, (page + 1) * cache.page
            return max(cache.upper(page, group, queries[h]) +
                       (max(bias_at(biases[h], position - p) for p in range(lo, hi)) if biases[h] else 0.)
                       for h in range(group * group_size, (group + 1) * group_size))

        chosen = sorted(older, key=lambda p: (-rank(p), p))[:take] if take else []
        selected.append(sorted(mandatory.union(chosen)))

    result = {"type": "query", "position": position, "visible_tokens": end - first, "selected_pages_by_kv_head": selected}
    if selection_only:
        return result
    sparse, selected_reads = attention(cache, queries, biases, sinks, selected, first, end)
    full, full_reads = attention(cache, queries, biases, sinks, [visible] * cache.groups, first, end)
    heads = []
    for group in range(cache.groups):
        a, b = group * group_size, (group + 1) * group_size
        by_mass = sorted(older, key=lambda p: (-math.fsum(head["token_mass"][p] for head in full[a:b]), p))
        best_pages = sorted(mandatory.union(by_mass[:take]))
        for chosen, oracle in zip(sparse[a:b], full[a:b]):
            retained = math.fsum(oracle["token_mass"][p] for p in selected[group])
            best = math.fsum(oracle["token_mass"][p] for p in best_pages)
            heads.append({"retained_token_mass": retained, "oracle_page_token_mass": best,
                          "retained_attention_mass": retained * (1 - oracle["sink_mass"]) + oracle["sink_mass"],
                          "max_abs_value_error": max(abs(x - y) for x, y in zip(chosen["value"], oracle["value"])),
                          "log_normalizer_error": chosen["log_normalizer"] - oracle["log_normalizer"],
                          "selected_value": chosen["value"], "exact_value": oracle["value"]})
    return {**result, "head_metrics": heads, "selected_kv_group_rows": selected_reads, "exact_kv_group_rows": full_reads,
            "selected_kv_payload_bytes": selected_reads * cache.head.size * 2,
            "resident_summary_bytes": len(cache.summaries) * cache.summary_bytes}


def replay(lines, top, recent, threshold, payload_limit, lru_budgets=(), locality_only=False, previous_token=False):
    first = next(lines, None)
    if first is None:
        raise ValueError("empty trace")
    header = json.loads(first)
    cache = KV(header, payload_limit)
    if locality_only and not lru_budgets:
        lru_budgets = parse_budgets(LRU_BUDGETS)
    locality = PageLocality(cache, lru_budgets, previous_token) if lru_budgets else None
    predictor = PreviousPages(cache, header, top, recent, threshold) if previous_token else None
    count = 0
    selected = full = 0
    least_mass, max_error = 1., 0.
    for line in lines:
        event = json.loads(line)
        kind = event["op"]
        if kind == "write":
            previous_start = cache.start
            cache.append(event["position"], event["key"], event["value"])
            if locality:
                locality.write(cache, event["position"], previous_start)
        elif kind == "rewind":
            previous_end = cache.end
            cache.rewind(event["keep"])
            if predictor:
                predictor.rewind()
            if locality:
                locality.rewind(cache, previous_end)
        elif kind == "query":
            result = evaluate(cache, event, top, recent, threshold, locality_only)
            count += 1
            pages = result["selected_pages_by_kv_head"]
            forecast = predictor.query(cache, result["position"], pages) if predictor else None
            if locality:
                locality.query(cache, pages, forecast)
            if locality_only:
                continue
            selected += result["selected_kv_group_rows"]
            full += result["exact_kv_group_rows"]
            least_mass = min(least_mass, *(h["retained_token_mass"] for h in result["head_metrics"]))
            max_error = max(max_error, *(h["max_abs_value_error"] for h in result["head_metrics"]))
            yield result
        else:
            raise ValueError(f"unknown trace operation: {kind}")
    if not count:
        raise ValueError("trace has no queries")
    summary = {"type": "summary", "queries": count}
    if not locality_only:
        summary.update(selected_kv_group_rows=selected, exact_kv_group_rows=full,
                       minimum_retained_token_mass=least_mass, max_abs_value_error=max_error)
    if locality:
        summary["lru"] = locality.summary()
    if predictor:
        summary["previous_token"] = predictor.summary()
    yield summary


LRU_BUDGETS = "64M,128M,256M,512M,1024M"


def parse_budgets(text):
    sizes = {"K": 1 << 10, "M": 1 << 20, "G": 1 << 30}
    result = []
    for token in text.upper().split(","):
        token = token.strip()
        scale = sizes.get(token[-1:], 1)
        amount = token[:-1] if scale != 1 else token
        result.append(integer(int(amount), "LRU budget") * scale)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trace")
    parser.add_argument("--top-pages", default="4")
    parser.add_argument("--recent-pages", type=int, default=1)
    parser.add_argument("--threshold", type=int, default=0, help="use all pages below this many visible tokens")
    parser.add_argument("--payload-mib", type=int, default=128, help="limit for the KV arrays and packed summaries")
    parser.add_argument("--lru-budgets", nargs="?", const=LRU_BUDGETS, help="comma-separated byte budgets, with K, M or G suffixes")
    parser.add_argument("--locality-only", action="store_true", help="summarize LRU demand without the attention oracles")
    parser.add_argument("--previous-token", action="store_true", help="measure causal previous-token optional-page prediction")
    args = parser.parse_args()
    try:
        top = None if args.top_pages == "all" else integer(int(args.top_pages), "top-pages")
        recent = integer(args.recent_pages, "recent-pages")
        threshold = integer(args.threshold, "threshold")
        limit = integer(args.payload_mib, "payload-mib", 1) << 20
        budgets = parse_budgets(args.lru_budgets or LRU_BUDGETS) if args.locality_only or args.lru_budgets is not None else ()
        if args.trace == "-":
            for result in replay(iter(sys.stdin), top, recent, threshold, limit, budgets, args.locality_only, args.previous_token):
                print(json.dumps(result, allow_nan=False))
        else:
            with open(args.trace, encoding="utf-8") as file:
                for result in replay(iter(file), top, recent, threshold, limit, budgets, args.locality_only, args.previous_token):
                    print(json.dumps(result, allow_nan=False))
    except (OSError, KeyError, TypeError, ValueError, OverflowError, struct.error) as error:
        parser.exit(1, f"context_select: {error}\n")


if __name__ == "__main__":
    main()
