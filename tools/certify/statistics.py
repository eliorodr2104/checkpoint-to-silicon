"""Rates as fractions. Resample prompts within subjects, never individual instructions."""

import math
import random
from collections import Counter, defaultdict

from .identity import identity, require

SUBJECTS = {
    "biology",
    "business",
    "chemistry",
    "computer_science",
    "economics",
    "engineering",
    "health",
    "history",
    "law",
    "math",
    "other",
    "philosophy",
    "physics",
    "psychology",
}


def sample(task, docs, dataset, seed, count):
    require(len(docs) >= count and len({d["id"] for d in docs}) == len(docs), "invalid item population")

    def rank(d):
        return identity(["sample-v1", dataset, task, seed, d["id"]])

    if task != "mmlu_pro":
        return sorted(docs, key=rank)[:count]
    groups = defaultdict(list)
    for d in docs:
        groups[d["subject"]].append(d)
    require(groups.keys() == SUBJECTS, "expected all fourteen MMLU-Pro subjects")
    if count == len(docs):
        return sorted(docs, key=rank)
    require(count % 14 == 0 and min(map(len, groups.values())) >= count // 14, "unbalanced MMLU-Pro sample")
    return [d for s in sorted(groups) for d in sorted(groups[s], key=rank)[: count // 14]]


def binary(values):
    require(values and all(v in (0, 1) for v in values), "expected binary outcomes")
    n, k = len(values), sum(values)
    p = k / n
    z = 1.96
    d = 1 + z * z / n
    center = (p + z * z / (2 * n)) / d
    width = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return {
        "n": n,
        "correct": int(k),
        "score": p,
        "ci95": [max(0, center - width), min(1, center + width)],
        "method": "Wilson",
    }


def bootstrap(groups, weights, seed, repeats=10000):
    """Groups contain (numerator, denominator) pairs, one per prompt."""
    rng = random.Random(seed)

    def rate(items):
        a, b = zip(*items)
        return sum(a) / sum(b)

    def estimate(resample):
        return sum(
            weights[k] * rate(rng.choices(items, k=len(items)) if resample else items)
            for k, items in groups.items()
        ) / sum(weights.values())

    scores = sorted(estimate(True) for _ in range(repeats))
    return {
        "score": estimate(False),
        "method": "prompt bootstrap",
        "resamples": repeats,
        "ci95": [scores[repeats // 40], scores[-repeats // 40 - 1]],
    }


def protocol(plan, task, rows):
    from .lm_eval_adapter import CAPS

    profile = plan["profile"]
    return identity(
        {
            "version": 1,
            "task": task,
            "prompt": profile["prompt"],
            "generation": profile["generation"],
            "cap": CAPS[task],
            "harness": plan.get("dependencies"),
            "template": plan.get("artifact", {}).get("template_sha256"),
            "seed": plan["seed"],
            "settings": sorted({identity(r["settings"]) for r in rows}),
            "demonstrations": sorted({identity(r.get("demonstrations", [])) for r in rows}),
        }
    )


def summarize(plan, task, rows):
    from .reference import comparisons

    coverage = dict(plan["samples"][task])
    coverage["n"] = len(coverage.pop("items"))
    require(coverage["n"] == len(rows), "incomplete sample")
    coverage["kind"] = (
        "full"
        if len(rows) == coverage["population"]
        else ("stratified subset" if task == "mmlu_pro" else "seeded subset")
    )
    seed = coverage["seed"]
    metrics = {}
    for key in sorted(rows[0]["metrics"]):
        values = [r["metrics"][key] for r in rows]
        if isinstance(values[0], list):
            counts = [(sum(v), len(v)) for v in values]
            require(all(v and all(i in (0, 1) for i in v) for v in values), "invalid instruction outcomes")
            metrics[key] = dict(
                bootstrap({"all": counts}, {"all": 1}, seed), n=len(rows), instructions=sum(map(len, values))
            )
        else:
            metrics[key] = binary(values)
    if task == "gsm8k":
        primary = "exact_match,strict-match"
        require(
            primary in metrics and "exact_match,flexible-extract" in metrics,
            "expected GSM8K extraction metrics",
        )
    elif task == "ifeval":
        primary = next(k for k in metrics if k.startswith("prompt_level_strict_acc,"))
        require(len(metrics) == 4, "expected all IFEval metrics")
    else:
        primary = next(k for k in metrics if k.split(",")[0] in ("exact_match", "acc"))
        groups = defaultdict(list)
        for row in rows:
            groups[row["subject"]].append((row["metrics"][primary], 1))
        require(groups.keys() == SUBJECTS, "missing MMLU-Pro stratum")
        for s, values in groups.items():
            metrics["subject/" + s] = binary([v for v, _ in values])
        if coverage["kind"] != "full":
            metrics[primary].update(bootstrap(groups, dict.fromkeys(groups, 1), seed))
            metrics["population_weighted"] = dict(bootstrap(groups, coverage["strata"], seed), n=len(rows))
    protocol_hash = protocol(plan, task, rows)
    prompt_hash = identity(sorted((r["id"], r["prompt_sha256"]) for r in rows))
    coverage["item_ids"] = sorted(r["id"] for r in rows)
    refs = comparisons(plan, task, rows, primary, protocol_hash, prompt_hash, coverage)
    comparison = next((r for r in refs if r["comparable"]), refs[0] if refs else {"kind": "NO_REFERENCE"})
    label = {"NO_REFERENCE": "candidate only", "NOT_COMPARABLE": "not comparable"}.get(
        comparison["kind"], comparison["kind"]
    )
    lines = [
        f"{coverage['kind']} · {len(rows)}/{coverage['population']} · seed {seed} · {label}",
        *[
            f"{k} {v['score']:.4f} (95% {v['method']} {v['ci95'][0]:.4f}–{v['ci95'][1]:.4f})"
            for k, v in sorted(metrics.items())
        ],
    ]
    if comparison.get("comparable"):
        lines.append(
            f"{comparison['origin']} reference · {comparison['source']} · delta {comparison['delta']:.4f}"
        )
    return {
        "status": "COMPLETE",
        "origin": "MEASURED",
        "source": f"private/{task}/items",
        "coverage": coverage,
        "metric": primary,
        "metrics": metrics,
        "protocol_sha256": protocol_hash,
        "prompts_sha256": prompt_hash,
        "unparsed": dict(Counter(k for r in rows for k in r["unparsed"])),
        "comparison": comparison,
        "references": refs,
        "summary": lines,
    }
