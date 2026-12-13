"""Reference inventory. The detached gate validates the payload and readout mask."""

from pathlib import Path

from .identity import parse, read, record, require


def teacher(root, report):
    path = Path(root) / "gate/teacher-v1.bin"
    meta = path.with_suffix(".json")
    receipt = read(meta)
    info = record(path)
    require(info["sha256"] == receipt["teacher_sha256"], "teacher digest mismatch")
    with path.open("rb") as f:
        n = int.from_bytes(f.read(4), "little")
        require(0 < n <= 1 << 20, "invalid teacher header")
        h = parse(f.read(n))
    require(h["format"] == "c2si-gate-teacher-v1", "invalid teacher format")
    binding = report["gate_binding"]
    hashes = report["sha256"]
    expected = {
        "checkpoint_sha256": hashes["checkpoint"],
        "config_sha256": hashes["config.json"],
        "index_sha256": hashes.get("checkpoint_index") or "",
        "tokenizer_json_sha256": hashes["tokenizer.json"],
        "tokenizer_fingerprint_sha256": report.get("tokenizer", {}).get("fingerprint_sha256", ""),
        "vocabulary": report["vocabulary"]["tokens"],
    }
    for k in (
        "reference_top",
        "prefill_rows",
        "decode_rows",
        "tokens_per_row",
        "domain_mask",
        "source_readout",
    ):
        expected[k] = binding[k]
    for k, v in expected.items():
        require(h[k] == v, f"teacher mismatch {k}")
    require(
        (h["reference_top"], h["prefill_rows"], h["decode_rows"], h["tokens_per_row"]) == (16, 64, 16, 512),
        "unsupported gate geometry",
    )
    return dict(**info, header=h, receipt=record(meta))


def compare(ref, items, rows, expected, coverage, source):
    from collections import Counter, defaultdict

    from .identity import identity
    from .statistics import bootstrap

    origin = ref.get("origin")
    reasons = [k for k, v in expected.items() if k != "prompts_sha256" and ref.get(k) != v]
    if origin not in ("MEASURED", "REPORTED") or ref.get("schema") != "c2si-reference-v1":
        reasons.append("unknown provenance")
    if origin == "REPORTED" and not (ref.get("source") or {}).get("document_sha256"):
        reasons.append("missing published source")
    paired = origin == "MEASURED" and items is not None
    if paired:
        lookup = {i["id"]: i for i in items}
        if (
            len(lookup) != len(items)
            or len(items) != ref["items"]
            or ref.get("item_set_sha256") != identity(sorted(lookup))
            or len(items) not in (coverage["population"], len(rows))
            or any(lookup.get(r["id"], {}).get("prompt_sha256") != r["prompt_sha256"] for r in rows)
            or any(type(i.get("correct")) is not bool for i in items)
        ):
            reasons.append("different items or prompts")
    else:
        if ref.get("item_set_sha256") != coverage["item_set_sha256"] or ref.get("items") != len(rows):
            reasons.append("different item set")
        if ref.get("prompts_sha256") != expected["prompts_sha256"]:
            reasons.append("different prompts")
        if origin == "MEASURED" and not ref.get("evidence_sha256"):
            reasons.append("missing evidence")
        if not ref.get("ci95") or ref.get("seed") != coverage["seed"]:
            reasons.append("missing uncertainty or different seed")
    if reasons:
        return {"kind": "NOT_COMPARABLE", "comparable": False, "reasons": reasons, "source": source}
    metric = expected["metric"]
    result = {
        "origin": origin,
        "source": source,
        "comparable": True,
        "seed": coverage["seed"],
        "n": len(rows),
        "confound": "Different inference engines may contribute to differences",
    }
    if paired:
        counts = Counter()
        changes, baseline = defaultdict(list), defaultdict(list)
        for r in rows:
            a = int(lookup[r["id"]]["correct"])
            b = r["metrics"][metric]
            counts[f"{a}{b}"] += 1
            s = r["subject"] if expected["benchmark"] == "mmlu_pro" else "all"
            changes[s].append((b - a, 1))
            baseline[s].append((a, 1))
        weights = {s: len(v) for s, v in changes.items()}
        paired_ci = bootstrap(changes, weights, coverage["seed"])
        orig = bootstrap(baseline, weights, coverage["seed"])
        result.update(
            kind="PAIRED_MEASURED",
            reference=orig,
            delta=paired_ci["score"],
            delta_ci95=paired_ci["ci95"],
            original_candidate={k: counts[k] for k in ("00", "01", "10", "11")},
        )
    else:
        score = float(ref["score"])
        lo, hi = map(float, ref["ci95"])
        require(0 <= lo <= score <= hi <= 1, "invalid reference")
        result.update(
            kind="MATCHED_REPORTED" if origin == "REPORTED" else "AGGREGATE_MEASURED",
            reference={"score": score, "ci95": [lo, hi]},
            delta=sum(r["metrics"][metric] for r in rows) / len(rows) - score,
        )
        if origin == "REPORTED":
            result["publication"] = ref["source"]
    return result


def comparisons(plan, task, rows, metric, protocol, prompts, coverage):
    refs = plan.get("intelligence_references", {})
    matches = []
    for path, meta in sorted(refs.items()):
        file = Path(plan["options"]["references"]) / path
        if file.name not in ("reference.json", "author-scores.json"):
            continue
        data = read(file)
        for ref in data if isinstance(data, list) else [data]:
            if ref.get("benchmark") != task:
                continue
            items = None
            if ref.get("origin") == "MEASURED" and ref.get("item_results_sha256"):
                f = file.with_name("items.jsonl")
                require(record(f)["sha256"] == ref["item_results_sha256"], "item reference hash mismatch")
                items = [parse(line) for line in f.read_bytes().splitlines()]
            expected = {
                "benchmark": task,
                "metric": metric,
                "protocol_sha256": protocol,
                "prompts_sha256": prompts,
                "dataset_sha256": coverage["dataset_sha256"],
                "checkpoint_sha256": plan["artifact"]["checkpoint_sha256"],
            }
            matches.append(compare(ref, items, rows, expected, coverage, meta["sha256"]))
    return matches
