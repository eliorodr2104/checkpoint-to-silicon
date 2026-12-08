#!/usr/bin/env python3
"""Screen existing C2Si compile reports by their C search scores. Never runs a model.

Example:
  python3 tools/pareto.py --study m4-same-inputs --max-ppl code=5 run-a.json run-b.json

The compiler fingerprints the search token IDs and effective readout mask.
Reports without those fingerprints can be inspected but have no certified frontier.
The study label attests that unrecorded conditions match, such as the toolchain
and any requested measurement workload and limits.
The CPU+GPU energy axis adds process CPU/SME energy to whole-system GPU energy.
Add --ablation-phase decode --ablation pair.json to require paired timings from
a single-case bench_compare.py ablate --plan-reports receipt. Repeat --ablation
for more pairs. Hold out the native gate when choosing candidates.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
from statistics import mean


DOMAINS = ("en", "it", "code", "math", "reasoning")
PANELS = ("heldout", "second_test", "audit")
METRICS = ("decode-tps", "prefill-512-tps", "decode-cpu-mj", "decode-cpu-gpu-mj", "peak-rss-bytes")
MAXIMIZE = {"decode-tps", "prefill-512-tps"}


def number(value, name, minimum=None, integer=False):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if (minimum is not None and value < minimum) or (integer and int(value) != value):
        raise ValueError(f"{name} has an invalid value")
    return int(value) if integer else value


def digest(value, name):
    if not isinstance(value, str) or not re.fullmatch(r"[a-fA-F0-9]{64}", value):
        raise ValueError(f"{name} must be a SHA-256 digest")
    return value.lower()


def json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key}")
        result[key] = value
    return result


def reference(rows, domain, tokens):
    row = rows[domain]
    if number(row["tokens"], f"{domain} tokens", integer=True) != tokens:
        raise ValueError(f"{domain} has a different search shape (expected {tokens} predictions)")
    return number(row["nll_reference"], f"{domain} reference NLL", 0)


def load_report(path, panel_consensus=False):
    report = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=json_object)
    if "verification" in report:
        verification = report["verification"]
        if not isinstance(verification, dict) or type(verification.get("native_c_agrees")) is not bool:
            raise ValueError("verification must identify native/C search agreement")
        if not verification["native_c_agrees"]:
            raise ValueError("compile report records native/C disagreement on search panels")
    declared = report["languages"]
    if not isinstance(declared, list) or not declared or len(set(declared)) != len(declared) or set(declared) - set(DOMAINS):
        raise ValueError("languages must be a nonempty list of distinct search domains")
    domains = tuple(domain for domain in DOMAINS if domain in declared)
    sha = report["sha256"]
    if not isinstance(sha["checkpoint"], list) or not sha["checkpoint"]:
        raise ValueError("sha256.checkpoint must identify the original weights")
    checkpoint = tuple(digest(value, "checkpoint") for value in sha["checkpoint"])
    config = digest(sha["config.json"], "config.json")
    tokenizer = digest(sha["tokenizer.json"], "tokenizer.json") if "tokenizer.json" in sha else None
    payload = digest(sha["payload"], "payload")
    target_names = ("name", "cpu", "source")
    target_counts = ("p_cores", "e_cores", "gpu_cores", "memory")
    target = report["target"]
    if any(not isinstance(target[name], str) or not target[name] for name in target_names):
        raise ValueError("target name, cpu and source are required")
    machine = tuple(target[name] for name in target_names) + tuple(
        number(target[name], f"target {name}", 0, integer=True) for name in target_counts
    )
    vocabulary = tuple(number(report["vocabulary"][key], f"vocabulary {key}", 1, integer=True)
                       for key in ("tokens", "readout_rows"))
    if vocabulary[1] > vocabulary[0]:
        raise ValueError("readout vocabulary exceeds source vocabulary")
    teacher = tuple(reference(report["panels"][panel], domain, 6 * 511)
                    for panel in PANELS for domain in domains)
    score = report["quality"]
    teacher += tuple(reference(score, domain, 18 * 511) for domain in domains)
    quality = {}
    for domain in domains:
        measured = number(score[domain]["nll"], f"{domain} NLL", 0)
        delta = number(score[domain]["delta_perplexity_pct"], f"{domain} delta perplexity", -100)
        expected = 100 * math.expm1(measured - score[domain]["nll_reference"])
        if not math.isclose(delta, expected, rel_tol=2e-6, abs_tol=.001):
            raise ValueError(f"{domain} delta perplexity disagrees with reported NLLs")
        quality[domain] = delta
    architecture = report["architecture"]
    if not isinstance(architecture, str) or not architecture:
        raise ValueError("architecture is required")
    identity, key = None, None
    if "search_cohort" in report:
        cohort = report["search_cohort"]
        if not isinstance(cohort, dict) or type(cohort.get("version")) is not int or cohort["version"] != 1:
            raise ValueError("unsupported search_cohort fingerprint version")
        identity = {"version": 1, "ids_sha256": digest(cohort["ids_sha256"], "search token IDs"),
                    "readout_mask_sha256": digest(cohort["readout_mask_sha256"], "search readout mask")}
        key = (checkpoint, config, tokenizer, architecture, machine, vocabulary, domains, teacher,
               identity["version"], identity["ids_sha256"], identity["readout_mask_sha256"])
    record = {
        "report": str(path),
        "payload_sha256": payload,
        "weight_bytes": number(report["weights_bytes"], "weights_bytes", 1, integer=True),
        "search_delta_ppl_pct": quality,
        "search_cohort": identity,
    }
    if panel_consensus:
        # Within a cohort all candidates share these teachers. NLL gives the same order as perplexity.
        record["panel_nll"] = {
            panel: {domain: number(report["panels"][panel][domain]["nll"], f"{panel}/{domain} NLL", 0)
                    for domain in domains} for panel in PANELS
        }
    return key, record, report


def observed(report, metric, rss):
    if metric == "peak-rss-bytes":
        if rss is None:
            raise ValueError("supply measured RSS with --rss REPORT BYTES")
        return rss
    if report["target"]["source"] != "probe":
        raise ValueError("performance needs a measured host target")
    perf = report["performance"]
    if metric == "prefill-512-tps":
        rows = [row for row in perf["prefill"] if row["tokens"] == 512]
        if len(rows) != 1:
            raise ValueError("expected one measured 512-token prefill")
        return number(rows[0]["tokens_per_second"], "prefill throughput", 1e-12)
    decode = perf["decode"]
    if (decode["prompt"], decode["tokens"], decode["drafts"]) != (128, 256, "none (teacher-forced)"):
        raise ValueError("decode measurements need 128 prompt and 256 teacher-forced tokens")
    if metric == "decode-tps":
        return number(decode["tokens_per_second"], "decode throughput", 1e-12)
    if "ri_energy_nj" not in perf["energy"]:
        raise ValueError("unknown process energy counter")
    cpu = number(decode["mj_per_token"], "process decode mJ/token", 0)
    if metric == "decode-cpu-mj":
        return cpu
    if "IOReport" not in perf["energy"]:
        raise ValueError("unknown GPU energy counter")
    gpu = number(decode["gpu_mj_per_token"], "GPU decode mJ/token", 0)
    return number(cpu + gpu, "decode total mJ/token")


def dominance_vector(candidate, metrics):
    return (candidate["weight_bytes"], *candidate["search_delta_ppl_pct"].values(),
            *(nll for panel in candidate.get("panel_nll", {}).values() for nll in panel.values()),
            *(-candidate["measurements"][m] if m in MAXIMIZE else candidate["measurements"][m] for m in metrics))


def frontier(candidates, metrics, *, latency_error=None, paired_latency=None):
    """Keep cost-model guard bands separate from measured point estimates."""
    vectors = [dominance_vector(record, metrics) for record in candidates]

    def dominates(i, j):
        other, point = vectors[i], vectors[j]
        if not all(a <= b for a, b in zip(other, point)):
            return False
        if paired_latency is not None:
            return True  # The caller visits only pairs with a measured latency advantage.
        if latency_error is None:
            return other != point
        upper = candidates[i]["predicted_ms_per_token"] + latency_error
        lower = candidates[j]["predicted_ms_per_token"] - latency_error
        return upper <= lower and (other != point or upper < lower)

    if paired_latency is not None:
        # Measurements from separate pairs can disagree about a common ordering.
        indices = {record["report"]: i for i, record in enumerate(candidates)}
        edges = [set() for _ in candidates]
        for a, b in paired_latency:
            i, j = indices[a], indices[b]
            if dominates(i, j):
                edges[i].add(j)

        def reaches(start, goal):
            seen, todo = set(), [start]
            while todo:
                i = todo.pop()
                if i == goal:
                    return True
                if i not in seen:
                    seen.add(i)
                    todo.extend(edges[i])
            return False

        dominated = {j for i, targets in enumerate(edges) for j in targets if not reaches(j, i)}
        return [record["report"] for j, record in enumerate(candidates) if j not in dominated]

    return [record["report"] for j, record in enumerate(candidates)
            if not any(dominates(i, j) for i in range(len(candidates)) if i != j)]


def paired_receipt(path, plans, phase):
    row = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=json_object)
    if (row["schema"], row["comparison"], row["mode"], row["process"], row["order"]) != (
            1, "equal-weight-plans", "teacher-forced", "fresh-per-request", "ABBA") or row.get("qualified") is False:
        raise ValueError("expected one qualified --plan-reports teacher-forced ABBA case")
    shape = row["input"]
    if shape["generation_limit"] is not None:
        raise ValueError("a teacher-forced receipt must have no generation limit")
    prompt = number(shape["prompt_tokens"], "prompt tokens", 1, integer=True)
    continuation = number(shape["continuation_tokens"], "continuation tokens", 1, integer=True)
    cap = number(row["memory_budget_bytes"], "runtime cap", 1, integer=True)
    size = number(row["weight_payload_bytes"], "equal operand bytes", 1, integer=True)
    reps = number(row["repetitions"], "ABBA blocks", 2, integer=True)
    controls, identities, core_bytes, operands = {}, [], {}, set()
    for role in "AB":
        artifact = row["artifacts"][role]
        sidecar = artifact["sidecar"]
        identity = (digest(artifact["binary"]["sha256"], "binary"), digest(artifact["core"]["sha256"], "core payload"),
                    digest(sidecar["sha256"], "expert sidecar") if sidecar is not None else None)
        operands.add(identity[1:])
        candidates = plans.get(identity, ())
        if len(candidates) != 1:
            raise ValueError(f"role {role} needs exactly one search-verified compile report matching all artifact digests")
        cohort, record = candidates[0]
        identities.append((cohort, record["report"]))
        core_bytes[role] = number(artifact["core"]["bytes"], "core bytes", 1, integer=True)
        sidecar_bytes = number(sidecar["bytes"], "expert bytes", 1, integer=True) if sidecar is not None else 0
        if (core_bytes[role] + sidecar_bytes != size or size != record["weight_bytes"]
                or size != artifact["weight_payload_bytes"] or artifact["search_cohort"] != record["search_cohort"]):
            raise ValueError(f"role {role} has mismatching payload bytes or search cohort")
        control = row["controls"][role]
        if not isinstance(control, dict) or not all(isinstance(value, str) for value in control.values()):
            raise ValueError(f"role {role} is missing native environment controls")
        control = dict(control)
        if control.pop("MODEL_EXPERT_FILE", None) != (sidecar["path"] if sidecar is not None else None):
            raise ValueError(f"role {role} did not use its identified expert sidecar")
        controls[role] = control
    (cohort_a, a), (cohort_b, b) = identities
    if cohort_a != cohort_b or len(operands) != 2:
        raise ValueError("the operands must be distinct plans from the same search cohort")
    fixed = {"MODEL_REUSE": "0", "MODEL_DRAFT": "0", "MODEL_SKIP": "0", "MODEL_BENCH_STEP": "1",
             "MODEL_PREFILL": "neon", "MODEL_DECODE": "cpu", "MODEL_SME_DECODE": "0"}
    if (controls["A"] != controls["B"] or row["memory_budget_bytes_by_role"] != {"A": cap, "B": cap}
            or not {"MODEL_THREADS", "MODEL_KV", "MODEL_MEMORY"} <= controls["A"].keys()
            or any(controls["A"].get(key) != value for key, value in fixed.items())):
        raise ValueError("runtime controls must describe the same fresh, exact NEON workload")
    host = {key: row["host"][key] for key in ("platform", "architecture")}
    hardware = row["host"].get("hardware")
    if (not all(isinstance(value, str) and value.strip() for value in host.values()) or not isinstance(hardware, dict)
            or not all(isinstance(hardware.get(key), str) and hardware[key].strip() for key in ("model", "cpu"))):
        raise ValueError("receipt is missing host model or CPU identity")
    host["hardware"] = {key: hardware[key].strip() for key in ("model", "cpu")}
    meter, max_load = row["energy_meter"], row["max_load"]
    if meter is not None and not isinstance(meter, str):
        raise ValueError("invalid energy meter path")
    workload = {"input_sha256": digest(shape["sha256"], "benchmark token IDs"), "prompt_tokens": prompt,
                "continuation_tokens": continuation, "host": host, "memory_bytes": cap, "controls": controls["A"],
                "warmup_per_variant": number(row["warmup_per_variant"], "warm-up count", 0, integer=True),
                "energy_meter": meter, "max_load": None if max_load is None else number(max_load, "load limit", 0),
                "timeout_seconds": number(row["timeout_seconds"], "timeout", 1e-12)}

    def native(sample, role):
        measured = sample["native"]
        if sample["role"] != role or (measured["prompt_tokens"], measured["decode_steps"], measured["reused_tokens"],
                                     measured["memory_budget_bytes"], measured["weights_bytes"]) != (
                prompt, continuation, 0, cap, core_bytes[role]):
            raise ValueError("native sample did not process the declared prompt, continuation, cap and operands")
        return measured

    proof, samples = row["repeatability_checks"], row["samples"]
    if len(proof) != 4 or len(samples) != 4 * reps:
        raise ValueError("incomplete native repeatability checks or ABBA blocks")
    checksums = {}
    for role, sample in zip("ABBA", proof):
        measured = native(sample, role)
        output = sample["output"]
        checksum = output["bench_checksum"]
        if (not isinstance(checksum, str) or not re.fullmatch(r"[0-9a-f]{16}", checksum)
                or checksum != measured["bench_checksum"] or output["generated_tokens"] != 0
                or checksums.setdefault(role, checksum) != checksum):
            raise ValueError("native repeatability checks disagree for a plan")
    deltas = []
    for block in range(reps):
        times = []
        for position, role in enumerate("ABBA", 1):
            sample = samples[block * 4 + position - 1]
            if (sample["block"], sample["position"]) != (block + 1, position):
                raise ValueError("timings are out of ABBA block order")
            times.append(number(native(sample, role)[phase + "_ms"], f"{phase} time", 1e-12))
        deltas.append(mean(times[1:3]) - mean(times[::3]))
    if a > b:
        a, b = b, a
        deltas = [-value for value in deltas]
    return cohort_a, workload, (a, b), deltas


def paired_frontiers(paths, plans, phase):
    receipts, rejected = {}, []
    for path in paths:
        try:
            cohort, workload, pair, deltas = paired_receipt(path, plans, phase)
            receipts.setdefault(cohort, []).append((path, workload, pair, deltas))
        except (OSError, KeyError, TypeError, ValueError, OverflowError) as error:
            rejected.append({"receipt": str(path), "reason": str(error)})
    evidence = {}
    for cohort, cases in receipts.items():
        workload = cases[0][1]
        if any(case[1] != workload for case in cases):
            rejected.extend({"receipt": str(path), "reason": "the search cohort contains different benchmark workloads"}
                            for path, _, _, _ in cases)
            continue
        pairs, faster = {}, set()
        for path, _, pair, deltas in cases:
            proof = pairs.setdefault(pair, {"reports": pair, "receipts": [], "b_minus_a_ms": []})
            proof["receipts"].append(str(path))
            proof["b_minus_a_ms"].extend(deltas)
        for (a, b), proof in pairs.items():
            blocks = proof["b_minus_a_ms"]
            low, high = min(blocks), max(blocks)
            proof["range_ms"] = [low, high]
            proof["faster_report"] = a if low > 0 else b if high < 0 else None
            if low > 0:
                faster.add((a, b))
            elif high < 0:
                faster.add((b, a))
        evidence[cohort] = (faster, {"workload": workload, "pairs": list(pairs.values())})
    return evidence, rejected


def archive(paths, study, limits, max_weights, max_rss, metrics, measurements, panel_consensus=False,
            *, ablations=(), ablation_phase=None):
    cohorts, excluded, plans = {}, [], {}
    requested = list(metrics)
    if max_rss is not None and "peak-rss-bytes" not in requested:
        requested.append("peak-rss-bytes")
    for path in paths:
        try:
            key, record, report = load_report(path, panel_consensus)
            quality = record["search_delta_ppl_pct"]
            for domain, limit in limits.items():
                if domain not in quality:
                    raise ValueError(f"requested domain {domain} is unavailable")
                if quality[domain] > limit:
                    raise ValueError(f"{domain} search perplexity exceeds {limit:g}%")
            if max_weights is not None and record["weight_bytes"] > max_weights:
                raise ValueError(f"weight payload exceeds {max_weights} bytes")
            rss = measurements.get(path.resolve())
            if max_rss is not None and rss is not None and rss > max_rss:
                raise ValueError(f"measured peak RSS exceeds {max_rss} bytes")
        except (OSError, KeyError, TypeError, ValueError, OverflowError) as error:
            excluded.append({"report": str(path), "reason": str(error)})
            continue

        measured = {} if rss is None else {"peak-rss-bytes": rss}
        missing = {}
        for metric in requested:
            try:
                measured[metric] = observed(report, metric, rss)
            except (KeyError, TypeError, ValueError, OverflowError) as error:
                missing[metric] = str(error)
        record["measurements"] = measured
        if missing:
            record["unavailable"] = missing
        cohorts.setdefault(key if key is not None else ("unverified", path.resolve()), []).append(record)
        if ablations and key is not None and report.get("verification", {}).get("native_c_agrees") is True:
            try:
                sha = report["sha256"]
                experts = digest(sha["experts"], "expert sidecar") if "experts" in sha else None
                identity = (digest(sha["binary"], "binary"), record["payload_sha256"], experts)
                plans.setdefault(identity, []).append((key, record))
            except (KeyError, ValueError):
                pass  # The report can still be displayed among candidates without paired evidence.

    evidence, rejected = paired_frontiers(ablations, plans, ablation_phase) if ablations else ({}, [])
    groups = []
    for key, records in cohorts.items():
        if records[0]["search_cohort"] is None:
            groups.append({"status": "unverified", "reason": "report has no search cohort fingerprint",
                           "candidates": records, "frontier": None})
            continue
        # Standard compile reports only populate performance after the gate. An incomplete
        # axis must not turn its availability into a gate-based selection among the rest.
        complete = all("unavailable" not in row for row in records)
        faster, study_evidence = evidence.get(key, (set(), {"workload": None, "pairs": []}))
        group = {"status": "complete" if complete else "incomplete", "candidates": records,
                 "frontier": frontier(records, metrics, paired_latency=faster if ablations else None) if complete else None}
        if ablations:
            sizes = Counter(record["weight_bytes"] for record in records)
            comparable = sum(count * (count - 1) // 2 for count in sizes.values())
            measured_pairs = len(study_evidence["pairs"])
            study_evidence.update(equal_byte_pairs_with_evidence=measured_pairs,
                                  equal_byte_pairs_without_evidence=comparable - measured_pairs)
            group["ablation"] = study_evidence
        groups.append(group)
    scope = "C search screening (agreement across the three search panels)" if panel_consensus else "C search screening (point estimates)"
    if ablations:
        scope += f" with paired native {ablation_phase} timings"
    result = {"study": study, "scope": scope, "extra_axes": metrics,
            "constraints": {"max_search_delta_ppl_pct": limits, "max_weight_bytes": max_weights,
                            "max_measured_peak_rss_bytes": max_rss},
            "cohorts": groups, "excluded": excluded}
    if ablations:
        result["ablation_phase"] = ablation_phase
        result["rejected_receipts"] = rejected
    return result


def domain_limit(arg):
    domain, _, text = arg.partition("=")
    try:
        if domain in DOMAINS:
            return domain, number(float(text), "maximum delta perplexity", -100)
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("expected en|it|code|math|reasoning=PERCENT")


def positive_int(arg):
    try:
        if int(arg) > 0:
            return int(arg)
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("expected a positive byte count")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", required=True, help="label for a set of matching measurement conditions")
    parser.add_argument("--max-ppl", action="append", type=domain_limit, default=[], metavar="DOMAIN=PERCENT")
    parser.add_argument("--max-weight-bytes", type=positive_int)
    parser.add_argument("--max-rss-bytes", type=positive_int)
    parser.add_argument("--rss", nargs=2, action="append", default=[], metavar=("REPORT", "BYTES"),
                        help="externally observed peak RSS under the study workload, not a configured memory limit")
    parser.add_argument("--metric", choices=METRICS, action="append", default=[])
    parser.add_argument("--ablation", action="append", type=Path, default=[], metavar="RECEIPT",
                        help="single-case equal-weight --plan-reports ABBA receipt, repeat for more pairs")
    parser.add_argument("--ablation-phase", choices=("prefill", "decode"), help="paired native time to compare")
    parser.add_argument("--panel-consensus", action="store_true",
                        help="require no worse NLL on each search panel and domain before declaring dominance")
    parser.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args(argv)
    path_ids = {p.resolve() for p in args.reports}
    if not args.study.strip() or len(path_ids) != len(args.reports):
        parser.error("provide a nonempty study label and distinct report paths")
    if bool(args.ablation) != bool(args.ablation_phase):
        parser.error("--ablation and --ablation-phase are required together")
    if args.ablation and set(args.metric) - {"peak-rss-bytes"}:
        parser.error("paired ABBA timings supersede performance summaries from compile reports")
    limits = dict(args.max_ppl)
    if len(limits) != len(args.max_ppl):
        parser.error("each domain can have only one limit")
    measurements = {}
    for report, byte_count in args.rss:
        path = Path(report).resolve()
        if path not in path_ids or path in measurements:
            parser.error("--rss must name an input report exactly once")
        try:
            measurements[path] = positive_int(byte_count)
        except argparse.ArgumentTypeError as error:
            parser.error(str(error))
    result = archive(args.reports, args.study, limits, args.max_weight_bytes, args.max_rss_bytes,
                     list(dict.fromkeys(args.metric)), measurements, args.panel_consensus,
                     ablations=args.ablation, ablation_phase=args.ablation_phase)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if any(group["frontier"] for group in result["cohorts"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
