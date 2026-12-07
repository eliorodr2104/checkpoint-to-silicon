#!/usr/bin/env python3
"""Screen existing C2Si compile reports by their C search scores. Never runs a model.

Example:
  python3 tools/pareto.py --study m4-same-inputs --max-ppl code=5 run-a.json run-b.json

The compiler fingerprints the search token IDs and effective readout mask.
Reports without those fingerprints can be inspected but have no certified frontier.
The study label attests that unrecorded conditions match, such as the toolchain
and any requested measurement workload and limits.
The CPU+GPU energy axis adds process CPU/SME energy to whole-system GPU energy.
The output uses point estimates. Hold out the native gate when choosing candidates.
"""
import argparse
import json
import math
from pathlib import Path
import re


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


def frontier(candidates, metrics, *, latency_error=None):
    """Keep cost-model guard bands separate from measured point estimates."""
    vectors = [dominance_vector(record, metrics) for record in candidates]

    def dominates(i, j):
        other, point = vectors[i], vectors[j]
        if not all(a <= b for a, b in zip(other, point)):
            return False
        if latency_error is None:
            return other != point
        upper = candidates[i]["predicted_ms_per_token"] + latency_error
        lower = candidates[j]["predicted_ms_per_token"] - latency_error
        return upper <= lower and (other != point or upper < lower)

    return [record["report"] for j, record in enumerate(candidates)
            if not any(dominates(i, j) for i in range(len(candidates)) if i != j)]


def archive(paths, study, limits, max_weights, max_rss, metrics, measurements, panel_consensus=False):
    cohorts, excluded = {}, []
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

    groups = []
    for records in cohorts.values():
        if records[0]["search_cohort"] is None:
            groups.append({"status": "unverified", "reason": "report has no search cohort fingerprint",
                           "candidates": records, "frontier": None})
            continue
        # Standard compile reports only populate performance after the gate. An incomplete
        # axis must not turn its availability into a gate-based selection among the rest.
        complete = all("unavailable" not in row for row in records)
        groups.append({"status": "complete" if complete else "incomplete", "candidates": records,
                       "frontier": frontier(records, metrics) if complete else None})
    scope = "C search screening (agreement across the three search panels)" if panel_consensus else "C search screening (point estimates)"
    return {"study": study, "scope": scope, "extra_axes": metrics,
            "constraints": {"max_search_delta_ppl_pct": limits, "max_weight_bytes": max_weights,
                            "max_measured_peak_rss_bytes": max_rss},
            "cohorts": groups, "excluded": excluded}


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
    parser.add_argument("--panel-consensus", action="store_true",
                        help="require no worse NLL on each search panel and domain before declaring dominance")
    parser.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args(argv)
    path_ids = {p.resolve() for p in args.reports}
    if not args.study.strip() or len(path_ids) != len(args.reports):
        parser.error("provide a nonempty study label and distinct report paths")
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
                     list(dict.fromkeys(args.metric)), measurements, args.panel_consensus)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if any(group["frontier"] for group in result["cohorts"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
