"""Use final_test's route prompts, wiki slice and mirrored order without relinking."""

import json
import os
import re
import subprocess
import sys
import threading
from pathlib import Path

from tools.measurement import counters, guard
from tools.measurement.transport import Session

from .evidence import atomic
from .identity import ROOT, identity, parse, record, require
from .native import check_info

CORPORA = ("wiki-test.txt", "it-test.conllu", "code-test.txt", "math-test.txt", "reasoning-test.txt")
PROMPTS = ROOT / "tools/route_study/prompts.py"


def bind(plan):
    if "performance" not in plan["tasks"]:
        return
    o = plan["options"]
    plan["prompt_script"] = record(PROMPTS)
    if not o["corpora"] or not plan["tools"]["c2si"]:
        plan["unavailable"]["performance"] = "supply --corpora and built c2si for existing workloads"
        return
    plan["corpora"] = {name: record(Path(o["corpora"]) / name) for name in CORPORA}


def prompts(o, attempt):
    codec = o["model"] + ".tokenizer.json"
    path = attempt / "prompts.in"
    subprocess.run([sys.executable, "-IB", PROMPTS, o["corpora"], codec, o["c2si"], path, "128"], check=True)
    lines = path.read_text().splitlines()

    def ids(text):
        n, *values = map(int, text.split())
        require(len(values) == n, "invalid prompt")
        return values

    route = [ids(lines[i * 2 + 1]) for i in (0, 6, 12)]
    text = (Path(o["corpora"]) / CORPORA[0]).read_text(errors="ignore")[20000:68000]
    data = json.dumps([{"text": text, "control": False}])
    wiki = ids(
        subprocess.check_output([o["c2si"], "tokenize", codec, "--segments", "-"], input=data, text=True)
    )
    atomic(attempt / "wiki.json", wiki)
    return route, wiki


def interval(session, helper, sequence, cap):
    meter = None
    if helper:
        meter = subprocess.Popen(
            [helper, "--json", "--idle", "3", "--pid", str(session.process.pid), "--wait"],
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        ready = meter.stdout.readline().strip() == "ready"
    try:
        requests = [session.request(ids, cap) for ids in sequence]
    finally:
        if meter:
            output, _ = meter.communicate(timeout=30)
    raw = None
    if meter and ready and not meter.returncode and output.startswith("ENERGY "):
        raw = parse(output[7:])
    return requests, raw


def order(compare):
    return ["default", compare, compare, "default"] * 2 if compare else ["default"]


def block(plan, mode, route, wiki, lengths, count):
    o = plan["options"]
    env = os.environ.copy()
    if mode != "default":
        env["MODEL_PREFILL"] = mode
    helper = o["energy"] if plan["protocol"]["energy"] and plan["tools"]["energy"] else None
    first = guard.calm(True)
    samples = []
    done = threading.Event()

    def monitor():
        while not done.wait(10):
            samples.append(guard.snapshot())

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    try:
        with Session(o["model"], env) as server:
            cold = server.request(route[0], 128)
            cold["process_cold_ttft_ms"] = (cold["token_ns"][0] - server.launch) / 1e6
            sequence = [route[i % 3] for i in range(count)]
            warm, raw = interval(server, helper, sequence, 128)
            baseline, pre = interval(server, helper, sequence, 1) if helper else ([], None)
            bench = [dict(server.request(wiki[: n + 96], n, "bench"), continuation=96) for n in lengths]
    finally:
        done.set()
        thread.join()
    samples.append(guard.snapshot())
    reasons = set(guard.noise(first, samples))
    all_rows = [cold, *warm, *baseline, *bench]
    for row in all_rows:
        m = row["metrics"]
        why = counters.backend(m, env.get("MODEL_PREFILL"))
        if why:
            reasons.add(why)
        if m.get("memory_pressure", 1) >= 2:
            reasons.add("native memory pressure")
    residency = [r["metrics"].get("expert_prefix_bytes") for r in warm]
    if all(residency) and max(residency) > 1.2 * min(residency):
        reasons.add("expert prefix residency changed by over 20%")
    if any(b["tokens"][0] != r["tokens"][0] for b, r in zip(baseline, warm)):
        reasons.add("prefill token mismatch")
    return {
        "mode": mode,
        "reasons": sorted(reasons),
        "samples": [first, *samples],
        "cold": cold,
        "warm": warm,
        "bench": bench,
        "baseline": baseline,
        "raw_energy": raw,
        "prefill_energy": pre,
        "token_digest": identity([r["tokens"] for r in [cold, *warm]]),
    }


def diagnostics(plan, attempt, lengths, wiki):
    result = {}
    if plan["protocol"]["diagnostics"] or plan["options"]["diagnostics"]:
        o = plan["options"]
        if plan["tools"]["membw"]:
            p = subprocess.run([o["membw"], "--mb", "1024"], capture_output=True, check=False)
            atomic(attempt / "membw.log", p.stdout + p.stderr)
            match = re.search(rb"MEMBW_CEILING gbps=([\d.]+)", p.stdout)
            if match and not p.returncode:
                result["cpu_ceiling_GB_s"] = float(match[1])
        for n in lengths:
            line = f"generate 96\n{n} " + " ".join(map(str, wiki[:n])) + "\n"
            p = subprocess.run(
                [o["model"], "serve"],
                env=dict(os.environ, MODEL_PROFILE="kernels"),
                input=line.encode(),
                capture_output=True,
                check=False,
            )
            atomic(attempt / f"kernels-{n}.log", p.stderr)
            if not p.returncode and b"profile: kernel-total " in p.stderr:
                result.setdefault("profiled_lengths", []).append(n)
    return result


def performance(plan, attempt):
    o = plan["options"]
    info = check_info(plan)
    atomic(attempt / "model-info.json", info)
    route, wiki = prompts(o, attempt)
    limit = info["context_limit"]
    require(all(len(ids) + 128 <= limit for ids in route), "route prompts exceed context")
    sizes = [64] if o["tier"] == "quick" else [64, 512, 2000] + ([4096] if o["tier"] == "full" else [])
    lengths = [n for n in sizes if n + 96 <= min(limit, len(wiki))]
    require(lengths, "no supported bench length")
    modes = order(o["compare_prefill"])
    rounds = 2 if o["tier"] != "quick" else 1
    attempts, clean, issues = [], [], []
    count = (plan["protocol"]["warm_requests"] + rounds - 1) // rounds
    for i in range(rounds):
        for retry in range(3):
            group = []
            for j, mode in enumerate(modes[:4] if i == 0 else modes[4:] or modes):
                b = block(plan, mode, route, wiki, lengths, count)
                atomic(attempt / f"block-{i}-{retry}-{j}.json", b)
                group.append(b)
            why = sorted({reason for b in group for reason in b["reasons"]})
            if len({b["token_digest"] for b in group}) != 1:
                why.append("divergent tokens")
            attempts.append({"round": i, "retry": retry, "reasons": why})
            if not why:
                clean.extend(group)
                break
            if any(reason in why for reason in ("unknown telemetry", "unsupported", "divergent tokens")):
                break
        if why:
            issues.extend(why)
            break
    summaries, lines = {}, []
    if len(clean) != rounds * min(4, len(modes)):
        clean.clear()
    for mode in sorted({b["mode"] for b in clean}):
        blocks = [b for b in clean if b["mode"] == mode]
        warm = [r for b in blocks for r in b["warm"]]
        summary = counters.summarize(warm)
        energy = []
        for b in blocks:
            n = sum(len(r["tokens"]) for r in b["warm"])
            energy.append(counters.energy(b["raw_energy"], b["prefill_energy"], n, n - len(b["warm"])))
        if plan["protocol"]["energy"] and not all(energy):
            issues.append("energy unavailable or counters did not advance")
        summaries[mode] = {
            "warm": summary,
            "unique_prompts": len({identity(ids) for ids in route}),
            "process_cold_ttft_ms": [b["cold"]["process_cold_ttft_ms"] for b in blocks],
            "bench": {
                str(n): counters.summarize([b["bench"][j] for b in blocks], True)
                for j, n in enumerate(lengths)
            },
            "energy": energy,
            "executed_backends": sorted(
                {r["metrics"].get("metal_executed_backend", "unknown") for r in warm}
            ),
        }
        lines.append(f"{mode} · {len(warm)} warm requests · {summary['decode_tokens_s']} decode tokens/s")
        for length, values in summaries[mode]["bench"].items():
            lines.append(
                f"{mode} · bench {length} · prefill {values['prefill_tokens_s']} tokens/s · teacher-forced decode {values['decode_tokens_s']} tokens/s"
            )
        if "p50" in summary["ttft_ms"]:
            lines.append(f"{mode} · warm TTFT P50 {summary['ttft_ms']['p50']:.3f} ms")
        for channel in sorted({k for interval in energy for k in interval}):
            values = [e[channel]["mj_per_output"] for e in energy if channel in e]
            lines.append(
                f"{channel} · {sum(values) / len(values):.3f} mJ/output token ({min(values):.3f}–{max(values):.3f})"
            )
    extra = diagnostics(plan, attempt, lengths, wiki)
    if (plan["protocol"]["diagnostics"] or o["diagnostics"]) and (
        not extra.get("cpu_ceiling_GB_s") or extra.get("profiled_lengths") != lengths
    ):
        issues.append("bandwidth or kernel profile unavailable")
    return {
        "status": "PARTIAL" if issues else "COMPLETE",
        "origin": "MEASURED",
        "source": "private/performance/" + attempt.name,
        "summary": lines + issues,
        "attempts": attempts,
        "excluded_lengths": sorted(set(sizes) - set(lengths)),
        "workloads": summaries,
        "diagnostics": extra,
        "cache": "process cold, filesystem cache uncontrolled",
        "energy_scope": "process and device channels overlap. Absent channels unavailable or stalled.",
    }
