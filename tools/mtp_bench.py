#!/usr/bin/env python3
"""ABBA decode benchmark of MTP-head drafts against plain decoding on one runtime binary.

usage: mtp_bench.py BINARY MEMORY TOKENS ROUNDS DEPTHS PROMPT.ids... > result.json
  BINARY   the compiled model (its model.draft sits next to it)
  MEMORY   MODEL_MEMORY, e.g. 8G (never above 10G)
  DEPTHS   comma list of MODEL_DRAFT depths for the drafted arms, e.g. 2,3
Each PROMPT.ids is the `serve` request body (count then ids). One `serve` process per arm and round; the first request of a
process is a discarded warm-up. Arms run A B B A ... (A = MODEL_DRAFT=0). A drafted arm must emit the same tokens as A.
"""
import json, os, statistics, subprocess, sys, time

binary, memory, count, rounds, depths, *prompts = sys.argv[1:]
count, rounds = int(count), int(rounds)
arms = ["base"] + [f"mtp{d}" for d in depths.split(",")]
if memory.upper().rstrip("GIB") and float(memory.upper().rstrip("GIB")) > 10:
    sys.exit("MODEL_MEMORY above 10G is not allowed")
BASE = dict(MODEL_PREFILL="neon", MODEL_DECODE="cpu", MODEL_GENERATED_Q4="0", MODEL_SKIP="0", MODEL_LOCK="0", MODEL_REUSE="0", MODEL_KV="0")


def run(arm):
    env = dict(os.environ, MODEL_MEMORY=memory, **BASE)
    if arm == "base":
        env["MODEL_DRAFT"] = "0"
    else:
        d = int(arm[3:])
        env.update(MODEL_DRAFT=str(d), MODEL_MTP="1")
    p = subprocess.Popen([binary, "serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=env)
    results = []
    for i, path in enumerate([prompts[0], *prompts]):
        ids = open(path).read().split()
        p.stdin.write(f"generate {count}\n" + " ".join(ids) + "\n"), p.stdin.flush()
        tokens, metrics = [], None
        for line in p.stdout:
            if line.startswith("TOKEN "):
                tokens.append(int(line.split()[1]))
            elif line.startswith("METRICS"):
                metrics = json.loads(line[8:])
                break
        if not metrics:
            sys.exit(f"{arm}: serve ended early")
        if i:
            results.append({"prompt": os.path.basename(path), "tokens": tokens, "decode_ms": metrics["decode_ms"], "steps": metrics["decode_steps"],
                            "accepted": metrics["accepted_drafts"], "trials": metrics.get("forward_lookup_trials"),
                            "replays": metrics.get("forward_lookup_replays"), "declined": metrics.get("forward_lookup_declined"),
                            "head_ms": metrics.get("head_ms"), "head_steps": metrics.get("head_steps"), "faults": None})
    p.stdin.close(), p.wait()
    return results


order = []
for r in range(rounds):
    order += arms if r % 2 == 0 else arms[::-1]
data = {a: [] for a in arms}
for arm in order:
    print(f"{time.strftime('%H:%M:%S')} {arm} load {os.getloadavg()[0]:.1f}", file=sys.stderr, flush=True)
    data[arm].append(run(arm))

summary = {}
reference = {r["prompt"]: r["tokens"] for r in data["base"][0]}
for arm, runs in data.items():
    tok = sum(len(r["tokens"]) - 1 for run_ in runs for r in run_)  # the first token comes from prefill
    ms = sum(r["decode_ms"] for run_ in runs for r in run_)
    steps = sum(r["steps"] for run_ in runs for r in run_)
    rate = [sum(len(r["tokens"]) - 1 for r in run_) / (sum(r["decode_ms"] for r in run_) / 1000) for run_ in runs]
    summary[arm] = {"tok_per_s": round(tok / (ms / 1000), 3), "tok_per_s_by_round": [round(x, 3) for x in rate],
                    "tokens_per_step": round(tok / steps, 3), "accepted_drafts": sum(r["accepted"] for run_ in runs for r in run_),
                    "replays": sum(r["replays"] or 0 for run_ in runs for r in run_), "trials": sum(r["trials"] or 0 for run_ in runs for r in run_),
                    "declined": sum(r["declined"] or 0 for run_ in runs for r in run_),
                    "head_ms_per_step": round(sum(r["head_ms"] or 0 for run_ in runs for r in run_) / max(1, sum(r["head_steps"] or 0 for run_ in runs for r in run_)), 3),
                    "identical_to_base": all(r["tokens"] == reference[r["prompt"]] for run_ in runs for r in run_)}
print(json.dumps({"binary": binary, "memory": memory, "tokens": count, "order": order, "summary": summary, "runs": data}))
sys.exit(0 if all(a["identical_to_base"] for a in summary.values()) else "a drafted arm emitted other tokens than plain decoding")
