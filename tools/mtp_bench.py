#!/usr/bin/env python3
"""ABBA decode benchmark of MTP or embedded block drafts against plain decoding on one runtime binary.

usage: mtp_bench.py BINARY MEMORY TOKENS ROUNDS DEPTHS PROMPT.ids... > result.json
  BINARY   the compiled model (MTP uses model.draft next to it or MODEL_MTP=/path)
  MEMORY   MODEL_MEMORY, e.g. 8G (never above 10G)
  DEPTHS   comma list of depths (MTP), or dfN for embedded DFlash, e.g. 2,df2,df4
MODEL_DRAFT_REPAIR, MODEL_DRAFT_ADAPT, MODEL_DRAFT_RESIDENCY, MODEL_DRAFT_LOOKUP and MODEL_VERIFY_METAL apply to drafted arms.
MODEL_VERIFY_FIXED, MODEL_VERIFY_SHARE, MODEL_VERIFY_MARGINAL and MODEL_DFLASH_TREE apply to dfN arms.
MODEL_DFLASH_KV16=1 stores confirmed draft K/V in FP16. MODEL_DRAFT_RESIDENCY=2 needs a route profile, 3 requires its residency bins.
MODEL_HYPER_MIXED applies to both sides. Compare the resulting target with the original separately.
Set MODEL_KV_SPILL to a directory for disk5 on both arms. MODEL_DFLASH_AUTO=1 enables periodic CPU probes.
Set MODEL_PREFILL=cpu to use SME for prompts and NEON for both decode arms.
Each PROMPT.ids is the `serve` request body (count then ids). One `serve` process per arm and round; the first request of a
process is a discarded warm-up. Arms run A B B A ... (A = MODEL_DRAFT=0). A drafted arm must emit the same tokens as A.
"""
import json, os, statistics, subprocess, sys, time

binary, memory, count, rounds, depths, *prompts = sys.argv[1:]
count, rounds = int(count), int(rounds)
arms = ["base"] + [d if d.startswith("df") else f"mtp{d}" for d in depths.split(",")]
valid = {f"{p}{i}" for p in ("df", "mtp") for i in range(1, 8)}
if not prompts or count < 2 or rounds < 1 or not set(arms[1:]) <= valid or len(set(arms)) != len(arms):
    sys.exit("expected prompts, at least two tokens, positive rounds and depths 1..7 or df1..df7")
if memory.upper().rstrip("GIB") and float(memory.upper().rstrip("GIB")) > 10:
    sys.exit("MODEL_MEMORY above 10G is not allowed")
BASE = dict(MODEL_PREFILL="neon", MODEL_DECODE="cpu", MODEL_GENERATED_Q4="0", MODEL_SKIP="0", MODEL_LOCK="0", MODEL_REUSE="0", MODEL_KV="5" if os.environ.get("MODEL_KV_SPILL") else "0")
if os.environ.get("MODEL_PREFILL") == "cpu":
    BASE.update(MODEL_PREFILL="cpu", MODEL_SME_DECODE="0", MODEL_SME_TOKENS=os.environ.get("MODEL_SME_TOKENS", "16"))


def run(arm):
    env = dict(os.environ, MODEL_MEMORY=memory, **BASE)
    mtp = env.pop("MODEL_MTP", "1")
    env.pop("MODEL_DFLASH", None)
    env.pop("MODEL_MTP_DIR", None)
    if arm == "base":
        env.update(MODEL_DRAFT="0", MODEL_VERIFY_METAL="0")
    elif arm.startswith("df"):
        env.update(MODEL_DRAFT=arm[2:], MODEL_DFLASH="1")
    else:
        env.update(MODEL_DRAFT=arm[3:], MODEL_MTP=mtp)
    p = subprocess.Popen([binary, "serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
    results = []
    for i, path in enumerate([prompts[0], *prompts]):
        with open(path) as source:
            ids = source.read().split()
        start = time.monotonic_ns()
        p.stdin.write(f"generate {count}\n" + " ".join(ids) + "\n"), p.stdin.flush()
        tokens, metrics = [], None
        for line in p.stdout:
            if line.startswith("TOKEN "):
                if not tokens:
                    first = time.monotonic_ns()
                tokens.append(int(line.split()[1]))
            elif line.startswith("METRICS"):
                end = time.monotonic_ns()
                metrics = json.loads(line[8:])
                break
        if not metrics or not tokens:
            sys.exit(f"{arm}: serve ended early")
        if i:
            results.append({"prompt": os.path.basename(path), "tokens": tokens, "decode_ms": metrics["decode_ms"], "steps": metrics["decode_steps"],
                            "input": metrics["prompt_tokens"], "prefill_ms": metrics["prefill_ms"],
                            "sme_expert_batches": metrics.get("sme_expert_batches"),
                            "ttft_ms": (first - start) / 1e6, "wall_ms": (end - start) / 1e6,
                            "prefill_io": metrics.get("prefill_experts"), "budget_checks": metrics.get("draft_budget_checks"),
                            "limited": metrics.get("draft_budget_limited"),
                            "draft_io": {k: v for k, v in metrics.items() if k.startswith("draft_")},
                            "dflash_timing": metrics.get("dflash_timing"), "ready_batches": metrics.get("expert_ready_batches"),
                            "estimated_anchor_bytes": metrics.get("draft_anchor_est_bytes"),
                            "estimated_block_bytes": metrics.get("draft_block_est_bytes"),
                            "accepted": metrics["accepted_drafts"], "trials": metrics.get("forward_lookup_trials"),
                            "replays": metrics.get("forward_lookup_replays"), "declined": metrics.get("forward_lookup_declined"),
                            "repairs": metrics.get("forward_lookup_repairs"), "repair_ms": metrics.get("forward_lookup_repair_ms"),
                            "proposed": metrics.get("dflash_proposed", metrics.get("head_proposed")),
                            "draft_kv_bytes": metrics.get("dflash_kv_bytes"), "draft_feature_bytes": metrics.get("dflash_feature_bytes"),
                            "draft_workspace_bytes": metrics.get("dflash_workspace_bytes"), "scheduler": metrics.get("expert_scheduler"),
                            "verify_batch": metrics.get("verify_batch"), "kv_spill": metrics.get("kv_spill"),
                            "dflash_auto": metrics.get("dflash_auto"), "dflash_audit": metrics.get("dflash_audit"),
                            "weight_pages": metrics.get("weight_pages"),
                            "dflash_policy": metrics.get("dflash_policy"), "compact_head_ms": metrics.get("compact_head_ms"),
                            "compact_head_calls": metrics.get("compact_head_calls"),
                            "dflash_ms": metrics.get("dflash_ms"), "verify_qk": metrics.get("verify_metal_qk"),
                            "verify_expert": metrics.get("verify_metal_expert"), "verify_wait_ms": metrics.get("verify_metal_wait_ms"),
                            "peak_rss_bytes": metrics.get("peak_rss_bytes"), "expert_io": metrics.get("decode_experts"),
                            "head_ms": metrics.get("head_ms"), "head_steps": metrics.get("head_steps"), "faults": None})
    p.stdin.close()
    if p.wait() or (arm != "base" and not any(r["trials"] and r["proposed"] for r in results)):
        sys.exit(f"{arm}: process failed or drafter did not verify proposals")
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
    prompt = sum(r["input"] for run_ in runs for r in run_)
    prefill = sum(r["prefill_ms"] for run_ in runs for r in run_)
    steps = sum(r["steps"] for run_ in runs for r in run_)
    rate = [sum(len(r["tokens"]) - 1 for r in run_) / (sum(r["decode_ms"] for r in run_) / 1000) for run_ in runs]
    summary[arm] = {"tok_per_s": round(tok / (ms / 1000), 3), "tok_per_s_by_round": [round(x, 3) for x in rate],
                    "prefill_tok_per_s": round(prompt * 1000 / prefill, 3),
                    "median_ttft_ms": round(statistics.median(r["ttft_ms"] for run_ in runs for r in run_), 3),
                    "wall_s_per_round": round(sum(r["wall_ms"] for run_ in runs for r in run_) / rounds / 1000, 3),
                    "depth_limited": sum(r["limited"] or 0 for run_ in runs for r in run_),
                    "tokens_per_step": round(tok / steps, 3), "accepted_drafts": sum(r["accepted"] for run_ in runs for r in run_),
                    "replays": sum(r["replays"] or 0 for run_ in runs for r in run_), "trials": sum(r["trials"] or 0 for run_ in runs for r in run_),
                    "repairs": sum(r["repairs"] or 0 for run_ in runs for r in run_),
                    "verified": sum((r["dflash_policy"] or {}).get("verified", 0) for run_ in runs for r in run_),
                    "proposed": sum(r["proposed"] or 0 for run_ in runs for r in run_),
                    "declined": sum(r["declined"] or 0 for run_ in runs for r in run_),
                    "head_ms_per_step": round(sum(r["head_ms"] or 0 for run_ in runs for r in run_) / max(1, sum(r["head_steps"] or 0 for run_ in runs for r in run_)), 3),
                    "identical_to_base": all(r["tokens"] == reference[r["prompt"]] for run_ in runs for r in run_)}
print(json.dumps({"binary": binary, "memory": memory, "tokens": count, "order": order, "summary": summary, "runs": data}))
sys.exit(0 if all(a["identical_to_base"] for a in summary.values()) else "a drafted arm emitted other tokens than plain decoding")
