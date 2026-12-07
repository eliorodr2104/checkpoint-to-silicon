#!/usr/bin/env python3
"""Compare a native greedy target and its DSpark drafter over multiple requests in one server."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))

from tools.bench_ablation import file_identity, host_conditions, launch, memory_bytes, milliseconds, numbers, request_ids


def parse_turns(events, counts, limit, cap, draft):
    turns, ids = [], []
    for _, line in events:
        if line.startswith("TOKEN "):
            token = int(line[6:])
            if token < 0:
                raise ValueError("negative output token")
            ids.append(token)
        elif line.startswith("METRICS "):
            native = json.loads(line[8:])
            if len(turns) >= len(counts) or not 1 <= len(ids) <= limit:
                raise ValueError("unexpected number of turns or output tokens")
            if numbers(native, "prompt_tokens") != counts[len(turns)] or numbers(native, "reused_tokens") != 0:
                raise ValueError("the server did not prefill the requested turn")
            if numbers(native, "memory_budget_bytes") != cap or numbers(native, "peak_rss_bytes") > cap:
                raise ValueError("runtime memory limit or peak RSS differs from the requested contract")
            accepted = numbers(native, "accepted_drafts")
            proposed = numbers(native, "mtp_proposed") if draft else 0
            if accepted > proposed or (not draft and "mtp_proposed" in native):
                raise ValueError("invalid proposal counts or drafts in baseline")
            if draft:
                milliseconds(native, "mtp_proposal_ms")
                if not numbers(native, "mtp_weight_bytes"):
                    raise ValueError("draft weights were not mapped")
            elapsed = milliseconds(native, "decode_ms")
            turns.append({"ids": ids, "native": native,
                          "decode_tok_s": (len(ids) - 1) * 1000 / elapsed if elapsed and len(ids) > 1 else None})
            ids = []
    if ids or len(turns) != len(counts):
        raise ValueError("missing turn or unterminated token stream")
    if draft and not any(t["native"]["mtp_proposed"] for t in turns):
        raise ValueError("workload completed without a DSpark proposal")
    return turns


def compare(args, *, observe=None):
    args.binary = args.binary.resolve()
    info = json.loads(subprocess.check_output([args.binary, "info"], timeout=args.timeout))
    if not info.get("dspark"):
        raise ValueError("executable has no DSpark support")
    prompts = []
    for path in args.input:
        count, *ids = request_ids(path)
        if not ids or max(ids) >= info["vocab_size"]:
            raise ValueError(f"{path}: invalid native count or token ID")
        if count + args.tokens > info["context_limit"]:
            raise ValueError(f"{path}: request exceeds compiled context")
        prompts.append(ids)
    if len(prompts) < 2 or len(set(map(tuple, prompts))) != len(prompts):
        raise ValueError("provide at least two distinct tokenized turns")
    request = ''.join(f'generate {args.tokens}\n{len(ids)} ' + ' '.join(map(str, ids)) + '\n' for ids in prompts).encode()
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("MODEL_", "QWEN_"))}
    controls = dict(MODEL_REUSE="0", MODEL_LOCK="0", MODEL_KV="0", MODEL_SKIP="0", MODEL_PREFILL="neon",
                    MODEL_DECODE="cpu", MODEL_THREADS=str(args.threads), MODEL_MEMORY=args.memory)
    samples, expected = [], None
    caps = memory_bytes(args.memory)
    for role in "ABBA":
        settings = {**clean, **controls, "MODEL_DRAFT": "0" if role == "A" else str(args.depth)}
        if role == "B":
            settings["MODEL_MTP_DIR"] = str(args.checkpoint.resolve())
        before = host_conditions()
        if observe is None:
            events, wall_ms = launch([args.binary, "serve"], request, settings, args.timeout)
        else:
            events, wall_ms = launch([args.binary, "serve"], request, settings, args.timeout, observe=observe)
        turns = parse_turns(events, list(map(len, prompts)), args.tokens, caps, role == "B")
        output = [t["ids"] for t in turns]
        if expected is None:
            expected = output
        samples.append({"role": role, "turns": turns, "wall_ms": wall_ms, "host_before": before,
                        "host_after": host_conditions(), "parity": output == expected})
    summary = {}
    for role in "AB":
        rows = [s for s in samples if s["role"] == role]
        emitted = sum(len(t["ids"]) - 1 for s in rows for t in s["turns"])
        elapsed = sum(t["native"]["decode_ms"] for s in rows for t in s["turns"])
        summary[role] = {"session_wall_ms_median": statistics.median(s["wall_ms"] for s in rows),
                         "pooled_decode_tok_s": 1000 * emitted / elapsed if elapsed and emitted else None}
    return {"schema": 1, "order": "ABBA", "process": "fresh server per arm, turns share the server",
            "controls": controls, "draft_depth": args.depth, "token_limit": args.tokens, "input_ids": prompts,
            "request_sha256": hashlib.sha256(request).hexdigest(), "binary": file_identity(args.binary),
            "experts": file_identity(Path(str(args.binary) + ".experts")) if info.get("expert_file_bytes") else None,
            "mtp_file": file_identity(args.checkpoint / "mtp.safetensors"), "config": file_identity(args.checkpoint / "config.json"),
            "samples": samples, "summary": summary, "parity": all(s["parity"] for s in samples)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, nargs="+", required=True, help="distinct COUNT ID ... prompt files")
    parser.add_argument("--memory", required=True, help="total runtime RAM cap such as 6G")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--depth", type=int, choices=range(1, 8), default=3)
    parser.add_argument("--timeout", type=int, default=600, help="seconds per server")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.tokens < 2 or min(args.threads, args.timeout) < 1:
        parser.error("positive threads and timeout and at least two output tokens are required")
    if args.out.exists():
        parser.error("output already exists")
    report = compare(args)
    with args.out.open("x") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    return 0 if report["parity"] else 2


if __name__ == "__main__":
    sys.exit(main())
