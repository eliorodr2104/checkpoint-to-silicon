#!/usr/bin/env python3
"""Verify hybrid prefill on a standalone binary linked from tiny lowered weights."""

import json
import os
import random
import statistics
import subprocess
import sys
from pathlib import Path


def run(binary, command, inputs, **settings):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("MODEL_", "QWEN_"))}
    env.update(MODEL_THREADS="2", MODEL_SME_UNITS="1", MODEL_DRAFT="0", MODEL_MEMORY="64M")
    env.update(settings)
    result = subprocess.run([binary, *command], input=inputs, text=True, capture_output=True, check=True, env=env)
    return result.stdout


def row(ids):
    return f"{len(ids)} " + " ".join(map(str, ids)) + "\n"


def bench(binary, ids, length, operations, requested):
    metrics = {"cpu": [], "hybrid": []}
    for backend in ("cpu", "hybrid", "hybrid", "cpu"):
        output = run(binary, ["bench", str(length)], row(ids[:length + 1]),
                     MODEL_PREFILL=backend, MODEL_BUDGET="1", MODEL_KV="0", **requested)
        m = json.loads(next(line[8:] for line in output.splitlines() if line.startswith("METRICS ")))
        assert m["prefill_experts"]["misses"] > 0
        batches = {name: m[f"hybrid_{name}_batches"] for name in ("residual", "message", "bf16", "conv", "expert")}
        batches["attention"] = m["hybrid_attention_full_batches"] + m["hybrid_attention_ring_batches"]
        assert {name for name, count in batches.items() if count} == (operations if backend == "hybrid" else set()), m
        if backend == "hybrid":
            commands = m["hybrid_metal_commands"]
            assert m["hybrid_metal_ms"] > 0 and commands > 0, m
            assert m["metal_dispatches"] >= commands
            if "expert" in operations:
                assert m["metal_op_coverage"]["expert"] >= 3 * batches["expert"]
            if "attention" in operations:
                assert m["hybrid_attention_ring_batches"] > 0, m
                if length > 1024:
                    assert m["hybrid_attention_full_batches"] > 0 and m["hybrid_attention_fallbacks"] > 0, m
        else:
            assert m["hybrid_metal_commands"] == 0 and m["hybrid_metal_ms"] == 0, m
        metrics[backend].append((m, batches))
    cpu, hybrid = (statistics.median(m["prefill_ms"] for m, _ in metrics[backend]) for backend in ("cpu", "hybrid"))
    gpu = statistics.median(m["hybrid_metal_ms"] for m, _ in metrics["hybrid"])
    sample, batches = metrics["hybrid"][0]
    counts = ", ".join(f"{name}={batches[name]}" for name in sorted(operations))
    if "attention" in operations:
        counts += (f" (positional={sample['hybrid_attention_full_batches']}, ring={sample['hybrid_attention_ring_batches']},"
                   f" CPU fallbacks={sample['hybrid_attention_fallbacks']})")
    print(f"{length}-token streamed prompt: CPU {cpu:.2f} ms, hybrid {hybrid:.2f} ms "
          f"({gpu:.2f} ms device), {sample['hybrid_metal_commands']} commands, {counts}")


def main(binary, op="message"):
    info = json.loads(run(binary, ["info"], ""))
    assert info["gpu_hybrid"] and not info["gpu"]
    assert info["weights_bytes"] + info["expert_file_bytes"] < 16 << 20, "use the tiny model"
    masks = {"message": 2, "bf16": 4, "conv": 8, "expert": 16, "attention": 32}
    operations = set(masks) if op == "combined" else {op}
    for name in operations - {"bf16"}:
        assert info[f"gpu_hybrid_{name}"]
    rng = random.Random(1729)
    # A row longer than the 1,024-token MoE block tests the taps carried into its next pass.
    lengths = (145, 513, 1037) if operations & {"conv", "attention"} else (145, 513)
    ids = [rng.randrange(2, info["vocab_size"]) for _ in range(lengths[-1] + 1)]
    prompts = "".join(row(ids[:length]) for length in lengths)
    requested = {"MODEL_HYBRID_OPS": str(sum(masks[name] for name in operations))}
    if operations & {"expert", "attention"}:
        # Match the CPU reduction order measured by these kernels. A full-size block still exercises SME fallback.
        requested["MODEL_SME_TOKENS"] = "1024"
    failures = []
    for kv in ("0", "4", "5"):
        totals = []
        for backend in ("cpu", "hybrid"):
            output = run(binary, ["score"], prompts, MODEL_PREFILL=backend, MODEL_KV=kv, MODEL_KIVI_FROM="16", **requested)
            scores = [line.split() for line in output.splitlines() if line.startswith("ROW ")]
            assert [int(r[2]) for r in scores] == [length - 1 for length in lengths]
            totals.append([float(r[1]) / int(r[2]) for r in scores])
        gap = max(abs(a - b) for a, b in zip(*totals))
        print(f"KV {kv}: largest CPU/hybrid NLL gap {gap:.6g} nat/token")
        if gap >= 0.002:
            failures.append((kv, gap))

    if op == "combined":
        def combined(batch):
            result = run(binary, ["generate", "1"], row(ids[:512]), MODEL_PREFILL="hybrid",
                         MODEL_KV="0", MODEL_METAL_BATCH=batch, **requested).splitlines()
            metrics = json.loads(next(line[8:] for line in result if line.startswith("METRICS ")))
            return [line for line in result if line.startswith("TOKEN ")], metrics

        before, serial = combined("0")
        after, grouped = combined("1")
        assert before and after == before
        assert grouped["metal_op_coverage"] == serial["metal_op_coverage"]
        assert 0 < grouped["metal_commands"] < serial["metal_commands"], (grouped, serial)

    bench_lengths = (512, 1037) if op == "combined" else ((1037,) if lengths[-1] == 1037 else (512,))
    for length in bench_lengths:
        bench(binary, ids, length, operations, requested)
    assert not failures, failures


if __name__ == "__main__":
    choices = {"--bf16": "bf16", "--conv": "conv", "--expert": "expert", "--attention": "attention", "--combined": "combined"}
    assert len(sys.argv) in (2, 3) and (len(sys.argv) == 2 or sys.argv[2] in choices), (
        "usage: check_hybrid.py BINARY [--bf16|--conv|--expert|--attention|--combined]"
    )
    main(str(Path(sys.argv[1]).resolve()), choices[sys.argv[2]] if len(sys.argv) == 3 else "message")
