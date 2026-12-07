"""Check that KV tuning extends only a complete resident prefill block."""

import json
import os
import random
import subprocess
import sys


def serve(binary, ids, prompts, kv, budget, reuse):
    settings = {key: value for key, value in os.environ.items() if not key.startswith(("MODEL_", "QWEN_"))}
    settings.update(MODEL_THREADS="2", MODEL_SME_UNITS="1", MODEL_PREFILL="neon", MODEL_KV=kv,
                    MODEL_KIVI_FROM="1024", MODEL_DRAFT="0", MODEL_MEMORY="64M", MODEL_BUDGET=budget,
                    MODEL_REUSE=reuse)
    requests = "".join(f"generate 17 {n} " + " ".join(map(str, ids[:n])) + "\n" for n in prompts)
    output = subprocess.check_output([binary, "serve"], input=requests, text=True, env=settings)
    tokens = [int(line[6:]) for line in output.splitlines() if line.startswith("TOKEN ")]
    metrics = [json.loads(line[8:]) for line in output.splitlines() if line.startswith("METRICS ")]
    assert [m["prompt_tokens"] for m in metrics] == list(prompts)
    return tokens, metrics


def compare(binary, ids, prompts, kv, budget, expected):
    baseline, cold = serve(binary, ids, prompts, kv, budget, "exact")
    extended, warm = serve(binary, ids, prompts, kv, budget, "exact-block")
    assert extended == baseline, (kv, budget)
    assert [m["decode_steps"] for m in warm] == [m["decode_steps"] for m in cold], (kv, budget)
    assert [m["reused_tokens"] for m in warm] == expected, (kv, budget, warm)
    fresh = [sum(m["prompt_tokens"] - m["reused_tokens"] for m in ms) for ms in (cold, warm)]
    assert fresh[0] - fresh[1] == (1024 if budget != "1" else 0), (kv, budget, fresh)
    if budget == "1":
        assert any(m["prefill_experts"]["misses"] for m in warm), warm
    print(f"KV {kv}, expert budget {budget}: {fresh[0]} → {fresh[1]} fresh prefill tokens, identical greedy output")


def main(binary):
    info = json.loads(subprocess.check_output([binary, "info"]))
    assert info["weights_bytes"] + info["expert_file_bytes"] < 16 << 20 and info["expert_file_bytes"], "use tiny Inkling"
    rng = random.Random(1729)
    ids = [rng.randrange(2, info["vocab_size"]) for _ in range(4096)]
    # A shorter request and an extension from an incomplete block must both start cold.
    compare(binary, ids, (1024, 4096, 4096, 1023, 2048), "4", "64M", [0, 1024, 4096, 0, 0])
    for kv in ("0", "1", "3", "5"):
        if info["kv_formats"] & (1 << int(kv)):
            compare(binary, ids, (1024, 4096, 4096), kv, "64M", [0, 1024, 4096])
    compare(binary, ids, (1024, 4096, 4096), "4", "1", [0, 0, 4096])


if __name__ == "__main__":
    main(sys.argv[1])
