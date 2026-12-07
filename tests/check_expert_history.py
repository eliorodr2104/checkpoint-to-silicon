"""Check an already linked tiny MoE binary with streamed experts and a fixed input."""
import json
import os
from pathlib import Path
import subprocess
import sys


def run(binary, request, settings, history):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("MODEL_", "QWEN_"))}
    env.update(settings, MODEL_PREFETCH_HISTORY=str(history))
    raw = subprocess.check_output([binary, "bench", "16"], input=request, env=env, text=True)
    return json.loads(next(line[8:] for line in raw.splitlines() if line.startswith("METRICS ")))


if __name__ == "__main__":
    binary = Path(sys.argv[1]).resolve()
    ids = " ".join(str(7 + n % 17) for n in range(96))
    request = "96 " + ids + "\n"
    settings = dict(MODEL_BUDGET="256K", MODEL_PREFETCH="2", MODEL_DECODE="cpu", MODEL_PREFILL="neon",
                    MODEL_DRAFT="0", MODEL_REUSE="0", MODEL_KV="0", MODEL_THREADS="2",
                    MODEL_BENCH_STEP="1", MODEL_BENCH_VERIFY_CHECK="1")
    baseline = run(binary, request, settings, 0)
    candidate = run(binary, request, settings, 1)
    assert baseline["decode_steps"] == candidate["decode_steps"] > 0
    assert baseline["bench_checksum"] == candidate["bench_checksum"]
    assert 0 < candidate["history_expert_predictions"]
    assert 0 <= candidate["history_expert_matches"] <= candidate["history_expert_predictions"]
    limited = run(binary, request, dict(settings, MODEL_SKIP="0.05"), 1)
    assert "history_expert_predictions" not in limited
    print("history prefetch: exact checksum,", candidate["history_expert_matches"], "matches of",
          candidate["history_expert_predictions"], "predictions; disabled with approximate routing")
