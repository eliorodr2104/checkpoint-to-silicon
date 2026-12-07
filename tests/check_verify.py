"""Compare a retained verification prefix with a new prefill for each draft depth."""
import json
import os
import subprocess
import sys


def metrics(binary, arguments, request, settings):
    output = subprocess.check_output([binary, *arguments], input=request, text=True, env=settings)
    return [json.loads(line[8:]) for line in output.splitlines() if line.startswith("METRICS ")]


def check(binary, ring):
    prefix = 128
    count = prefix + (128 if ring else 11)
    steps = (1, 3, 8)
    info = json.loads(subprocess.check_output([binary, "info"]))
    vocab = info["vocab_size"]
    ids = [2 + j * 37 % (vocab - 2) for j in range(count)]
    row = str(count) + " " + " ".join(map(str, ids)) + "\n"
    changed = row.replace(" 2 ", " 3 ", 1)
    for kv in ("0", "4", "5"):
        settings = {k: v for k, v in os.environ.items() if not k.startswith(("MODEL_", "QWEN_"))}
        settings.update(MODEL_THREADS="2", MODEL_KV=kv, MODEL_KIVI_FROM="16",
                        MODEL_PREFILL="neon", MODEL_BENCH_VERIFY_CHECK="1")
        if info["yarn_original"]:
            settings["MODEL_YARN"] = "0"
        requests = "".join(f"verify {prefix} {step} {row}" for step in steps)
        actual = metrics(binary, ["serve"], requests + f"verify {prefix} 1 {changed}", settings)
        assert len(actual) == len(steps) + 1 and actual[-1]["reused_tokens"] == 0
        reusable = not ring and kv != "5"
        for i, step in enumerate(steps):
            settings["MODEL_BENCH_STEP"] = str(step)
            cold, = metrics(binary, ["bench", str(prefix)], row, settings)
            got = actual[i]
            assert got["verify_reusable"] == reusable
            assert got["reused_tokens"] == (prefix if i and reusable else 0)
            assert (got["bench_checksum"], got["decode_steps"]) == (cold["bench_checksum"], cold["decode_steps"])
    print("verify: cold and same-session logit checksums match for three draft depths and KV formats")


if __name__ == "__main__":
    check(sys.argv[1], sys.argv[2:] == ["--ring"])
