#!/usr/bin/env python3
"""Verify Q4 relink and on/off parity using a tiny retained, previously generic build."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from bench_ablation import VARIANT_SETTINGS, embedded_payload, file_identity


def check(compiler, retained):
    schedule, driver = (retained / name for name in ("schedule.h", "forward.h"))
    weights, sidecar = (retained / name for name in ("weights.bin", "weights.bin.experts"))
    files = [schedule, driver, weights] + ([sidecar] if sidecar.exists() else [])
    assert sum(p.stat().st_size for p in files) <= 16 << 20, "expected a small retained fixture"
    text = schedule.read_text()
    assert "MODEL_EMITTED_Q4" not in text and "C2SI_Q4_KERNELS_ONLY" not in driver.read_text()
    assert "#define MODEL_GPU 1" not in text, "use a CPU-only retained fixture for this test"
    assert not re.search(r"(?m)^#define RESIDUAL_INPUTS [1-9]", text), "fixture needs Q4 without the residual activation plane"
    assert "MODEL_GENERATED_Q4" in VARIANT_SETTINGS
    before = [file_identity(p) for p in files]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("MODEL_", "MODELC_", "QWEN_"))}
    env.update(MODELC_EMIT_Q4="1", MODEL_KV="0", MODEL_PREFILL="neon", MODEL_DECODE="cpu", MODEL_THREADS="2",
               MODEL_DRAFT="0", MODEL_BUDGET="16M", MODEL_BENCH_VERIFY_CHECK="1")
    with tempfile.TemporaryDirectory(dir=Path.cwd(), prefix="q4-link-check-") as directory:
        env["TMPDIR"] = directory
        binary = Path(directory) / "q4"
        link = subprocess.run([compiler, "link", schedule, weights, binary], env=env, text=True, capture_output=True)
        assert link.returncode == 0, link.stderr
        assert "emitted retained Q4 kernels" in link.stderr
        assert embedded_payload(binary) == before[2]
        if sidecar.exists():
            assert file_identity(binary.with_suffix(".experts")) == before[3]
        info = json.loads(subprocess.check_output([binary, "info"], env=env))
        assert info["generated_q4_available"] and info["generated_q4"]
        count = 19
        ids = " ".join(str(7 + (j * 171 + j // 3) % (info["vocab_size"] - 7)) for j in range(count))
        request = f"{count} {ids}\n".encode()
        logits, checksums = [], []
        for enabled in (0, 1):
            settings = env | {"MODEL_GENERATED_Q4": str(enabled)}
            info = json.loads(subprocess.check_output([binary, "info"], env=settings))
            assert info["generated_q4_available"] and info["generated_q4"] == bool(enabled)
            logits.append(subprocess.check_output([binary, "logits", "1"], env=settings, input=request))
            bench = subprocess.check_output([binary, "bench", "8"], env=settings, input=request).decode()
            metrics, = (json.loads(line[8:]) for line in bench.splitlines() if line.startswith("METRICS "))
            assert metrics["decode_steps"] == count - 8
            checksums.append(metrics["bench_checksum"])
        assert len(logits[0]) == count * info["vocab_size"] * 4
        assert logits[0] == logits[1] and checksums[0] == checksums[1]
    assert before == [file_identity(p) for p in files]
    print(f"retained Q4: unchanged payload and headers, {count} logits rows and {count - 8} decode steps match bit for bit")


if __name__ == "__main__":
    compiler, retained = (Path(arg).resolve() for arg in sys.argv[1:])
    check(compiler, retained)
