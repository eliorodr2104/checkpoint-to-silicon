"""Relink one tiny lowered simple driver with and without workspace reuse."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def check(compiler, lowered):
    schedule = (lowered / "schedule.h").read_text()
    forward = (lowered / "forward.h").read_text()
    weights = lowered / "weights.bin"
    override = re.compile(r"(?m)^#define MODEL_REUSE_WORKSPACE [01]$")
    assert len(override.findall(forward)) == 1, "expected a newly lowered simple driver"
    # Both links are CPU-only, including on hosts where the default schedule requests Metal.
    schedule = re.sub(r"(?m)^#define MODEL_GPU 1$", "#define MODEL_GPU 0", schedule)
    moe = bool(re.search(r"(?m)^#define MODEL_EXPERTS ", schedule))
    block = 1024 if moe else 256
    settings = {k: v for k, v in os.environ.items() if not k.startswith(("MODEL_", "MODELC_", "QWEN_"))}
    settings.update(MODEL_THREADS="2", MODEL_KV="0", MODEL_PREFILL="neon", MODEL_DECODE="cpu",
                    MODEL_DRAFT="0", MODEL_BENCH_VERIFY_CHECK="1")
    if moe:
        settings["MODEL_BUDGET"] = "1"  # force streamed expert reads

    def run(binary, args, data=None):
        return subprocess.check_output([binary, *args], input=data, env=settings)

    def request(count):
        ids = " ".join(str(7 + (j * 171 + j // 3) % (info["vocab_size"] - 7)) for j in range(count))
        return f"{count} {ids}\n".encode()

    with tempfile.TemporaryDirectory(dir=lowered.parent, prefix="workspace-check-") as temp:
        path = Path(temp)
        (path / "schedule.h").write_text(schedule)
        binaries = []
        for enabled in (0, 1):
            (path / "forward.h").write_text(override.sub(f"#define MODEL_REUSE_WORKSPACE {enabled}", forward))
            binary = path / f"reuse-{enabled}"
            subprocess.run([compiler, "link", path / "schedule.h", weights, binary], env=settings, check=True)
            binaries.append(binary)
        info, reused_info = (json.loads(run(bin, ["info"])) for bin in binaries)
        assert info["weights_bytes"] == reused_info["weights_bytes"] == weights.stat().st_size
        assert info["expert_file_bytes"] == reused_info["expert_file_bytes"]
        assert run(binaries[0], ["logits", "10"], request(13)) == run(binaries[1], ["logits", "10"], request(13))
        for step in (1, 7):
            settings["MODEL_BENCH_STEP"] = str(step)
            prompt = min(block + 3, info["context_limit"] - 11)
            data = request(prompt + 11)
            results = []
            for binary in binaries:
                output = run(binary, ["bench", str(prompt)], data).decode()
                record, = (json.loads(line[8:]) for line in output.splitlines() if line.startswith("METRICS "))
                results.append((record["decode_steps"], record["bench_checksum"]))
            assert results[0] == results[1]

    dims = {k: int(v) for k, v in re.findall(r"(?m)^#define MODEL_(Q|KV|HIDDEN) (\d+)$", schedule)}
    saved = 4 * block * min(2 * (dims["Q"] + dims["KV"]), 2 * dims["HIDDEN"])
    assert saved > 0
    print(f"workspace: exact decode logits and batched checksums, {saved} planned static bytes saved")


if __name__ == "__main__":
    compiler, lowered = map(lambda value: Path(value).resolve(), sys.argv[1:])
    check(compiler, lowered)
