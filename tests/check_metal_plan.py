"""Lower tiny dense and MoE graphs twice, including with hybrid linking requested."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def check(root, name, full, mask):
    with tempfile.TemporaryDirectory(dir="build") as tmp:
        records = []
        for flag in ("0", "1"):
            out = Path(tmp) / flag
            out.mkdir()
            subprocess.run(["build/c2si", "lower", root / name, f"tests/fixtures/{name}-bits.json", "--corpora", root.parent / "corpora", "-o", out],
                           check=True, env=dict(os.environ, MODELC_METAL_HYBRID=flag, MODELC_THREADS="2"))
            text = (out / "schedule.h").read_text()
            records.append(([line for line in text.splitlines() if line.startswith(("#define MODEL_GPU", "#define MODEL_METAL"))],
                            (out / "forward.h").read_bytes()))
        assert records[0] == records[1]
        for field, value in dict(PLAN_VERSION=1, CPU_FALLBACK=1, HAS_OPS=int(bool(mask)),
                                 HAS_FULL_DRIVER=full, OP_MASK=mask).items():
            assert f"#define MODEL_METAL_{field} {value}" in records[0][0], records[0][0]


if __name__ == "__main__":
    root = Path(sys.argv[1])
    check(root, "tiny-qwen2", 1, 0)
    check(root, "tiny-qwen3moe", 0, 16)
