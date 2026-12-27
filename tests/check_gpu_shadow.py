"""KV5 GPU prefill: the FP16 shadow kept between passes gives the logits of one filled anew for every pass.

    python3 -I tests/check_gpu_shadow.py BIN    a binary with the GPU path (tests/link.sh's build of tiny-qwen2)

Without a memory budget the runtime keeps the shadow and converts only the groups closed since; with one it drops it
after each pass. The requests extend a prefix, rewind inside a group, change the context and pass the 8,192 stride.
"""
import os
import random
import subprocess
import sys
import tempfile


def logits(binary, env, cases):
    data = "".join(f"generate {n} {len(ids)} {' '.join(map(str, ids))}\n" for ids, n in cases).encode()
    with tempfile.TemporaryDirectory(dir=os.path.dirname(binary)) as scratch:
        path = os.path.join(scratch, "logits")
        env = os.environ | {"MODEL_KV": "5", "MODEL_LOCK": "0", "MODEL_DUMP_LOGITS": path} | env
        run = subprocess.run([binary, "serve"], input=data, env=env, capture_output=True, timeout=300)
        if run.returncode or b"no GPU path" in run.stderr:
            raise SystemExit(run.stderr.decode(errors="replace"))
        with open(path, "rb") as f:
            return f.read(), run.stdout.count(b'"reused_tokens":0,')


rng = random.Random(5)
ids = [rng.randrange(1000, 60000) for _ in range(9000)]
fork = ids[:1300] + ids[6000:6400]
cases = [(ids[:n], 8) for n in (300, 420, 421, 700, 1500, 2700)]
cases += [(fork, 8), (fork[:1650] + ids[7000:7090], 40), (ids[5000:5600], 8), (ids[5000:5900], 8)]
cases += [(ids[:n], 4) for n in (8000, 8600, 8900)]
binary = os.path.abspath(sys.argv[1])
for path in ({"MODEL_PREFILL": "gpu"}, {"MODEL_PREFILL": "split", "MODEL_SPLIT_TOKENS": "64", "MODEL_GPU_SHARE": "0.6"}):
    kept, cold = logits(binary, path, cases)
    anew, _ = logits(binary, path | {"MODEL_MEMORY": "2G"}, cases)
    assert kept and cold < len(cases) // 2, "the requests did not reuse a prefix"
    assert kept == anew, f"{path['MODEL_PREFILL']}: the kept shadow changes the logits"
print("GPU shadow: kept and refilled give the same logits (gpu, split)")
