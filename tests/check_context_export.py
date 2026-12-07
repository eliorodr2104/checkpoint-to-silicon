#!/usr/bin/env python3
"""Verify the native FP16 exporter against the scalar page-selection replay."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from context_select import replay


def check(binary):
    settings = {k: v for k, v in os.environ.items() if not k.startswith(("MODEL_", "QWEN_"))}
    settings.update(MODEL_KV="0", MODEL_PREFILL="neon", MODEL_DECODE="cpu", MODEL_THREADS="2")
    info = json.loads(subprocess.check_output([binary, "info"], env=settings))
    count = 49
    tokens = [7 + (j * 171 + j // 3) % (info["vocab_size"] - 7) for j in range(count)]
    request = f"{count} " + " ".join(map(str, tokens)) + "\n"
    first_key = None
    max_error = 0.
    for layer in (1, info["layers"]):
        trace = subprocess.check_output([binary, "attention-trace", str(layer)], env=settings, input=request, text=True)
        lines = trace.splitlines()
        header = json.loads(lines[0])
        assert header["layer"] == header["visit"] == layer - 1
        assert (header["backend"], header["kv_format"], header["window"]) == ("neon", "fp16", 0)
        assert header["query_heads"] > header["kv_heads"]
        rows = [json.loads(line) for line in lines[1:]]
        assert [(row["op"], row["position"]) for row in rows] == [(op, i) for i in range(count) for op in ("write", "query")]
        if first_key is None:
            first_key = rows[0]["key"]
        else:
            assert rows[0]["key"] != first_key, "the exporter appears to report the same layer twice"
        queries = rows[1::2]
        dense = list(replay(iter(lines), None, 1, 0, 16 << 20))
        sparse = list(replay(iter(lines), 0, 1, 0, 16 << 20))
        assert dense[-1]["queries"] == sparse[-1]["queries"] == count
        assert dense[-1]["max_abs_value_error"] == 0.
        assert sparse[-1]["selected_kv_group_rows"] < dense[-1]["exact_kv_group_rows"]
        for event, result in zip(queries, dense[:-1]):
            oracle = [v for head in result["head_metrics"] for v in head["exact_value"]]
            actual = event["native_attention"]
            assert len(actual) == len(oracle) == header["query_heads"] * header["width"]
            max_error = max(max_error, *(abs(a - b) for a, b in zip(actual, oracle)))
            assert all(math.isclose(a, b, rel_tol=3e-5, abs_tol=3e-5) for a, b in zip(actual, oracle)), (
                layer, event["position"], max(abs(a - b) for a, b in zip(actual, oracle)))
    for layer, overrides, diagnostic in (("0", {}, "invalid 1-based layer"),
                                        ("1", {"MODEL_KV": "1"}, "set MODEL_KV=0"),
                                        ("1", {"MODEL_PREFILL": "cpu"}, "MODEL_PREFILL=neon")):
        rejected = subprocess.run([binary, "attention-trace", layer], env=settings | overrides, input=request,
                                  text=True, capture_output=True)
        assert rejected.returncode and not rejected.stdout and diagnostic in rejected.stderr
    print(f"context export: two actual layers, native vs scalar max abs error {max_error:.7g}, fewer KV rows under selection")


if __name__ == "__main__":
    check(str(Path(sys.argv[1]).resolve()))
