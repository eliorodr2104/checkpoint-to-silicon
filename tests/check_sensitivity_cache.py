"""Run with a NumPy Python after make. Exercise the dense and MoE sensitivity files through bits."""
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import tempfile

import numpy as np
from check_hybrid_native import corpora, write_tokenizer
from make_tiny import FAMILIES, weights, write_safetensors


def small_file():
    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    resource.setrlimit(resource.RLIMIT_FSIZE, (64, 64))


def check(root):
    corpora(root / "corpora")
    cache = root / "sensitivity"
    env = dict(os.environ, MODELC_THREADS="2", VECLIB_MAXIMUM_THREADS="1", MODELC_MOE_ROWS="1",
               MODELC_MOE_LOW="3", MODELC_TMPDIR=str(root.resolve()))

    env.pop("MODELC_SENSITIVITY_REPORT", None)

    def run(report=False, limit=False):
        result = subprocess.run(["build/c2si", "bits", model, "--corpora", root / "corpora", "--memory", "1",
                                 "--sensitivity", cache, "--budget", "400000" if family == "tiny-qwen3" else "2000000"],
                                env=dict(env, MODELC_SENSITIVITY_REPORT="1") if report else env, text=True, capture_output=True,
                                preexec_fn=small_file if limit else None)
        if limit:
            assert result.returncode == 1 and f"cannot write {cache}" in result.stderr, result.stderr
        else:
            assert not result.returncode, result.stderr
        return result

    for family in ("tiny-qwen3", "tiny-qwen3moe"):
        model = root / family
        model.mkdir()
        config = dict(FAMILIES[family], vocab_size=320, hidden_size=128, num_hidden_layers=4,
                      intermediate_size=128, num_attention_heads=2, head_dim=64, eos_token_id=1)
        (model / "config.json").write_text(json.dumps(config))
        tensors = weights(config, np.random.default_rng(42))
        if family == "tiny-qwen3moe":
            # Only experts 0 and 1 see tokens, on a probe layer and a layer with no retained codes.
            for layer in (1, 2):
                tensors[f"model.layers.{layer}.mlp.gate.weight"].fill(0)
        write_safetensors(model / "model.safetensors", tensors)
        write_tokenizer(model)
        run()
        original = cache.read_bytes()
        table = json.loads(original)
        if family == "tiny-qwen3":
            assert all(pair == [None, None] for pair in table["structure"])
            assert all(m[key] is None for m in table["matrices"] for key in ("shared", "delta", "low_rank"))
            assert "sensitivity: read from" in run().stderr
            run(report=True, limit=True)
            assert cache.read_bytes() == original and not list(root.glob("sensitivity.*"))
            run(report=True)
            full = json.loads(cache.read_bytes())
            assert full["key"] != table["key"] and full["structure"][0][0] is not None
            assert any(m["fold"] is not None for m in table["matrices"])
            for a, b in zip(table["matrices"], full["matrices"], strict=True):
                for key in ("label", "kl", "table_kl", "fold", "heldout"):
                    assert a[key] == b[key]
            assert "sensitivity: read from" in run().stderr
            cache.unlink()
        else:
            for layer in table["layers"][1:3]:
                assert layer["uses"][2:] == [0] * 6
                assert all(x == 0 for x in layer["errors"][2 * 5:])
                assert all(x == 0 for x in layer["pairs"][2 * 12:])
            table["probes"] = [table["probes"][0]] * 16
            cache.write_text(json.dumps(table))
            assert "sensitivity: read from" in run().stderr
            table["probes"].append(table["probes"][0])
            cache.write_text(json.dumps(table))
            assert "sensitivity: read from" not in run().stderr
            assert cache.read_bytes() == original


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir="build") as directory:
        check(Path(directory))
    print("Sensitivity cache: atomic replacement, report modes, fold parity and probe bounds passed")
