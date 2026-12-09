"""Compare the C checkpoint path to the vendor sparse tiny oracle written by make_tiny_qwen4.py."""
import argparse
from array import array
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile


def compare(compiler, fixture, scratch):
    oracle = json.loads((fixture / "indexed-oracle.json").read_bytes())
    config = json.loads((fixture / "config.json").read_bytes())["text_config"]
    ids = oracle["ids"]
    assert oracle["budget"] == config["indexer_budget"]
    assert len(ids) > oracle["budget"] + oracle["group"]
    assert oracle["dense_ablation_max_delta"] > 1e-4
    expected = array("f")
    expected.frombytes((fixture / "indexed-oracle.f32").read_bytes())
    assert len(expected) == len(ids) * config["vocab_size"]
    env = dict(os.environ, MODELC_QSA_CONTEXT=str(config["max_position_embeddings"]), MODELC_THREADS="1")
    with tempfile.TemporaryDirectory(dir=scratch) as work:
        hidden = Path(work) / "trace"
        subprocess.run([compiler, "hidden", fixture, hidden], input=f"{len(ids)} " + " ".join(map(str, ids)) + "\n",
                       text=True, env=env, check=True, timeout=60)
        # hidden appends the vocabulary logits after the per-layer residuals and final normalized states.
        offset = len(ids) * config["hidden_size"] * (config["num_hidden_layers"] * config["hc_count"] + 1)
        actual = array("f")
        with hidden.open("rb") as f:
            f.seek(offset * actual.itemsize)
            actual.fromfile(f, len(expected))
            assert not f.read(1)
    assert all(map(math.isfinite, actual))
    split = oracle["first_sparse_row"] * config["vocab_size"]
    dense_error = max(abs(a - b) for a, b in zip(actual[:split], expected[:split]))
    sparse_error = max(abs(a - b) for a, b in zip(actual[split:], expected[split:]))
    assert max(dense_error, sparse_error) <= 2e-5, (dense_error, sparse_error)
    return dict(tokens=len(ids), logits=len(actual), dense_prefix_error=dense_error, sparse_error=sparse_error,
                dense_ablation_max_delta=oracle["dense_ablation_max_delta"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("compiler", type=Path)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(compare(args.compiler.resolve(), args.fixture.resolve(), args.scratch), indent=2))
