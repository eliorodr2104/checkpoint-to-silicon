#!/usr/bin/env python3
"""Check C2Si hidden/score against a supplied synthetic Torch reference checkpoint."""
import argparse
import json
import math
from pathlib import Path
import struct
import subprocess
import tempfile


def token_input(ids):
    return f"{len(ids)} " + " ".join(map(str, ids)) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    binary, checkpoint = args.binary.resolve(), args.checkpoint.resolve()
    oracle = json.loads((checkpoint / "oracle.json").read_bytes())
    original_config = (checkpoint / "config.json").read_bytes()
    config = json.loads(original_config)["text_config"]
    ids, target, step = oracle["ids"], oracle["prefill"], oracle["decode"]
    vocab, width, streams, layers = (config[k] for k in ("vocab_size", "hidden_size", "hc_count", "num_hidden_layers"))
    assert len(ids) == len(target) == len(step) and all(len(row) == vocab for row in target + step)

    def cli(*command, ids=None):
        return subprocess.run([binary, *command], input=token_input(ids) if ids else None, capture_output=True,
                              text=True, timeout=30)

    with tempfile.TemporaryDirectory(dir=args.scratch, prefix="reference-") as work:
        work = Path(work)
        hidden = work / "hidden.f32"

        def logits(prefix):
            result = cli("hidden", checkpoint, hidden, ids=prefix)
            assert result.returncode == 0, result.stderr
            data = hidden.read_bytes()
            base = len(prefix) * (layers * width * streams + width)
            assert len(data) == 4 * (base + len(prefix) * vocab)
            return list(struct.unpack_from(f"<{len(prefix) * vocab}f", data, 4 * base))

        flat = logits(ids)
        if "carry_shape" in oracle:
            assert oracle["carry_shape"] == [layers, len(ids), width * streams]
            n = layers * len(ids) * width * streams
            reference_carry = struct.unpack(f"<{n}f", (checkpoint / "oracle-carries.f32").read_bytes())
            actual_carry = struct.unpack_from(f"<{n}f", hidden.read_bytes())
            max_carry = max(abs(a - b) for a, b in zip(actual_carry, reference_carry))
            assert max_carry < 2e-5, max_carry
            print(f"bound reference: {n} hyper carry values, max {max_carry:.2e}")
        prefill_error = max(abs(a - b) for a, b in zip(flat, (x for row in target for x in row)))
        prefix_error = max(max(abs(a - b) for a, b in zip(logits(ids[:k])[-vocab:], step[k - 1]))
                           for k in range(1, len(ids) + 1))
        assert prefill_error < 2e-5 and prefix_error < 2e-5, (prefill_error, prefix_error)
        print(f"bound reference: {len(ids)} × {vocab} logits, prefill max {prefill_error:.2e}, last token of each prefix max {prefix_error:.2e}")

        losses = [max(row) + math.log(sum(math.exp(x - max(row)) for x in row)) - row[token]
                  for row, token in zip(target[:-1], ids[1:])]
        score = cli("score", checkpoint, ids=ids)
        assert score.returncode == 0, score.stderr
        tag, nll, count, hits = score.stdout.split()
        assert tag == "SCORE" and int(count) == len(losses)
        assert int(hits) == sum(row.index(max(row)) == token for row, token in zip(target[:-1], ids[1:]))
        nll_error = abs(float(nll) - sum(losses) / len(losses))
        assert nll_error < 2e-5
        print(f"bound reference: NLL gap {nll_error:.2e} on {count} predictions")

        config_only = work / "config-only"
        config_only.mkdir()
        (config_only / "config.json").write_bytes(original_config)
        for command in [("compile", config_only, "-o", work / "bin"), ("bits", config_only),
                        ("quantize", config_only, work / "missing-bits"), ("lower", config_only, work / "missing-bits", "-o", work / "lowered")]:
            result = cli(*command)
            assert result.returncode == 1 and "no model.safetensors or model.safetensors.index.json" in result.stderr, result
        print("bound reference: build commands reject a checkpoint with missing weights")
        invalid = cli("hidden", checkpoint, hidden, ids=[vocab])
        assert invalid.returncode == 1 and "invalid token ID" in invalid.stderr


if __name__ == "__main__":
    main()
