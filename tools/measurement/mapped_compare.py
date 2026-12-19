"""Compare first-step distributions on identical prompts. This is a smoke test, not a quality certificate."""
import argparse
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np

from tools.certify.identity import require
from tools.measurement.transport import Session


def encode(directory, prompt):
    segments = [{"text": "<s>", "control": True}, {"text": prompt, "control": False}]
    data = subprocess.check_output(["build/c2si", "tokenize", directory, "--segments", "-"],
                                   input=json.dumps(segments).encode())
    count, *ids = map(int, data.split())
    require(len(ids) == count, "invalid tokenizer result")
    return ids


def run(binary, directory, rows, limit):
    info = json.loads(subprocess.check_output([binary, "info"]))
    vocab = info["vocab"]
    with tempfile.TemporaryDirectory(dir="build") as root:
        dump = Path(root).resolve() / "logits"
        env = dict(os.environ, MODEL_REUSE="0", MODEL_DUMP_LOGITS=str(dump))
        if info["standalone"]:
            env.pop("MODEL_DIR", None)
        else:
            env["MODEL_DIR"] = str(directory)
        with Session(binary, env) as session:
            results = [session.request(ids, limit) for ids in rows]
        with dump.open("rb") as stream:
            for ids, result in zip(rows, results):
                require(len(result["tokens"]) == limit, "short generation")
                require(struct.unpack("<II", stream.read(8)) == (vocab, len(ids)), "wrong logit header")
                x = np.fromfile(stream, "<f4", vocab).astype(float)
                require(len(x) == vocab and np.isfinite(x).all(), "truncated or invalid logits")
                require(x.argmax() == result["tokens"][0], "greedy token mismatch")
                x -= x.max()
                result["logp"] = x - np.log(np.exp(x).sum())
            require(not stream.read(1), "trailing logit data")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("prompts", nargs="+")
    parser.add_argument("--tokens", type=int, default=1)
    args = parser.parse_args()
    rows = [encode(args.checkpoint, text) for text in args.prompts]
    candidate = run(args.candidate, args.checkpoint, rows, args.tokens)
    reference = run(args.reference, args.checkpoint, rows, args.tokens)
    for ids, a, b in zip(rows, reference, candidate):
        require(a["logp"].shape == b["logp"].shape, "vocabulary mismatch")
        kl = float(np.exp(a["logp"]) @ (a["logp"] - b["logp"]))
        print(json.dumps(dict(input=ids, reference=a["tokens"], candidate=b["tokens"], kl=kl,
                              reference_ms=a["metrics"]["prefill_ms"], candidate_ms=b["metrics"]["prefill_ms"]),
                         allow_nan=False))


if __name__ == "__main__":
    main()
