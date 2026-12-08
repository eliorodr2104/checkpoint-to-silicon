#!/usr/bin/env python3
"""Verify cache-only lowering on an existing tiny checkpoint."""

import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def loop_carry(segments, config):
    # The tiny loop fixture has one entry for each of five attention projections and its expert collection.
    loop = config["loop_config"]
    matrix = 5 * 512 * config["hidden_size"] * 4
    for path in segments:
        try:
            with path.open("rb") as stream:
                for _ in range(loop["core_end"] - loop["core_start"]):
                    for _ in range(6):
                        size, = struct.unpack("<Q", stream.read(8))
                        if size > path.stat().st_size:
                            raise ValueError("not a loop segment")
                        stream.seek(size, os.SEEK_CUR)
                    if stream.read(1) != b"\x00":
                        raise ValueError("not a loop segment with refit disabled")
                    stream.seek(4 * config["n_routed_experts"], os.SEEK_CUR)
                offset = stream.tell()
                raw = stream.read(20)
                n, _, previous, passes, has_pre = struct.unpack("<5I", raw)
                if passes == loop["num_passes"] and previous and has_pre == 1:
                    if stream.tell() + (1 + n + previous + has_pre) * matrix == path.stat().st_size:
                        return path, offset, raw
        except (ValueError, struct.error):
            continue
    raise AssertionError("missing multi-pass carry record")


def test(compiler, model, bits):
    config = json.loads((Path(model) / "config.json").read_text())
    config = config.get("text_config", config)
    looped = "loop_config" in config
    tied = config.get("tie_word_embeddings", False)
    with tempfile.TemporaryDirectory(dir="build", prefix="lower-cache-") as work:
        root = Path(work).resolve()
        cache = root / "cache"
        environment = dict(os.environ, TMPDIR=str(root), MODELC_THREADS="2", VECLIB_MAXIMUM_THREADS="1",
                           MODELC_MOE_ROWS="1", MODELC_MOE_REFIT="0", MODELC_TILED_CHOLESKY="0")
        environment.pop("MODELC_MOE_CALIBRATION_BOOST", None)

        def lower(name, *, cached=True, extra=(), env=environment):
            output = root / name
            output.mkdir()
            return subprocess.run([compiler, "lower", model, bits, "-o", output, "--cache", cache, "--memory", ".5",
                                   "--cache-only", "on" if cached else "off", *extra],
                                  env=env, text=True, capture_output=True, timeout=180), output

        def fails(name, text, **kwargs):
            result, output = lower(name, **kwargs)
            assert result.returncode and text in result.stderr, result.stderr
            assert not list(output.iterdir()), result.stderr

        cache.mkdir()
        fails("missing-matrix", "cache-only: matrix miss")
        assert not list(cache.iterdir())
        if looped:
            fails("missing-sensitivity", "cache-only: missing or incompatible sensitivity",
                  env=dict(environment, MODELC_MOE_REFIT="1"), extra=("--sensitivity", root / "absent.json"))

        cold, a = lower("cold", cached=False)
        assert cold.returncode == 0, cold.stderr
        states = {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in cache.iterdir()}
        warm, b = lower("warm")
        assert warm.returncode == 0, warm.stderr
        word = "word" if tied else "head"
        assert f"{word} from the cache" in warm.stderr and ("embedding from the cache" in warm.stderr) != tied, warm.stderr
        skipped = re.search(r"cache-only: skipped (\d+) bytes of calibration carry", warm.stderr)
        assert skipped and int(skipped[1]) > 0, warm.stderr
        assert states == {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in cache.iterdir()}
        names = {path.name for path in a.iterdir()}
        assert names == {path.name for path in b.iterdir()} and {"schedule.h", "forward.h", "weights.bin"} <= names
        for name in names:
            assert digest(a / name) == digest(b / name), name

        segments = list(cache.glob("*.segment"))
        segment = segments[0]
        with segment.open("ab") as stream:
            stream.write(b"x")
        fails("trailing-record", "trailing bytes or a read error")
        with segment.open("r+b") as stream:
            stream.truncate(states[segment.name][0])
            stream.seek(-1, os.SEEK_END)
            final = stream.read(1)
            stream.truncate(states[segment.name][0] - 1)
        fails("short-carry", "truncated in the calibration carry")
        with segment.open("ab") as stream:
            stream.write(final)
        segment.rename(root / "held.segment")
        fails("missing-segment", "cache-only: segment miss")
        (root / "held.segment").rename(segment)

        if looped:
            path, offset, raw = loop_carry(segments, config)
            n, pre, previous, passes, has_pre = struct.unpack("<5I", raw)
            with path.open("r+b") as stream:
                stream.seek(offset)
                stream.write(struct.pack("<5I", n, pre, previous, passes + 1, has_pre))
            fails("bad-loop-pass", "invalid calibration carry counts")
            with path.open("r+b") as stream:
                stream.seek(offset)
                stream.write(raw)

        entry = next(cache.glob("*.matrix"))
        held = root / "held.matrix"
        entry.rename(held)
        os.mkfifo(entry)
        fails("non-regular", "is not a regular cache file")
        entry.unlink()
        held.rename(entry)
        with entry.open("r+b") as stream:
            stream.write(struct.pack("<Q", 0))
        fails("wrong-header", "wrong byte count for matrix")
    print(f"cache-only lowering: skipped {skipped[1]} carry bytes with identical headers and payloads and strict record validation")


if __name__ == "__main__":
    test(*sys.argv[1:])
