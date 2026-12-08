#!/usr/bin/env python3
"""Verify cache-only lowering on an existing tiny checkpoint."""

import hashlib
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def test(compiler, model, bits):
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
        fails("missing-sensitivity", "cache-only: missing or incompatible sensitivity",
              env=dict(environment, MODELC_MOE_REFIT="1"), extra=("--sensitivity", root / "absent.json"))

        cold, a = lower("cold", cached=False)
        assert cold.returncode == 0, cold.stderr
        states = {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in cache.iterdir()}
        warm, b = lower("warm")
        assert warm.returncode == 0, warm.stderr
        assert "head from the cache" in warm.stderr and "embedding from the cache" in warm.stderr, warm.stderr
        assert states == {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in cache.iterdir()}
        for name in ("schedule.h", "forward.h", "weights.bin", "weights.bin.experts"):
            assert digest(a / name) == digest(b / name), name

        segment = next(cache.glob("*.segment"))
        with segment.open("ab") as stream:
            stream.write(b"x")
        fails("trailing-record", "trailing bytes or a read error")
        with segment.open("r+b") as stream:
            stream.truncate(states[segment.name][0])
        segment.rename(root / "held.segment")
        fails("missing-segment", "cache-only: segment miss")
        (root / "held.segment").rename(segment)

        entry = next(cache.glob("*.matrix"))
        with entry.open("r+b") as stream:
            stream.write(struct.pack("<Q", 0))
        fails("wrong-header", "wrong byte count for matrix")
    print("cache-only lowering: identical headers and payloads, with strict misses and record validation")


if __name__ == "__main__":
    test(*sys.argv[1:])
