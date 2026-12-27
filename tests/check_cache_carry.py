#!/usr/bin/env python3
"""Calibration records that lost their carry or their bytes: `lower --cache` resumes to the payload of a cold run, or stops.

Usage: check_cache_carry.py COMPILER MODEL BITS   (a tiny dense checkpoint; BITS its widths JSON)
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def test(compiler, model, bits):
    widths = json.loads(Path(bits).read_text())
    table = widths.get("bits", widths)
    layers = 1 + max(int(k.split(".")[0]) for k in table if k[0].isdigit())
    with tempfile.TemporaryDirectory(dir="build", prefix="cache-carry-") as work:
        root = Path(work).resolve()
        # The same model with other widths in its last layer: every record but the last still hits.
        for k in table:
            if k.startswith(f"{layers - 1}."):
                table[k] = 5 if table[k] != 5 else 4
        changed = root / "changed.json"
        changed.write_text(json.dumps(widths))

        def lower(cache=None, carry=None, widths=bits, extra=()):
            out = Path(tempfile.mkdtemp(dir=root))
            env = {k: v for k, v in os.environ.items() if not k.startswith("MODELC_CACHE")}
            env.update(TMPDIR=str(root), MODELC_MOE_ROWS="1", MODELC_MOE_REFIT="0")
            if carry:
                env["MODELC_CACHE_CARRY"] = carry
            p = subprocess.run([compiler, "lower", model, widths, "-o", out, "--memory", "1", "--reconstruct", "off",
                                *(("--cache", cache) if cache else ()), *extra],
                               env=env, text=True, capture_output=True, timeout=300)
            payload = hashlib.sha256((out / "weights.bin").read_bytes()).hexdigest() if p.returncode == 0 else None
            shutil.rmtree(out)
            return p, payload

        def copy(cache, name):  # cloned, with the extended attributes (the checksums)
            subprocess.run(["cp", "-Rpc", cache, root / name], check=True)
            return root / name

        want, other = lower()[1], lower(widths=changed)[1]
        assert want and other and want != other
        full, last = root / "full", root / "last"
        for cache, carry in ((full, "all"), (last, "last")):
            p, got = lower(cache, carry)
            assert got == want, p.stderr
        order = [f.name for f in sorted(  # as they were written: cutting a carry changes the times in `last` only
            full.glob("*.segment"), key=lambda f: f.stat().st_mtime_ns)]
        sizes = [(last / n).stat().st_size for n in order]
        assert len(order) == layers and sizes[-1] > max(sizes[:-1]), f"more than one record keeps a carry: {sizes}"

        # A cache of either kind resumes under either setting, with nothing calibrated again.
        for cache in (full, last):
            for carry in ("all", "last"):
                p, got = lower(copy(cache, f"warm-{cache.name}-{carry}"), carry)
                assert got == want, p.stderr
                assert p.stderr.count("from the cache") >= layers, p.stderr

        # A miss needs the state after the last hit. Dropped: stop (B1: the dense path went on from the embedding's).
        for carry in ("all", "last"):
            p, got = lower(copy(last, f"changed-{carry}"), carry, changed)
            assert got is None and "carry was dropped" in p.stderr, f"resumed without a carry: {got == other}\n{p.stderr}"
            p, got = lower(copy(full, f"changed-full-{carry}"), carry, changed)
            assert got == other, p.stderr
        gone = copy(last, "gone")
        (gone / order[-1]).unlink()
        p, got = lower(gone, "last")
        assert got is None and "carry was dropped" in p.stderr, p.stderr

        # A damaged record is a miss: said, calibrated again, replaced. Cache-only stops instead.
        def flip(path, at):
            with path.open("r+b") as f:
                f.seek(at, os.SEEK_SET if at >= 0 else os.SEEK_END)
                byte = f.read(1)
                f.seek(-1, os.SEEK_CUR)
                f.write(bytes([byte[0] ^ 1]))

        first = full / order[0]
        damage = {
            "codes": lambda c: flip(c / order[0], (last / order[0]).stat().st_size // 2),
            "carry": lambda c: flip(c / order[1], -1),
            "short": lambda c: os.truncate(c / order[0], first.stat().st_size - 1),
            "empty": lambda c: os.truncate(c / order[-1], 0),
            "long": lambda c: (c / order[0]).open("ab").write(b"x"),
            "matrix": lambda c: flip(next(c.glob("*.matrix")), -1),
        }
        for name, harm in damage.items():
            cache = copy(full, name)
            harm(cache)
            if name != "carry":  # which cache-only never reads
                p, got = lower(cache, extra=("--cache-only", "on"))
                assert got is None and "cache" in p.stderr, f"{name}: {p.stderr}"
            p, got = lower(cache)
            assert got == want and "calibrating again" in p.stderr, f"{name}: {got == want}\n{p.stderr}"
            p, got = lower(cache)
            assert got == want and "calibrating again" not in p.stderr, f"{name}: {p.stderr}"
            shutil.rmtree(cache)
    print(f"calibration cache: {layers} layers resume with and without carries; dropped carries stop, damaged records rerun")


if __name__ == "__main__":
    test(*sys.argv[1:])
