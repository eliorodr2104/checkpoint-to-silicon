"""Check the opt-in fast MoE sensitivity (MODELC_MOE_SINGLE_WIDTH, MODELC_MOE_SENS_ROWS) against the full one.

Usage: check_moe_fast.py COMPILER TINY_MOE_DIR CORPORA
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main(compiler, model, corpora):
    with tempfile.TemporaryDirectory(dir="build", prefix="moe-fast-") as directory:
        def bits(name, **env):
            root = Path(directory) / name
            root.mkdir()
            base = {k: v for k, v in os.environ.items() if not k.startswith("MODELC_MOE_")}
            done = subprocess.run([compiler, "bits", model, "--corpora", corpora, "--memory", "2", "--budget", "2000000000",
                                   "--sensitivity", root / "s"], env={**base, "MODELC_MOE_ROWS": "4", **env},
                                  text=True, capture_output=True)
            tables = [p for p in root.glob("s*") if p.name == "s" or p.name.startswith("s.fast-") and p.suffix != ".targets"]
            return done, tables

        def table(name, expected, **env):
            done, tables = bits(name, **env)
            assert done.returncode == 0, done.stderr
            assert [p.name for p in tables] == [expected], tables
            return done.stderr, json.loads(tables[0].read_text())["layers"]

        _, full = table("full", "s")
        # Too few experts for the default sample of 8: everything is measured.
        log, small = table("small", "s.fast-0.1-8-rows0", MODELC_MOE_SINGLE_WIDTH="1")
        assert "too few experts to sample" in log and small == full
        log, fast = table("fast", "s.fast-0.1-4-rows0", MODELC_MOE_SINGLE_WIDTH="1", MODELC_MOE_SINGLE_MIN="4")
        assert "experts at 3 bits only" in log
        estimated = 0
        for a, b in zip(full, fast):
            assert a["uses"] == b["uses"] and a["errors"][3::5] == b["errors"][3::5]
            for x, y in zip(a["errors"] + a.get("pairs", []), b["errors"] + b.get("pairs", [])):
                assert (x is None) == (y is None)
                if x != y:
                    estimated += 1
                    assert abs(y / x - 1) < 0.25, (x, y)
        assert estimated

        log, _ = table("rows", "s.fast-full-0-rows2", MODELC_MOE_SENS_ROWS="2", MODELC_MOE_REFIT="0")
        assert "sensitivity on 10 of 20 calibration rows" in log
        done, tables = bits("refit", MODELC_MOE_SENS_ROWS="2", MODELC_MOE_REFIT="1")
        assert done.returncode and "needs targets of every row" in done.stderr and not tables
    print("check_moe_fast: ok")


if __name__ == "__main__":
    main(*sys.argv[1:])
