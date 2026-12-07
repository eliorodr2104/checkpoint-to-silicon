"""Check domain route cache hits and rejection of a mismatched identity on a tiny checkpoint."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def check(compiler, model, corpora, tight_budget=None):
    settings = {k: v for k, v in os.environ.items() if not k.startswith("MODELC_MOE_")}
    settings.update(MODELC_MOE_ROWS="2", MODELC_MOE_REFIT="0")
    budget = int(tight_budget) if tight_budget else 2_000_000_000
    if tight_budget:
        settings["MODELC_MOE_LOW"] = "1"  # the tiny fixture's experts differ in size only when P0 is offered
    invalid = subprocess.run([compiler, "bits", model, "--domain-alloc", "invalid"],
                             text=True, capture_output=True)
    assert invalid.returncode and "--domain-alloc: on or off" in invalid.stderr

    with tempfile.TemporaryDirectory(dir="build", prefix="domain-check-") as directory:
        cache = Path(directory) / "sensitivity"
        routes = cache.with_suffix(".domain-routes")
        base = [compiler, "bits", model, "--corpora", corpora, "--memory", "2", "--sensitivity", cache]

        def bits(*options, cap=budget):
            run = subprocess.run([*base, "--budget", str(cap), *options], env=settings, text=True, capture_output=True)
            assert run.returncode == 0, run.stderr
            return json.loads(run.stdout), run.stderr

        plain, _ = bits()
        disabled, log = bits("--domain-alloc", "off")
        assert plain == disabled and "sensitivity: read from" in log and not routes.exists()
        enabled, log = bits("--domain-alloc", "on")
        assert "profiling domain routes" in log
        assert len(enabled["moe_sensitivity"]["domain_allocation"]["domains"]) == 5
        original = routes.read_bytes()
        assert original[64] == 0 and all(c in b"0123456789abcdef" for c in original[:64])

        warm, log = bits("--domain-alloc", "on")
        assert warm == enabled and "reused domain routes" in log
        plans, log = bits("--domain-alloc", "candidates")
        assert "reused domain routes" in log
        candidates = plans["candidates"]
        assert 1 <= len(candidates) <= 6 and plans["selection"] == "training_proxy"
        assert sorted(domain for c in candidates for domain in c["proposed_for"]) == sorted(
            ["baseline", "en", "it", "code", "math", "reasoning"])
        selected, = (c["plan"] for c in candidates if c["selected"])
        assert selected == enabled
        assert all(c["plan"]["bits"] == selected["bits"] for c in candidates)
        assert len({str(c["plan"]["experts"]) for c in candidates}) == len(candidates)
        # The key is separate from the counts checksum. A matching payload alone cannot qualify as a hit.
        routes.write_bytes((b"1" if original[:1] == b"0" else b"0") + original[1:])
        repaired, log = bits("--domain-alloc", "on")
        assert repaired == enabled and "profiling domain routes" in log and routes.read_bytes() == original
        if tight_budget:
            smaller, log = bits("--domain-alloc", "on", cap=budget - 16_384)
            assert "reused domain routes" in log and smaller["experts"] != enabled["experts"]
    print("domain routing cache: default stays off, valid key reuses counts, mismatched key re-profiles")


if __name__ == "__main__":
    check(*sys.argv[1:])
