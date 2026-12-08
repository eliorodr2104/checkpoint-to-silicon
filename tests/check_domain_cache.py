"""Check domain route caches, or domain errors with --measured, on a tiny checkpoint."""
import argparse
import hashlib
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


def check_measured(compiler, model, corpora, anchor4, seed, budget, recovery=False, spill_parity=False, prior_compiler=None):
    assert not prior_compiler or recovery, "--prior-compiler requires a recovery test"
    assert not spill_parity or (recovery and not seed), "--spill-parity requires a fresh looped --recovery fixture"
    settings = {k: v for k, v in os.environ.items() if not k.startswith("MODELC_MOE_")}
    settings.update(MODELC_THREADS="2", VECLIB_MAXIMUM_THREADS="1", MODELC_MOE_ROWS="1",
                    MODELC_MOE_REFIT="0", MODELC_MOE_ANCHOR="4" if anchor4 else "0")
    suffix = ".anchor4" if anchor4 else ""
    with tempfile.TemporaryDirectory(dir="build", prefix="domain-errors-check-") as directory:
        cache = Path(directory) / "sensitivity"
        table = cache.with_suffix(suffix)
        sidecar = Path(f"{table}.domain-errors")
        settings["TMPDIR"] = str(cache.parent.resolve())
        if seed:
            previous = Path(f"{seed}{suffix}")
            table.write_bytes(previous.read_bytes())
            sidecar.write_bytes(Path(f"{previous}.domain-errors").read_bytes())

        def invoke(projections=False, require_pooled=False, memory=True, tool=compiler):
            options = ["--projection-candidates", "on"] if projections else []
            if require_pooled:
                options += ["--require-pooled", "on"]
            cap = ["--memory", "1"] if memory else []
            return subprocess.run([tool, "bits", model, "--corpora", corpora, *cap,
                                   "--sensitivity", cache, "--budget", str(budget), "--domain-alloc", "candidates", *options],
                                  env=settings, text=True, capture_output=True)

        def bits(projections=False, require_pooled=False, memory=True):
            result = invoke(projections, require_pooled, memory)
            assert result.returncode == 0, result.stderr
            return result.stdout, result.stderr

        def provenance(report):
            return [c["plan"]["moe_sensitivity"]["domain_allocation"] for c in json.loads(report)["candidates"]]

        if recovery and not seed:
            missing = invoke(True, True)
            assert missing.returncode and "pooled sensitivity table missing or incompatible" in missing.stderr
            assert "measured" not in missing.stderr and not table.exists() and not sidecar.exists()
        report, log = bits(recovery)
        assert ("reused measured domain errors" if seed else "accumulated local errors by domain") in log
        if spill_parity:
            assert "measured over 3 applications" in log, log
        width_stats = provenance(report)
        assert width_stats and all(c["measured_expert_widths"] > 0 for c in width_stats)
        for c in width_stats:
            measured, total = c["measured_expert_widths"], c["total_expert_widths"]
            assert all(d["training_rows"] > 0 and 0 <= d["measured_expert_widths"] <= measured for d in c["domains"].values())
            if anchor4:
                assert measured < total and c["proxy"] == "domain-measured-local-error-with-routing-fallback"
            else:
                assert c["proxy"] == ("domain-measured-local-error" if measured == total
                                      else "domain-measured-local-error-with-routing-fallback")
        pooled, record = table.read_bytes(), sidecar.read_bytes()
        targets = {p.name: p.read_bytes() for p in cache.parent.glob(cache.name + ".targets*")}
        assert len(record) > 130 and record[64] == record[129] == 0
        if not seed:
            warm, log = bits(recovery)
            assert warm == report and "reused measured domain errors" in log
            assert table.read_bytes() == pooled and sidecar.read_bytes() == record
        # A valid checksummed payload under the wrong identity must keep the pooled table and use routing exposure.
        sidecar.write_bytes((b"1" if record[:1] == b"0" else b"0") + record[1:])
        legacy, log = bits()
        assert "sensitivity: read from" in log and "no matching domain error samples" in log
        assert "reused measured domain errors" not in log and "accumulated local errors" not in log
        assert table.read_bytes() == pooled
        assert all(c["measured_expert_widths"] == 0 and c["proxy"] == "routing-frequency-scaled-local-error"
                   and all(d["measured_expert_widths"] == 0 for d in c["domains"].values())
                   for c in provenance(legacy))
        if recovery:
            no_probes = ("KL ", "accumulated local errors by domain", "extracting router targets")
            recovered, log = bits(True, True, memory=not spill_parity)
            assert recovered == report and "recovered and verified measured domain errors" in log
            assert not any(marker in log for marker in no_probes), log
            assert table.read_bytes() == pooled and sidecar.read_bytes() == record
            assert {p.name: p.read_bytes() for p in cache.parent.glob(cache.name + ".targets*")} == targets
            layer_count = len(json.loads(pooled)["layers"])
            layers = sorted(cache.parent.glob(sidecar.name + ".partial-*"), key=lambda p: int(p.name.rsplit("-", 1)[1]))
            assert len(layers) == layer_count and layer_count >= 2
            original_layers = {path: path.read_bytes() for path in layers}
            if prior_compiler:
                sidecar.unlink()
                for path in layers:
                    path.unlink()
                prior = Path(prior_compiler).resolve()
                old = invoke(True, True, tool=prior)
                assert old.returncode == 0 and old.stdout == report, old.stderr
                assert not any(path.exists() for path in layers), "fixture needs a different compiled reference ID"
                sidecar.unlink()
                settings["MODELC_DOMAIN_CACHE_FROM"] = f"{'0' * 64}:{prior}"
                bad = invoke(True, True)
                assert bad.returncode and not sidecar.exists() and not any(path.exists() for path in layers)
                digest = hashlib.sha256(prior.read_bytes()).hexdigest()
                settings["MODELC_DOMAIN_CACHE_FROM"] = f"{digest}:{prior}"
                imported, log = bits(True, True)
                assert imported == report and f"({layer_count} from a pinned producer)" in log, log
                assert sidecar.read_bytes() == record and all(p.read_bytes() == b for p, b in original_layers.items())
                del settings["MODELC_DOMAIN_CACHE_FROM"]
            sidecar.unlink()
            corrupt = bytearray(original_layers[layers[-1]])
            corrupt[130] ^= 1  # route counts stored in the payload
            corrupt[65:129] = hashlib.sha256(corrupt[130:]).hexdigest().encode()
            layers[-1].write_bytes(corrupt)  # valid checksum, invalid against the pooled routes
            remade = 1
            if layer_count >= 3:
                # Another layer's valid payload cannot be transplanted into this file.
                layers[-2].write_bytes(original_layers[layers[0]])
                remade += 1
            resumed, log = bits(True, True)
            assert f"restored {layer_count - remade}/{layer_count} local domain layer checkpoints" in log, log
            assert resumed == report and sidecar.read_bytes() == record and table.read_bytes() == pooled
            assert all(path.read_bytes() == original_layers[path] for path in layers)
            assert not any(marker in log for marker in no_probes), log
            sidecar.unlink()
            restored, log = bits(True, True)
            assert f"restored {layer_count}/{layer_count} local domain layer checkpoints" in log, log
            assert not any("experts: layer " in line and " measured " in line for line in log.splitlines())
            assert restored == report and sidecar.read_bytes() == record
            warm, log = bits(True, True)
            assert warm == report and "reused measured domain errors" in log
            assert "recovering local domain errors" not in log and table.read_bytes() == pooled and sidecar.read_bytes() == record

            changed = json.loads(pooled)
            changed["key"] = ("1" if changed["key"].startswith("0") else "0") + changed["key"][1:]
            table.write_text(json.dumps(changed))
            different = table.read_bytes()
            denied = invoke(True, True)
            assert denied.returncode and "pooled sensitivity table missing or incompatible" in denied.stderr
            assert not any(marker in denied.stderr for marker in no_probes)
            assert "recovering local domain errors" not in denied.stderr
            assert table.read_bytes() == different and sidecar.read_bytes() == record
            changed = json.loads(pooled)
            changed["layers"][0]["errors"][0] += 1
            table.write_text(json.dumps(changed))
            different = table.read_bytes()
            sidecar.unlink()
            rejected, log = bits(True, True)
            assert "recovered samples disagree with pooled errors or route counts" in log
            assert f"restored 0/{layer_count} local domain layer checkpoints" in log
            assert not any(marker in log for marker in no_probes), log
            assert table.read_bytes() == different and not sidecar.exists()
            assert {p.name: p.read_bytes() for p in cache.parent.glob(cache.name + ".targets*")} == targets
            assert all(c["measured_expert_widths"] == 0 for c in provenance(rejected))
    print("domain errors cache: measured widths, warm identity, and routing fallback on an identity mismatch")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--measured"]:
        parser = argparse.ArgumentParser(description=__doc__)
        for name in ("compiler", "model", "corpora"):
            parser.add_argument(name)
        parser.add_argument("--budget", type=int, default=2_000_000_000, help="byte budget for the test checkpoint")
        parser.add_argument("--anchor4", action="store_true", help="use a looped tiny fixture with interpolated widths")
        parser.add_argument("--seed", help="reuse a sensitivity basename from the same compiler and calibration settings")
        parser.add_argument("--recovery", action="store_true", help="verify projection candidates' opt-in domain-error recovery")
        parser.add_argument("--prior-compiler", help="check importing partial records from a different reference build")
        parser.add_argument("--spill-parity", action="store_true", help="compare capped and uncapped recovery on a looped tiny fixture")
        check_measured(**vars(parser.parse_args(sys.argv[2:])))
    else:
        check(*sys.argv[1:])
