"""Check that `bits` resumes an interrupted MoE sensitivity measurement and gives the bytes of an uninterrupted run.

Usage: check_bits_resume.py COMPILER TINY_MOE_DIR CORPORA
"""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

STOP = "MODELC_TEST_STOP_AFTER_LAYER"
BUDGET = "2000000000"


def run(compiler, model, corpora, cache, extra, env_changes, stop=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("MODELC_MOE_") and k != STOP}
    env.update(MODELC_MOE_ROWS="2", MODELC_THREADS="2", VECLIB_MAXIMUM_THREADS="1")
    env.update(env_changes)
    if stop is not None:
        env[STOP] = str(stop)
    result = subprocess.run([compiler, "bits", model, "--corpora", corpora, "--memory", "2", "--sensitivity", cache,
                             "--budget", BUDGET, *extra], env=env, text=True, capture_output=True)
    return result


def outputs(cache):
    """The files a finished run leaves by the cache, by name; a temporary file or a leftover partial would show here."""
    cache = Path(cache)
    files = {p.name: p.read_bytes() for p in cache.parent.iterdir() if p.is_file()}
    allowed = {cache.name, *(f"{cache.name}.{suffix}" for suffix in ("targets", "domain-errors", "domain-routes"))}
    assert set(files) <= allowed, sorted(files)
    return files


def check(compiler, model, corpora):
    with tempfile.TemporaryDirectory(dir="build", prefix="bits-resume-") as directory:
        root = Path(directory)

        def fresh(name, extra=(), **env):
            cache = root / name / "s"
            cache.parent.mkdir()
            done = run(compiler, model, corpora, cache, extra, env)
            assert done.returncode == 0, done.stderr
            assert not (root / name / "s.partial").exists()
            return done, outputs(cache)

        def interrupted(name, layer, extra=(), **env):
            cache = root / name / "s"
            cache.parent.mkdir()
            stopped = run(compiler, model, corpora, cache, extra, env, stop=layer)
            assert stopped.returncode == 75, stopped.stderr
            assert not cache.exists() and (root / name / "s.partial").is_dir()
            return cache

        def resume(cache, extra=(), **env):
            done = run(compiler, model, corpora, cache, extra, env)
            assert done.returncode == 0, done.stderr
            assert not Path(f"{cache}.partial").exists(), "the partial results stay after the final cache"
            return done

        for extra in ((), ("--domain-alloc", "on")):
            tag = "domains" if extra else "pooled"
            reference, expected = fresh(f"{tag}-whole", extra)
            layers = sum(1 for line in reference.stderr.splitlines() if line.startswith("experts: layer ")
                         and " measured " in line)
            assert layers >= 2 and "ETA" in reference.stderr and "reference pass done" in reference.stderr
            assert f"{layers}/{layers} layers" in reference.stderr

            # Stopped after each layer in turn: restored layers are not measured, the bytes are the same.
            full = not extra  # the domain tables ride the same records; one stop and one damaged record cover them
            for stop in range(layers if full else 1):
                name = f"{tag}-stop{stop}"
                cache = interrupted(name, stop, extra)
                part = Path(f"{cache}.partial")
                assert (part / "teacher-0").is_file() and len(list(part.glob("layer-*"))) == stop + 1
                done = resume(cache, extra)
                log = done.stderr
                assert f"{stop + 1}/{layers} layers restored" in log and "reference pass restored" in log, log
                assert sum(" replayed " in line for line in log.splitlines()) == stop + 1
                assert sum(" measured " in line and line.startswith("experts: layer ") for line in log.splitlines()) == layers - stop - 1
                assert done.stdout == reference.stdout and outputs(cache) == expected

            # A changed knob binds a different partial: nothing is restored, nothing mixed. A setting that is not in the
            # table key (MODELC_MOE_LOW) must reject it too. Offering pruned experts measures them on every layer: a
            # table without them is measured again for it, and gives the bytes of a run that asked from the start.
            if full:
                cache = interrupted(f"{tag}-low", 0, extra)
                done = resume(cache, extra, MODELC_MOE_LOW="1")
                assert f"0/{layers} layers restored" in done.stderr and "reference pass restored" not in done.stderr
                low = outputs(cache)
                assert low["s"] != expected["s"]
                whole = root / f"{tag}-whole" / "s"
                again = run(compiler, model, corpora, whole, (), dict(MODELC_MOE_LOW="1"))
                assert again.returncode == 0 and "sensitivity: read from" not in again.stderr, again.stderr
                assert outputs(whole)["s"] == low["s"]
                cache = interrupted(f"{tag}-weight", 0, extra)
                done = resume(cache, extra, MODELC_MOE_WEIGHTING="2")
                _, other = fresh(f"{tag}-weight-whole", extra, MODELC_MOE_WEIGHTING="2")
                assert f"0/{layers} layers restored" in done.stderr and outputs(cache) == other and other["s"] != expected["s"]

            # Damaged files: a flipped byte in a record or in its kept codes sends that layer back to measurement.
            for target in ("layer-1", "codes-0.w3") if full else ("layer-1",):
                cache = interrupted(f"{tag}-bad-{target}", layers - 1, extra)
                path = Path(f"{cache}.partial") / target
                data = bytearray(path.read_bytes())
                data[len(data) // 2] ^= 1
                path.write_bytes(data)
                done = resume(cache, extra)
                assert f"{layers - 1}/{layers} layers restored" in done.stderr, done.stderr
                assert sum(" measured " in line and line.startswith("experts: layer ") for line in done.stderr.splitlines()) == 1
                assert done.stdout == reference.stdout and outputs(cache) == expected
            if full:  # a truncated record is no record
                cache = interrupted(f"{tag}-short", layers - 1, extra)
                path = Path(f"{cache}.partial") / "layer-0"
                path.write_bytes(path.read_bytes()[:-1])
                done = resume(cache, extra)
                assert f"{layers - 1}/{layers} layers restored" in done.stderr
                assert done.stdout == reference.stdout and outputs(cache) == expected
    print("bits resume: every stop point, a changed setting and damaged files give the uninterrupted run's bytes")


if __name__ == "__main__":
    check(*sys.argv[1:])
