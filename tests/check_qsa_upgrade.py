#!/usr/bin/env python3
"""Exercise the QSA addendum on an already-lowered tiny vendor checkpoint."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.bench_ablation import embedded_payload
from tools.stage_qwen4_index import stage


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def write_json(path, record):
    path.write_text(json.dumps(record, sort_keys=True) + "\n")


def pin(path):
    return f"{sha(path.read_bytes())}:{path}"


def prepare(compiler, checkpoint, layout, output):
    """Use the production staging path while keeping this test tiny."""
    manifest = (layout / "shards.json").read_bytes()
    source = json.loads(manifest)["shards"]
    assert sum((checkpoint / shard).stat().st_size for shard in source) <= 3 << 20
    receipt = output / "receipt.json"
    actual = stage(compiler, layout, sha(manifest), checkpoint, output)
    assert actual == pin(receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("c2si", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("layout", type=Path)
    parser.add_argument("lower", type=Path)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--context", type=int, required=True)
    parser.add_argument("--negative-only", action="store_true", help="reject the malformed receipt before link")
    args = parser.parse_args()
    cli, checkpoint, layout, lower = [p.resolve() for p in (args.c2si, args.checkpoint, args.layout, args.lower)]
    with tempfile.TemporaryDirectory(dir=args.scratch, prefix="qsa-upgrade-") as work:
        work = Path(work).resolve()
        source = prepare(cli, checkpoint, layout, work / "weights")
        bad = source.with_name("bad-offset.json")
        malformed = json.loads(source.read_bytes())
        next(iter(malformed["tensors"].values()))["offset"] += 1
        write_json(bad, malformed)
        original = json.loads((lower / "receipt.json").read_bytes())
        files = original["files"]
        assert sum(file["bytes"] for file in files.values()) <= 3 << 20
        assert original.get("qsa_context", 0) == 0
        env = {k: v for k, v in os.environ.items() if not k.startswith(("MODEL_", "MODELC_", "VECLIB_"))}
        env.update(MODELC_TMPDIR=str(work), MODELC_THREADS="1", VECLIB_MAXIMUM_THREADS="1",
                   MODEL_PREFILL="neon", MODEL_DECODE="cpu", MODEL_THREADS="1",
                   MODEL_KV="0", MODEL_DRAFT="0", MODEL_MEMORY="128M")

        def run(argv, reject=None, input=None, settings=None):
            out = subprocess.run(argv, input=input, capture_output=True, timeout=60, env=env | (settings or {}))
            if reject:
                assert out.returncode == 1 and reject.encode() in out.stderr, (argv, out.returncode, out.stderr)
            else:
                assert not out.returncode, (argv, out.returncode, out.stderr)
            return out.stdout

        def link(output, receipt):
            return [cli, "link-staged", layout, sha((layout / "shards.json").read_bytes()), pin(lower / "receipt.json"),
                    output, "--target", "m4", "--languages", "code", "--qsa-context", str(args.context),
                    "--qsa-weights", pin(receipt)]

        run(link(work / "rejected", bad), reject="wrong QSA extent")
        assert not (work / "rejected").exists() and not list(work.glob("rejected.part.*"))
        if args.negative_only:
            print("QSA upgrade: rejected changed range before link.")
            return
        candidate = work / "candidate"
        retained = pin(lower / "receipt.json")
        ack = json.loads(run(link(candidate, source), settings={"MODELC_METAL_HYBRID": "0"}))
        report_file = candidate / "model.json"
        report = json.loads(report_file.read_bytes())
        assert ack["candidate_report_sha256"] == sha(report_file.read_bytes())
        assert report["qsa"] == dict(context_limit=args.context,
                                      weight_receipt_sha256=sha(source.read_bytes()),
                                      retained_core_sha256=files["weights.bin"]["sha256"],
                                      retained_core_bytes=files["weights.bin"]["bytes"])
        binary = candidate / "model"
        info = json.loads(run([binary, "info"]))
        assert info["context_limit"] == args.context
        assert not info["gpu"] and not info["gpu_hybrid"]
        assert info["metal_plan_version"] == 1 and not info["metal_full_driver"]
        assert info["metal_op_mask"] & 36 == 36 and not info["metal_op_mask"] & 128
        assert info["expert_schedule_available"] is True
        assert info["qsa_available"] is True and info["qsa_default"] is False and info["qsa"] is False
        for flag, enabled in (("0", False), ("1", True)):
            info = json.loads(run([binary, "info"], settings={"MODEL_QSA": flag}))
            assert info["qsa"] is enabled and info["qsa_available"] is True
        run([binary, "info"], reject="MODEL_QSA: expected 0 or 1", settings={"MODEL_QSA": "2"})
        payload = embedded_payload(binary)
        assert payload["bytes"] > files["weights.bin"]["bytes"]
        assert payload["sha256"] == report["sha256"]["payload"]
        for file in ("experts", "ple"):
            assert sha((candidate / f"model.{file}").read_bytes()) == files[f"weights.bin.{file}"]["sha256"]
        for name, ident in files.items():
            assert sha((lower / name).read_bytes()) == ident["sha256"]
        oracle = checkpoint / "indexed-oracle.json"
        if not oracle.exists():
            oracle = checkpoint / "oracle.json"
        ids = json.loads(oracle.read_bytes())["ids"]
        assert 1 < len(ids) <= args.context
        request = (" ".join(map(str, [len(ids), *ids])) + "\n").encode()
        scores = run([binary, "score"], input=request, settings={"MODEL_QSA": "1"}).decode().splitlines()
        assert next(row for row in scores if row.startswith("SCORE ")).split()[2] == str(len(ids) - 1)
        enabled = work / "enabled"
        options = {k: os.environ[k] for k in ("MODELC_METAL_ARCH", "MODELC_METAL") if k in os.environ}
        run(link(enabled, source), settings=options | {"MODELC_METAL_HYBRID": "1"})
        hybrid = enabled / "model"
        compiled = json.loads(run([hybrid, "info"]))
        assert not compiled["gpu"] and compiled["gpu_hybrid"] and compiled["gpu_hybrid_attention"]
        assert compiled["metal_op_mask"] == info["metal_op_mask"]
        assert retained == pin(lower / "receipt.json")
        for name, ident in files.items():
            assert sha((lower / name).read_bytes()) == ident["sha256"]
        assert run([hybrid, "score"], input=request, settings={"MODEL_QSA": "1"}).decode().splitlines() == scores

        def generate(path, **settings):
            data = run([path, "generate", "1"], input=request, settings={"MODEL_QSA": "1", **settings})
            return ([line for line in data.splitlines() if line.startswith(b"TOKEN ")],
                    json.loads(next(line[8:] for line in data.splitlines() if line.startswith(b"METRICS "))))

        control, _ = generate(binary, MODEL_PREFILL="cpu")
        for path, mask in ((binary, "4"), (hybrid, "0"), (hybrid, "4"), (hybrid, "32")):
            tokens, metrics = generate(path, MODEL_PREFILL="hybrid", MODEL_HYBRID_OPS=mask)
            assert control and tokens == control
            if mask == "32":
                assert metrics["metal_op_coverage"]["qk"] > 0 and metrics["metal_executed_mask"] == 32
            elif path == hybrid and mask == "4":
                assert metrics["metal_op_coverage"]["bf16"] > 0 and metrics["metal_executed_mask"] == 4
                assert metrics["metal_executed_backend"] == "hybrid" and not metrics["metal_fallback_reason"]
            else:
                assert metrics["metal_executed_backend"] == "cpu" and not metrics["metal_dispatches"]
        print(f"QSA upgrade: matched original prefix and sidecars, rejected changed range, scored {len(ids) - 1} targets.")
        if info["vocab_size"] == 320 and args.context >= 154:
            from check_forward_lookup import check
            check(binary, work)



if __name__ == "__main__":
    main()
