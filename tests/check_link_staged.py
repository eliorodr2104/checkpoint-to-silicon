#!/usr/bin/env python3
"""Check the staged distribution, saved tokenizer and optional real detached tiny gate."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import time


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(command, *, cwd, statuses=(0,), env=None):
    call = subprocess.run(command, cwd=cwd, capture_output=True, timeout=180, env=env)
    assert call.returncode in statuses, (command, call.returncode, call.stderr.decode(errors="replace"))
    return call.stdout


def copy_fixture(source, output):
    total = sum(path.stat().st_size for path in source.rglob("*") if path.is_file())
    assert total < (8 << 20), f"this check requires a tiny fixture, found {total} source bytes"
    shutil.copytree(source, output, symlinks=True)


def gate_run(command, work, env):
    call = subprocess.run(command, cwd=work, capture_output=True, timeout=180, env=env)
    assert call.returncode in (0, 2), call.stderr.decode(errors="replace")
    return call.returncode, json.loads(call.stdout)


def export_fixture_teacher(builder, checkpoint, domains, language_option, binary, work, env, timings):
    # Deterministic rows of ordinary fixture byte IDs, independent of calibration and search.
    vocabulary = json.loads((checkpoint / "tokenizer.json").read_bytes())["model"]["vocab"]
    alphabet = [vocabulary[c] for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"]
    rng = random.Random(90407)
    rows = work / "gate-rows"
    rows.mkdir()
    for domain in domains:
        with (rows / f"{domain}.ids").open("w") as out:
            for _ in range(64):
                out.write("512 " + " ".join(str(rng.choice(alphabet)) for _ in range(512)) + "\n")
    teacher = work / "teacher.bin"
    options = ["--gate-rows", rows, "--languages", language_option, "--memory", "1"]
    started = time.monotonic()
    exported = json.loads(run([builder, "gate-teacher", checkpoint, teacher, *options], cwd=work, env=env))
    timings["teacher_export"] = time.monotonic() - started
    teacher_sha = digest(teacher)
    assert exported["teacher_sha256"] == teacher_sha and exported["teacher_rows_scored_per_language"] == 64
    started = time.monotonic()
    normal = gate_run([builder, "gate", checkpoint, binary, *options], work, env)
    timings["ordinary_gate"] = time.monotonic() - started
    return f"{teacher_sha}:{teacher}", normal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("c2si", type=Path)
    parser.add_argument("layout", type=Path)
    parser.add_argument("lower", type=Path)
    parser.add_argument("--public", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--scratch", type=Path, default=Path("build"))
    teacher = parser.add_mutually_exclusive_group()
    teacher.add_argument("--teacher", help="optional SHA256:/absolute/path to a sealed tiny teacher")
    teacher.add_argument("--source", type=Path, help="copy a context-512 tiny checkpoint, export its teacher and compare both gates")
    parser.add_argument("--teacher-builder", type=Path, help="builder shared by the teacher and both gate runs")
    parser.add_argument("--languages", default="en,it,code,math,reasoning")
    args = parser.parse_args()
    cli, public = args.c2si.resolve(), args.public.resolve()
    timings = {}
    sys.path.insert(0, str(public))
    from tools.bench_ablation import embedded_payload
    with tempfile.TemporaryDirectory(dir=args.scratch, prefix="link-staged.") as work:
        work = Path(work).resolve()
        source, lowered, candidate = work / "layout", work / "lower", work / "candidate"
        copy_fixture(args.layout, source)
        copy_fixture(args.lower, lowered)
        builder = args.teacher_builder.resolve() if args.teacher_builder else cli
        env = {k: v for k, v in os.environ.items() if not k.startswith(("MODEL_", "MODELC_", "QWEN_", "VECLIB_"))}
        env.update(MODELC_METAL_HYBRID="0", MODELC_TMPDIR=str(work), MODELC_THREADS="1",
                   VECLIB_MAXIMUM_THREADS="1", MODEL_THREADS="1", MODEL_DRAFT="0", MODEL_REUSE="0",
                   MODEL_PREFILL="neon", MODEL_DECODE="cpu", MODEL_KV="0")
        help_text = run([cli, "--help"], cwd=work, env=env)
        assert b"link-staged MODEL_LAYOUT" in help_text and b"--resume STATE_DIR" in help_text
        manifest = digest(source / "shards.json")
        sealed = lowered / "receipt.json"
        lower_pin = digest(sealed)
        metadata = json.loads(sealed.read_bytes())
        argv = [cli, "link-staged", source, manifest, f"{lower_pin}:{sealed}"]
        head = lowered / "schedule.h"
        assert not head.is_symlink(), "the tiny schedule must be a regular file before the corruption probe"
        header = head.read_bytes()
        head.write_bytes(bytes([header[0] ^ 1]) + header[1:])
        rejected = subprocess.run([*argv, candidate], cwd=work, capture_output=True, timeout=5, env=env)
        assert rejected.returncode == 1 and not candidate.exists()
        assert b"differs from its pinned digest" in rejected.stderr
        assert not list(work.glob("candidate.part.*"))
        head.write_bytes(header)
        started = time.monotonic()
        ack = json.loads(run([*argv, candidate, "--languages", args.languages], cwd=work, env=env))
        timings["link_package"] = time.monotonic() - started
        binary, report = candidate / "model", candidate / "model.json"
        assert ack["candidate_report_sha256"] == digest(report)
        info = json.loads(run([binary, "info"], cwd=work, env=env))
        record = json.loads(report.read_bytes())
        sha = record["sha256"]
        assert record["source_manifest_sha256"] == manifest and record["lower_receipt_sha256"] == lower_pin
        assert record["verification"]["mode"] == "artifact-binding" and record["search_cohort"]["ids_sha256"] is None
        assert record["gate_binding"]["context_limit"] == info["context_limit"]
        assert record["search_cohort"]["readout_mask_sha256"] == info["readout_mask_sha256"]
        assert sha["binary"] == digest(binary)
        assert sha["payload"] == metadata["files"]["weights.bin"]["sha256"] == embedded_payload(binary)["sha256"]
        assert sha["experts"] == metadata["files"]["weights.bin.experts"]["sha256"] == digest(candidate / "model.experts")
        if "weights.bin.ple" in metadata["files"]:
            assert sha["ple"] == metadata["files"]["weights.bin.ple"]["sha256"] == digest(candidate / "model.ple")
        assert sha["config.json"] == digest(source / "config.json") == digest(candidate / "model.config.json")
        for name in ("generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
            if name in sha:
                assert sha[name] == digest(candidate / f"model.{name}")
                if (source / name).is_file() and (name == "generation_config.json" or "tokenizer" not in record):
                    assert sha[name] == digest(source / name)
        assert sha["checkpoint_index"] == digest(source / "model.safetensors.index.json")
        listed = json.loads((source / "model.safetensors.index.json").read_bytes())["weight_map"]
        shard_names = dict.fromkeys(listed.values())
        pinned = json.loads((source / "shards.json").read_bytes())["shards"]
        assert sha["checkpoint"] == [pinned[name]["source_sha256"] for name in shard_names]
        assert not (candidate / "inputs").exists()
        teacher_pin, normal = args.teacher, None
        if args.source:
            checkpoint = work / "checkpoint"
            copy_fixture(args.source, checkpoint)
            teacher_pin, normal = export_fixture_teacher(builder, checkpoint, record["languages"],
                                                         args.languages, binary, work, env, timings)
            shutil.rmtree(checkpoint)
        # Chat and detached gate run without the test checkpoint, layout or lowering directory.
        shutil.rmtree(source)
        shutil.rmtree(lowered)
        moved = work / "moved"
        candidate.rename(moved)
        binary, report = moved / "model", moved / "model.json"
        chat = [sys.executable, "-B", public / "frontend/chat/run.py", "--binary", binary,
                "--raw", "--greedy", "--prompt", "test", "--max-tokens", "8"]
        started = time.monotonic()
        answer = run(chat, cwd=work, env=env)
        timings["standalone_chat"] = time.monotonic() - started
        visible = answer.decode().strip()
        assert any(c.isprintable() and not c.isspace() and c != "\ufffd" for c in visible), (
            "the standalone package emitted no visible text")
        result = {"visible_text": visible, "visible_text_sha256": hashlib.sha256(answer).hexdigest(),
                  "candidate_report_sha256": digest(report), "core_sha256": sha["payload"],
                  "standalone_gate_tested": bool(teacher_pin), "stage_seconds": timings,
                  "package_bytes": {file.name: file.stat().st_size for file in sorted(moved.iterdir())}}
        if teacher_pin:
            started = time.monotonic()
            status, detached = gate_run([builder, "gate", "--teacher", teacher_pin, binary,
                                         "--candidate-report", f"{digest(report)}:{report}", "--memory", "1"], work, env)
            timings["detached_gate"] = time.monotonic() - started
            expect = {"candidate_report_sha256": digest(report), "teacher_sha256": teacher_pin.split(":", 1)[0]}
            assert detached.pop("gate_provenance") == expect
            detached.pop("gate_teacher")
            for side, count in (("prefill", 64), ("decode", 16)):
                panel = detached["gate"][side]
                assert panel["rows"] == count and all(panel[domain]["tokens"] == count * 511 for domain in record["languages"])
            result.update(expect, native_gate_status=status,
                          gate_cohort_sha256=detached["gate_input_ids_sha256"], gate_counts=detached["gate"])
            if normal:
                previous_status, metrics = normal
                metrics.pop("gate_teacher")
                assert previous_status == status and metrics == detached
                result["ordinary_detached_agree"] = True
        print(json.dumps(result))


if __name__ == "__main__":
    main()
