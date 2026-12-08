#!/usr/bin/env python3
"""Bind a dedicated route capture and a separate timed NEON bench to one retained plan and request."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile

from bench_ablation import embedded_payload, file_identity, stamp
from pareto import digest, json_object

VERSION = "native-expert-cost-v1"
TRACE_SIZE = 4 << 20
FRAME = struct.Struct("<IIII")
END_PREFILL = (2**32 - 1, 0, 0, 0)


def read_json(path):
    return json.loads(path.read_text(), object_pairs_hook=json_object)


def read_capture(path):
    with path.open("rb") as file:
        limit = 2 * TRACE_SIZE + (64 << 10)  # hex trace plus the benchmark and identity record
        data = file.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"{path}: native capture file exceeds its limit")
    return json.loads(data, object_pairs_hook=json_object)


def identity(root, plan):
    schedule = root / plan["schedule"]
    weights = root / plan["weights"] if "weights" in plan else schedule.with_name("weights.bin")
    experts = weights.with_name(weights.name + ".experts")
    binary = root / plan["binary"]
    report = read_json(root / plan["report"])["sha256"]
    paths = dict(binary=binary, weights=weights, experts=experts, schedule=schedule, forward=schedule.with_name("forward.h"))
    before = observe_payload(paths)
    found = {name: file_identity(path)["sha256"] for name, path in paths.items()}
    for name, key in (("binary", "binary"), ("weights", "payload"), ("experts", "experts")):
        if key in report and found[name] != digest(report[key], key):
            raise ValueError(f"{name} differs from the compile report")
    if found["weights"] != embedded_payload(binary)["sha256"]:
        raise ValueError("the executable does not contain the retained core payload")
    if observe_payload(paths) != before:
        raise ValueError("retained artifact changed during identity checks")
    return paths, found, before


def request_digest(ids):
    words = [int(value) for value in ids.split()[1:]]
    return hashlib.sha256(struct.pack(f"<{len(words)}I", *words)).digest()


def read_routes(raw, ids, layout, prompt):
    count = int(ids.split(maxsplit=1)[0])
    signature = b"C2ROUTE1" + struct.pack("<II", count, prompt) + request_digest(ids)
    if len(raw) > TRACE_SIZE or not raw.startswith(signature) or not 0 < prompt < count <= 512:
        raise ValueError("native route capture has wrong row identity or geometry")
    at = len(signature)

    def header():
        nonlocal at
        if at + FRAME.size > len(raw):
            raise ValueError("truncated route capture")
        fields = FRAME.unpack_from(raw, at)
        at += FRAME.size
        return fields

    def choices(tokens):
        nonlocal at
        rows = []
        end = at + tokens * layout.top_k
        if end > len(raw):
            raise ValueError("truncated expert choices")
        for i in range(at, end, layout.top_k):
            choice = raw[i:i + layout.top_k]
            if len(set(choice)) != layout.top_k or max(choice) >= layout.experts:
                raise ValueError("invalid native top-k")
            rows.append(choice)
        at = end
        return rows

    visits, output = [], []
    for layer in layout.visits:
        plan, got, tokens, k = header()
        if got != layer or tokens != prompt or k != layout.top_k or (visits and plan <= visits[-1]):
            raise ValueError("native route capture needs one effective prefill block and the retained visit order")
        visits.append(plan)
        output.append(choices(prompt))
    if header() != END_PREFILL:
        raise ValueError("native route capture needs exactly one effective prefill block")
    for _ in range(count - prompt):
        for slot, layer in enumerate(layout.visits):
            if header() != (visits[slot], layer, 1, layout.top_k):
                raise ValueError("native decode routes disagree with the retained visit order")
            output[slot].extend(choices(1))
    if at != len(raw):
        raise ValueError("unexpected trailing native routes")
    return output


def decode_capture(value, ids, layout, prompt, scope, hashes, workload):
    if (value["version"] != VERSION or value["scope"] != scope or value["artifact_sha256"] != hashes or
            value["request_sha256"] != request_digest(ids).hex() or value["threads"] != workload["threads"]):
        raise ValueError("native route capture does not match the plan, split, or request")
    source = value["trace"]
    if len(source) > 2 * TRACE_SIZE:
        raise ValueError("native route capture exceeds its limit")
    raw = bytes.fromhex(source)
    if hashlib.sha256(raw).hexdigest() != value["trace_sha256"]:
        raise ValueError("native route trace checksum differs from its capture")
    return read_routes(raw, ids, layout, prompt), value["benchmark"]


def metrics(data):
    lines = [line[8:] for line in data.splitlines() if line.startswith("METRICS ")]
    if len(lines) != 1:
        raise ValueError("expected one native METRICS record")
    return json.loads(lines[0], object_pairs_hook=json_object)


def observe_payload(paths):
    return {name: stamp(path) for name, path in paths.items()}


def collect(study_path, plan_id, split, language, row, output, memory, budget):
    # Import here because expert_cost imports the capture validator for offline replay.
    from expert_cost import request
    from simulate_tiers import MixedSchedule

    root = study_path.parent
    config = read_json(study_path)
    item, = (plan for plan in config["plans"] if plan["id"] == plan_id)
    workload = config["workload"]
    if (workload["backend"], workload["prefetch"], workload["decay"], workload["skip"]) != ("neon", 0, 0, 0):
        raise ValueError("native capture requires the NEON LRU workload with prefetch and skip disabled")
    if not 0 < budget <= memory or memory % 1024:
        raise ValueError("supply a positive expert cap and a total cap in whole KiB")
    ids = (request(study_path, split, language, row) + "\n").encode("ascii")
    prompt = workload["prompt_tokens"]
    paths, hashes, version = identity(root, item)
    if output.exists():
        raise ValueError(f"capture path already exists: {output}")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("MODEL_", "MODELC_", "QWEN_"))}
    env.update(MODEL_PREFILL="neon", MODEL_DECODE="cpu", MODEL_KV="0", MODEL_PREFETCH="0", MODEL_DECAY="0",
               MODEL_SKIP="0", MODEL_THREADS=str(workload["threads"]), MODEL_MEMORY=f"{memory // 1024}K",
               MODEL_BUDGET=str(budget), MODEL_EXPERT_FILE=str(paths["experts"].resolve()))
    command = [str(paths["binary"].resolve()), "bench", str(prompt)]
    layout = MixedSchedule(paths["schedule"])
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        trace = Path(temp).resolve() / "choices"
        completed = subprocess.run(command, input=ids, stdout=subprocess.PIPE,
                                   env=dict(env, MODEL_BENCH_ROUTES=str(trace)), check=True)
        instrumented = metrics(completed.stdout.decode())
        if not instrumented.get("experimental_route_trace"):
            raise ValueError("executable did not enable the dedicated route capture")
        with trace.open("rb") as f:
            raw = f.read(TRACE_SIZE + 1)
        read_routes(raw, ids, layout, prompt)
        if observe_payload(paths) != version:
            raise ValueError("retained artifact changed during route capture")
        completed = subprocess.run(command, input=ids, stdout=subprocess.PIPE, env=env, check=True)
        timed = metrics(completed.stdout.decode())
        if timed.get("experimental_route_trace") or observe_payload(paths) != version:
            raise ValueError("timed bench was instrumented or the retained artifact changed")
        controls = ("prompt_tokens", "reused_tokens", "decode_steps", "accepted_drafts", "weights_bytes",
                    "expert_budget_bytes", "expert_prefix_bytes", "expert_slots", "expert_slots_active", "memory_budget_bytes")
        traffic = ("hits", "slot_hits", "misses", "rounds", "read_bytes", "prefetches", "skipped")
        if (any(timed[k] != instrumented[k] for k in controls) or
                any(timed[phase][k] != instrumented[phase][k] for phase in ("prefill_experts", "decode_experts") for k in traffic)):
            raise ValueError("instrumented and timed executions saw different expert cache conditions")
        report = {"version": VERSION, "scope": dict(plan=plan_id, split=split, language=language, row=row),
                  "artifact_sha256": hashes, "request_sha256": request_digest(ids).hex(), "threads": workload["threads"],
                  "trace": raw.hex(), "trace_sha256": hashlib.sha256(raw).hexdigest(), "benchmark": timed}
        pending = Path(temp) / "capture.json"
        with pending.open("w") as f:
            json.dump(report, f, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.link(pending, output)  # publish only the complete capture and never overwrite an existing one


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("plan")
    parser.add_argument("split", choices=("train", "valid"))
    parser.add_argument("language")
    parser.add_argument("row", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--memory", type=int, required=True, help="total runtime byte cap")
    parser.add_argument("--experts", type=int, required=True, help="expert budget in bytes")
    args = parser.parse_args()
    try:
        collect(args.study, args.plan, args.split, args.language, args.row, args.output, args.memory, args.experts)
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"expert_trace: {error}\n")


if __name__ == "__main__":
    main()
