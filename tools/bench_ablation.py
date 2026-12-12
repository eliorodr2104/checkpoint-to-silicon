"""Compare serial native A/B runs with a fixed packed payload and token workload.

A teacher-forced row contains the prompt and its continuation. A greedy row
contains only the prompt and requires --tokens. Each timed request starts a
fresh process. Filesystem caches are left in the host's normal state. Warm-up
and teacher-forced logit checks are recorded outside the timing summary.

With --plan-reports, compare two compiled plans at the same actual weight
size, prompt, continuation, KV format and memory limit. Each plan uses its
own verified sidecar. Logit checks test repeatability within each plan.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import selectors
import signal
import statistics
import struct
import subprocess
import time


HEADER = struct.Struct("<IiiIIIII")
COMMAND = struct.Struct("<II")
SEGMENT = struct.Struct("<II16sQQQQiiII")
SECTION = struct.Struct("<16s16sQQIIIIIIII")
MODEL_SEGMENT = b"__MODEL".ljust(16, b"\0")
WEIGHT_SECTION = b"__weights".ljust(16, b"\0")
VARIANT_SETTINGS = {
    "MODEL_BLOCK_PROGRAM", "MODEL_ADAPTIVE_PLAN", "MODEL_ATTEND_MAIN", "MODEL_CACHE_MESSAGE_SOURCES", "MODEL_DECAY", "MODEL_DECODE", "MODEL_FUSE_MESSAGE", "MODEL_MESSAGE_CHAIN",
    "MODEL_ATTN_HIERARCHY", "MODEL_ATTN_PREFETCH", "MODEL_GENERATED_Q4", "MODEL_GPU_TOKENS",
    "MODEL_EXPERT_SCHEDULER", "MODEL_HYBRID_OPS", "MODEL_POOL_WFET", "MODEL_PREFER", "MODEL_PREFETCH", "MODEL_PREFETCH_HISTORY", "MODEL_PREFETCH_KB",
    "MODEL_PREFILL", "MODEL_SLOTS", "MODEL_SMALL_KB", "MODEL_ELEMENTWISE", "MODEL_SME_BALANCE", "MODEL_SME_CAPPED", "MODEL_SME_CHAIN", "MODEL_SME_DECODE", "MODEL_SME_EXPERT_TOKENS",
    "MODEL_SME_FUSED", "MODEL_SME_HYPER", "MODEL_SME_INT16", "MODEL_SME_INT8_FROM", "MODEL_SME_LUTI", "MODEL_SME_TABLES",
    "MODEL_SME_TOKENS", "MODEL_SME_UNITS", "MODEL_SME_WIDE", "MODEL_SPIN_US", "MODEL_SPLIT_TOKENS",
    "MODEL_THREADS", "MODEL_UNIT_BYTES", "MODEL_REUSE_WORKSPACE",
}


class ParityError(ValueError):
    def __init__(self, message, receipt):
        super().__init__(message)
        self.receipt = receipt


def digest_range(file, size):
    digest = hashlib.sha256()
    while size:
        block = file.read(min(size, 1 << 20))
        if not block:
            raise ValueError(f"{file.name}: truncated while hashing")
        digest.update(block)
        size -= len(block)
    return digest.hexdigest()


def file_identity(path):
    with path.open("rb") as file:
        size = os.fstat(file.fileno()).st_size
        return {"bytes": size, "sha256": digest_range(file, size)}


def stamp(path):
    status = path.stat()
    return status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns, status.st_ctime_ns


def identify(path, read, receipts):
    if receipts is None:
        return read()
    before = stamp(path)
    if path not in receipts:
        identity = read()
        if stamp(path) != before:
            raise ValueError(f"{path}: artifact changed while establishing identity")
        receipts[path] = before, identity
    expected, identity = receipts[path]
    if before != expected:
        raise ValueError(f"{path}: artifact changed during the comparison suite")
    return identity


def embedded_payload(path):
    """Hash the operands of a thin arm64 executable, independent of its instructions."""
    operand = None
    with path.open("rb") as file:
        length = os.fstat(file.fileno()).st_size
        data = file.read(HEADER.size)
        if len(data) != HEADER.size:
            raise ValueError(f"{path}: incomplete Mach-O header")
        magic, cpu, _, kind, count, size, _, _ = HEADER.unpack(data)
        if (magic, cpu, kind) != (0xfeedfacf, 0x0100000c, 2):
            raise ValueError(f"{path}: expected a thin arm64 Mach-O executable")
        end = HEADER.size + size
        if end > length or count > size // COMMAND.size:
            raise ValueError(f"{path}: invalid Mach-O load commands")
        at = HEADER.size
        for _ in range(count):
            file.seek(at)
            if at + COMMAND.size > end:
                raise ValueError(f"{path}: truncated Mach-O load command")
            command, width = COMMAND.unpack(file.read(COMMAND.size))
            if width < COMMAND.size or at + width > end:
                raise ValueError(f"{path}: invalid Mach-O load command size")
            if command == 0x19:  # LC_SEGMENT_64
                file.seek(at)
                if width < SEGMENT.size:
                    raise ValueError(f"{path}: incomplete Mach-O segment")
                _, _, segment, _, _, offset, extent, _, _, sections, _ = SEGMENT.unpack(file.read(SEGMENT.size))
                if SEGMENT.size + sections * SECTION.size > width:
                    raise ValueError(f"{path}: incomplete Mach-O section table")
                if segment == MODEL_SEGMENT:
                    for _ in range(sections):
                        name, parent, _, size, start, *_ = SECTION.unpack(file.read(SECTION.size))
                        if name == WEIGHT_SECTION and parent == segment:
                            if operand or not size or start < max(end, offset) or start + size > min(length, offset + extent):
                                raise ValueError(f"{path}: invalid or repeated __MODEL,__weights section")
                            operand = (start, size)
            at += width
        if at != end or operand is None:
            raise ValueError(f"{path}: missing __MODEL,__weights section or invalid load command table")
        start, size = operand
        file.seek(start)
        return {"bytes": size, "sha256": digest_range(file, size)}


def memory_bytes(text):
    match = re.fullmatch(r"(\d+(?:\.\d+)?)(?:([KkMmGg])(?:i?B)?)?", text)
    if not match:
        raise argparse.ArgumentTypeError("use a positive GiB value or a K, M or G suffix")
    value, unit = match.groups()
    size = float(value) * {"K": 2**10, "M": 2**20, "G": 2**30}[(unit or "G").upper()]
    if not 1 <= size < 2**64:
        raise argparse.ArgumentTypeError("memory limit is outside the runtime's range")
    return int(size)


def setting(text):
    key, _, value = text.partition("=")
    if not re.fullmatch(r"MODEL_[A-Z0-9_]+", key) or not value:
        raise argparse.ArgumentTypeError("expected MODEL_NAME=VALUE")
    return key, value


def launch(command, request, environment, timeout, *, observe=None):
    """Read output as it arrives, and clean up the child even on a timeout."""
    started = time.monotonic()
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, env=environment, start_new_session=True, bufsize=0) as child:
        with selectors.DefaultSelector() as streams:
            os.set_blocking(child.stdin.fileno(), False)
            streams.register(child.stdout, selectors.EVENT_READ)
            streams.register(child.stdin, selectors.EVENT_WRITE)
            pending = memoryview(request)
            assembly = bytearray()
            lines = []
            try:
                sampled = 0.0
                while streams.get_map():
                    now = time.monotonic()
                    left = started + timeout - now
                    if left <= 0:
                        raise subprocess.TimeoutExpired(command, timeout)
                    if observe and now - sampled >= 0.1:
                        observe(child)
                        sampled = now
                    ready = streams.select(min(left, 0.1) if observe else left)
                    for key, event in ready:
                        pipe = key.fileobj
                        if event == selectors.EVENT_WRITE:
                            try:
                                if pending:
                                    pending = pending[os.write(pipe.fileno(), pending):]
                            except BlockingIOError:
                                continue
                            except BrokenPipeError:
                                pending = pending[len(pending):]
                            if not pending:
                                streams.unregister(pipe)
                                pipe.close()
                            continue
                        chunk = os.read(pipe.fileno(), 65536)
                        when = (time.monotonic() - started) * 1000
                        if not chunk:
                            streams.unregister(pipe)
                            if assembly:
                                lines.append((when, assembly.decode(errors="replace")))
                            continue
                        complete = (assembly + chunk).split(b"\n")
                        assembly = complete.pop()
                        lines.extend((when, row.decode(errors="replace")) for row in complete)
                status = child.wait(timeout=max(0, started + timeout - time.monotonic()))
                if status:
                    detail = "\n".join(line for _, line in lines if not line.startswith("TOKEN "))
                    raise ValueError(f"{command[0]} exited {status}: {detail[-2000:]}")
            except BaseException:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                raise
    return lines, (time.monotonic() - started) * 1000


def host_conditions():
    sample = {"load_average": list(os.getloadavg()), "thermal": None, "swap_used_mib": None}
    if platform.system() == "Darwin":
        def read(*command):
            try:
                return subprocess.check_output(command, stderr=subprocess.DEVNULL, text=True, timeout=5)
            except (OSError, subprocess.SubprocessError):
                return ""
        fields = re.findall(r"(CPU_(?:Speed_Limit|Scheduler_Limit|Available_CPUs))\s*=\s*(\d+)", read("pmset", "-g", "therm"))
        match = re.search(r"used\s*=\s*([\d.]+)([KMG])", read("sysctl", "-n", "vm.swapusage"))
        sample["thermal"] = {key: int(value) for key, value in fields} or None
        if match:
            sample["swap_used_mib"] = float(match[1]) * {"K": 1 / 1024, "M": 1, "G": 1024}[match[2]]
    return sample


def plan_hardware():
    if platform.system() == "Darwin":
        try:
            values = subprocess.check_output(("/usr/sbin/sysctl", "-n", "hw.model", "machdep.cpu.brand_string"),
                                             stderr=subprocess.DEVNULL, text=True, timeout=1).strip().splitlines()
        except (OSError, subprocess.SubprocessError):
            return None
        if len(values) == 2 and all(value.strip() for value in values):
            return dict(zip(("model", "cpu"), (value.strip() for value in values)))
    return None


def numbers(rows, name):
    result = rows.get(name)
    if type(result) is not int or result < 0:
        raise ValueError(f"invalid or missing native {name}")
    return result


def milliseconds(rows, name):
    result = rows.get(name)
    if type(result) not in (int, float) or not math.isfinite(result) or result < 0:
        raise ValueError(f"invalid or missing native {name}")
    return result


def one_json(events, prefix, required=True):
    records = [(when, line[len(prefix):]) for when, line in events if line.startswith(prefix)]
    if not records and not required:
        return None, None
    if len(records) != 1:
        raise ValueError(f"expected exactly one {prefix.strip()} line")
    when, body = records[0]
    record = json.loads(body)
    if not isinstance(record, dict):
        raise ValueError(f"{prefix.strip()} must be a JSON object")
    return when, record


def measure(binary, args, settings, request, cap, continuation, core_bytes, checksum=False):
    environment = {key: value for key, value in os.environ.items() if not key.startswith(("MODEL_", "QWEN_"))}
    environment.update(settings)
    teacher = args.mode == "teacher-forced"
    if checksum:
        environment["MODEL_BENCH_VERIFY_CHECK"] = "1"
    command = [binary, "bench" if teacher else "generate", str(args.prompt if teacher else args.tokens)]
    if args.energy_meter and not checksum:
        command = [args.energy_meter, "--json", "--", *command]
    before = host_conditions()
    if args.max_load is not None and before["load_average"][0] > args.max_load:
        raise ValueError("one-minute load exceeds --max-load before the request")
    if getattr(args, "observe", None) is None:
        events, wall_ms = launch(command, request, environment, args.timeout)
    else:
        events, wall_ms = launch(command, request, environment, args.timeout, observe=args.observe)
    after = host_conditions()
    if args.max_load is not None and after["load_average"][0] > args.max_load:
        raise ValueError("one-minute load exceeds --max-load after the request")
    finished, native = one_json(events, "METRICS ")
    if numbers(native, "prompt_tokens") != args.prompt or numbers(native, "reused_tokens") != 0:
        raise ValueError("native runtime did not process the complete fresh prompt")
    if numbers(native, "memory_budget_bytes") != cap:
        raise ValueError("native runtime did not use the requested MODEL_MEMORY limit")
    if numbers(native, "weights_bytes") != core_bytes:
        raise ValueError("native runtime weight count changed during the comparison")
    if settings["MODEL_PREFILL"] == "hybrid" and not numbers(native, "hybrid_metal_commands"):
        raise ValueError("requested hybrid prefill did not submit any Metal commands")
    if numbers(native, "accepted_drafts") or native.get("mtp_proposed"):
        raise ValueError("native runtime drafted tokens during a no-drafts comparison")
    steps = numbers(native, "decode_steps")
    tokens = [(when, line.split(" ", 1)[1]) for when, line in events if line.startswith("TOKEN ")]
    ids = [int(token) for _, token in tokens]
    if teacher and (ids or steps != continuation):
        raise ValueError("teacher-forced decode did not consume the supplied continuation")
    if not teacher and (not ids or len(ids) > args.tokens or steps != len(ids) - 1):
        raise ValueError("greedy token stream disagrees with decode_steps")
    output = {"generated_tokens": len(ids), "token_sha256": None, "bench_checksum": None}
    if ids:
        output["token_sha256"] = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
    if checksum:
        value = native.get("bench_checksum", "")
        if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{16}", value):
            raise ValueError("native bench did not provide its logit checksum")
        output["bench_checksum"] = value
    _, energy = one_json(events, "ENERGY ", required=bool(args.energy_meter and not checksum))
    diagnostics = {}
    if settings.get("MODEL_ATTN_PREFETCH", "0") != "0":
        _, hints = one_json(events, "ATTENTION_PREFETCH ")
        for key in ("steps", "kv_head_pages", "read_hints"):
            if not numbers(hints, key):
                raise ValueError("requested page prefetch issued no read hints on this workload")
        diagnostics["attention_prefetch"] = hints
    if settings.get("MODEL_ATTN_HIERARCHY") == "1":
        _, counters = one_json(events, "ATTENTION_HIERARCHY ")
        if not numbers(counters, "queries") or not numbers(counters, "superpage_bounds_scored"):
            raise ValueError("requested attention hierarchy did not evaluate a superpage")
        for key in ("page_bounds_scored", "page_bounds_pruned", "flat_fallbacks"):
            numbers(counters, key)
        diagnostics["attention_hierarchy"] = counters
    if settings.get("MODEL_SME_CAPPED") == "1" and not native.get("sme_capped_batches", 0):
        raise ValueError("requested softcapped SME kernel processed no expert batches")
    if "MODEL_EXPERT_SCHEDULER" in settings:
        policy = settings["MODEL_EXPERT_SCHEDULER"]
        counts = native.get("expert_scheduler", {})
        if policy not in ("0", "1"):
            raise ValueError("MODEL_EXPERT_SCHEDULER must be 0 or 1")
        if policy == "1" and (not counts or not numbers(counts, "visits") or
                              not (numbers(counts, "considered") or numbers(counts, "denied_busy"))):
            raise ValueError("expert scheduler made no prefetch decisions on this workload")
        if policy == "0" and counts.get("visits", 0):
            raise ValueError("expert scheduler ran in the disabled arm")
        if not steps:
            raise ValueError("expert scheduler comparison needs at least one decode step")
        wait_ms = milliseconds(native.get("decode_experts", {}), "wait_ms")
        diagnostics["expert_wait_ms_per_decode_step"] = wait_ms / steps
    prefill_ms = milliseconds(native, "prefill_ms")
    decode_ms = milliseconds(native, "decode_ms")
    return {
        "output": output, "native": native, "energy": energy, "host_before": before, "host_after": after, **diagnostics,
        "request_wall_ms": finished, "process_wall_ms": wall_ms, "ttft_ms": tokens[0][0] if ids else None,
        "prefill_tokens_per_s": args.prompt * 1000 / prefill_ms if prefill_ms else None,
        "decode_tokens_per_s": steps * 1000 / decode_ms if steps and decode_ms else None,
        "messages": [line for _, line in events if line and not line.startswith(("TOKEN ", "METRICS ", "ENERGY "))],
    }


def describe(values):
    values = sorted(x for x in values if x is not None)
    if not values:
        return None
    return {
        "n": len(values), "min": values[0], "max": values[-1], "median": statistics.median(values),
        "stdev": statistics.stdev(values) if len(values) > 1 else None,
        "p95": values[math.ceil(0.95 * len(values)) - 1], "p99": values[math.ceil(0.99 * len(values)) - 1],
    }


def verify_plan_pair(paths, artifacts, receipts):
    if __package__:
        from .pareto import digest, load_report
    else:
        from pareto import digest, load_report

    cohorts, operand_sizes = [], []
    for (role, artifact), path in zip(artifacts.items(), paths):
        path = path.resolve()
        cohort, entry, report = identify(path, lambda: load_report(path), receipts)
        if cohort is None or report.get("verification", {}).get("native_c_agrees") is not True:
            raise ValueError(f"{path}: an identified search cohort with native/C agreement is required")
        sha = report["sha256"]
        if (digest(sha.get("binary"), "compiled binary") != artifact["binary"]["sha256"]
                or entry["payload_sha256"] != artifact["core"]["sha256"]):
            raise ValueError(f"{path}: report does not match the binary and embedded weights for {role}")
        sidecar = artifact["sidecar"]
        size = artifact["core"]["bytes"]
        if sidecar is not None:
            if digest(sha.get("experts"), "expert payload") != sidecar["sha256"]:
                raise ValueError(f"{path}: report does not match the expert sidecar for {role}")
            size += sidecar["bytes"]
        if entry["weight_bytes"] != size:
            raise ValueError(f"{path}: report byte count does not match the embedded weights and sidecar")
        artifact["compile_report"] = str(path)
        artifact["search_cohort"] = entry["search_cohort"]
        artifact["weight_payload_bytes"] = size
        artifact["distribution_bytes"] = artifact["binary"]["bytes"] + (sidecar["bytes"] if sidecar else 0)
        cohorts.append(cohort)
        operand_sizes.append(size)
    if cohorts[0] != cohorts[1]:
        raise ValueError("the plans have different checkpoint, target or search cohorts")
    if operand_sizes[0] != operand_sizes[1]:
        raise ValueError("plan comparison requires equal actual weight payload bytes")
    return operand_sizes[0]


def verify_plan_attestation(attestation, artifacts):
    # The caller verifies the sealed experiment receipts. Always verify the files opened by this benchmark.
    expected = attestation["artifacts"]
    evidence = attestation["evidence"]
    gates = evidence.get("independent_gate_report_sha256", {}) if isinstance(evidence, dict) else {}
    if (expected.keys() != artifacts.keys() or not isinstance(gates, dict) or set(gates) != {"A", "B"}
            or any(not isinstance(pin, str) or not re.fullmatch(r"[a-f0-9]{64}", pin)
                   for pin in (evidence.get("paired_search_sha256"), *gates.values()))):
        raise ValueError("a plan attestation requires the paired search and independent gate digests for both arms")
    for role, artifact in artifacts.items():
        if artifact["info"].get("ple_file_bytes", 0):
            raise ValueError("an external PLE table requires its own artifact attestation")
        sidecar = artifact["sidecar"]
        experts = {key: sidecar[key] for key in ("bytes", "sha256")} if sidecar is not None else None
        actual = dict(binary=artifact["binary"], core=artifact["core"], experts=experts)
        if actual != expected[role]:
            raise ValueError(f"{role} binary, core or expert sidecar differs from the plan attestation")
        expert_bytes = experts["bytes"] if experts is not None else 0
        artifact["weight_payload_bytes"] = artifact["core"]["bytes"] + expert_bytes
        artifact["distribution_bytes"] = artifact["binary"]["bytes"] + expert_bytes
    a, b = (artifacts[role]["weight_payload_bytes"] for role in ("A", "B"))
    if a != b:
        raise ValueError("plan comparison requires equal actual weight payload bytes")
    return a


def request_ids(path):
    row = list(map(int, path.read_bytes().split()))
    if not row or row[0] != len(row) - 1 or any(i < 0 for i in row[1:]):
        raise ValueError(f"{path}: input must be a single COUNT ID ... row with valid nonnegative IDs")
    return row


def run_ablation(args, *, receipts=None, row=None, plan_attestation=None):
    cap = memory_bytes(args.memory)
    second = memory_bytes(args.candidate_memory) if args.candidate_memory is not None else cap
    if args.candidate_memory is not None and (second == cap or args.change or args.candidate):
        raise ValueError("--candidate-memory must vary only the memory limit on one executable")
    budgets = {"A": cap, "B": second}
    raw_ids = row if row is not None else request_ids(args.input)
    continuation = raw_ids[0] - args.prompt
    teacher = args.mode == "teacher-forced"
    plan_reports = getattr(args, "plan_reports", None)
    if plan_reports and plan_attestation is not None:
        raise ValueError("choose compile reports or a verified plan attestation")
    plan_comparison = bool(plan_reports) or plan_attestation is not None
    if plan_comparison and (not teacher or not args.candidate or args.experts or args.change or args.candidate_memory):
        raise ValueError("plan comparison requires two executables with their own sidecars, teacher-forced input and common controls")
    local_receipts = plan_comparison and receipts is None
    if local_receipts:
        receipts = {}
    if not (continuation > 0 if teacher else continuation == 0):
        raise ValueError("teacher-forced input needs a continuation; greedy input must contain only the prompt")
    request = (" ".join(map(str, raw_ids)) + "\n").encode()
    common = {
        "MODEL_MEMORY": args.memory, "MODEL_THREADS": str(args.threads), "MODEL_KV": str(args.kv),
        "MODEL_PREFILL": "neon", "MODEL_DECODE": "cpu", "MODEL_REUSE": "0", "MODEL_DRAFT": "0",
        "MODEL_BENCH_STEP": "1", "MODEL_SKIP": "0",
    }
    fixed = {"MODEL_MEMORY", "MODEL_THREADS", "MODEL_KV", "MODEL_REUSE", "MODEL_DRAFT", "MODEL_BENCH_STEP", "MODEL_SKIP",
             "MODEL_BENCH_VERIFY_CHECK", "MODEL_EXPERT_FILE", "MODEL_MTP_DIR"}
    for key, value in args.control:
        if key in fixed:
            raise ValueError(f"{key} is controlled by this protocol")
        common[key] = value
    if plan_comparison:
        if common["MODEL_PREFILL"] != "neon" or common["MODEL_DECODE"] != "cpu" or common.get("MODEL_SME_DECODE", "0") != "0":
            raise ValueError("plan comparison requires NEON prefill and decode")
        common["MODEL_SME_DECODE"] = "0"
    candidate = dict(common)
    if args.candidate_memory is not None:
        candidate["MODEL_MEMORY"] = args.candidate_memory
    if args.change:
        key, value = args.change
        if key not in VARIANT_SETTINGS or key not in common or common[key] == value:
            raise ValueError("--change must vary one explicit common control for a supported runtime feature")
        if key == "MODEL_THREADS" and (not re.fullmatch(r"[1-9]\d*", value) or int(value) > 64):
            raise ValueError("MODEL_THREADS must be between 1 and 64")
        candidate[key] = value
    binaries = {"A": args.baseline.resolve(), "B": (args.candidate or args.baseline).resolve()}
    if args.candidate is not None and args.change:
        raise ValueError("compare two executables or change one setting on a single executable")
    envs = {"A": common, "B": candidate}
    artifacts = {}
    clean = {key: value for key, value in os.environ.items() if not key.startswith(("MODEL_", "QWEN_"))}

    def binary_identity(binary):
        info = json.loads(subprocess.check_output([binary, "info"], env=clean, timeout=args.timeout))
        core = embedded_payload(binary)
        if numbers(info, "weights_bytes") != core["bytes"]:
            raise ValueError(f"{binary}: info does not match the embedded payload")
        return {"path": str(binary), "binary": file_identity(binary), "core": core, "info": info}

    for tag, binary in binaries.items():
        if tag == "B" and binary.samefile(binaries["A"]):
            artifacts[tag] = dict(artifacts["A"], path=str(binary))
            continue
        artifacts[tag] = dict(identify(binary, lambda: binary_identity(binary), receipts))
    a, b = artifacts["A"], artifacts["B"]
    if not plan_comparison and a["core"] != b["core"]:
        raise ValueError("the executables do not share an identical embedded weight payload")
    if not plan_comparison and a["binary"] == b["binary"] and common == candidate:
        raise ValueError("A and B are identical; select a distinct executable or use --change")
    fields = ("vocab_size", "readout_rows", "layers", "context_limit")
    if not plan_comparison:
        fields += ("weights_bytes", "expert_file_bytes")
    for field in fields:
        if a["info"][field] != b["info"][field]:
            raise ValueError(f"native comparison requires matching {field}")
    for tag, artifact in artifacts.items():
        if envs[tag].get("MODEL_BLOCK_PROGRAM") == "1" and artifact["info"].get("block_program_available") is not True:
            raise ValueError(f"{artifact['path']} has no interpreted block program")
        if "MODEL_REUSE_WORKSPACE" in envs[tag] and artifact["info"].get("workspace_plan_available") is not True:
            raise ValueError(f"{artifact['path']} has no switchable block workspace plan")
        if envs[tag].get("MODEL_EXPERT_SCHEDULER") == "1" and artifact["info"].get("expert_schedule_available") is not True:
            raise ValueError(f"{artifact['path']} has no compiled expert visit schedule")
        if not numbers(artifact["info"], "kv_formats") & (1 << args.kv):
            raise ValueError(f"{artifact['path']} does not support requested KV format {args.kv}")
    shape = a["info"]
    if max(raw_ids[1:]) >= shape["vocab_size"] or raw_ids[0] + (0 if teacher else args.tokens) > shape["context_limit"]:
        raise ValueError("input IDs or total context exceed the binary's supported range")
    experts = None
    if plan_comparison:
        for tag, artifact in artifacts.items():
            declared = numbers(artifact["info"], "expert_file_bytes")
            path = Path(artifact["path"] + ".experts").resolve()
            sidecar = dict(identify(path, lambda: file_identity(path), receipts), path=str(path)) if declared else None
            if sidecar is not None and sidecar["bytes"] != declared:
                raise ValueError(f"{path}: sidecar length does not match its executable")
            artifact["sidecar"] = sidecar
            if sidecar is not None:
                envs[tag]["MODEL_EXPERT_FILE"] = str(path)
        if plan_reports:
            weight_payload_bytes = verify_plan_pair(plan_reports, artifacts, receipts)
        else:
            weight_payload_bytes = verify_plan_attestation(plan_attestation, artifacts)
        if a["core"] == b["core"] and (
                (a["sidecar"] or {}).get("sha256") == (b["sidecar"] or {}).get("sha256")):
            raise ValueError("plan comparison requires distinct weight payloads")
    elif shape["expert_file_bytes"]:
        if args.experts is None:
            raise ValueError("MoE comparison requires --experts FILE for the common sidecar")
        path = args.experts.resolve()
        experts = dict(identify(path, lambda: file_identity(path), receipts), path=str(path))
        if experts["bytes"] != shape["expert_file_bytes"]:
            raise ValueError("the common expert file does not match the binary's declared size")
        common["MODEL_EXPERT_FILE"] = candidate["MODEL_EXPERT_FILE"] = str(path)
    elif args.experts:
        raise ValueError("this dense comparison has no expert sidecar")

    def trial(role, checksum=False):
        run = measure(binaries[role], args, envs[role], request, budgets[role], continuation,
                      artifacts[role]["core"]["bytes"], checksum)
        return {"role": role, **run}

    proof = [trial(role, checksum=teacher) for role in "AB"]

    def parity_error(message, samples=()):
        return ParityError(message, {"schema": 1, "qualified": False, "mode": args.mode,
                           "input_sha256": hashlib.sha256(request).hexdigest(), "prompt_tokens": args.prompt,
                           "continuation_tokens": continuation, "artifacts": artifacts, "sidecar": experts,
                           "controls": envs, "parity_checks": proof, "unqualified_samples": samples})

    expected = proof[0]["output"]
    if not plan_comparison and proof[1]["output"] != expected:
        raise parity_error("A and B failed native output parity on the fixed workload")
    warmup = [trial(role) for role in "AB" * args.warmup]
    samples = [dict(trial(role), block=rep + 1, position=position)
               for rep in range(args.reps) for position, role in enumerate("ABBA", 1)]
    if teacher:
        proof.extend(trial(role, checksum=True) for role in "BA")
    elif any(row["output"] != expected for row in warmup + samples):
        raise parity_error("greedy parity changed across repeated requests", samples)
    outputs = {row["role"]: row["output"] for row in proof[:2]}
    if any(row["output"] != outputs[row["role"]] for row in proof):
        raise parity_error("teacher-forced logit checksum changed across parity checks", samples)
    summary = {}
    for tag in binaries:
        rows = [r for r in samples if r["role"] == tag]
        fields = ("request_wall_ms", "ttft_ms", "prefill_tokens_per_s", "decode_tokens_per_s")
        summary[tag] = {key: describe(r[key] for r in rows) for key in fields}
        for key in ("prefill_ms", "decode_ms", "peak_rss_bytes", "footprint_bytes", "memory_bytes", "kv_capacity_bytes"):
            summary[tag][key] = describe(r["native"].get(key) for r in rows)
        for phase in ("prefill", "decode"):
            for counter in ("read_bytes", "wait_ms"):
                summary[tag][f"{phase}_expert_{counter}"] = describe(
                    r["native"].get(f"{phase}_experts", {}).get(counter) for r in rows)
    paired = {"prefill_ms": [], "decode_ms": [], "request_wall_ms": []}
    if "MODEL_EXPERT_SCHEDULER" in common:
        paired["expert_wait_ms_per_decode_step"] = []
    for start in range(0, len(samples), 4):
        group = samples[start:start + 4]
        for key in paired:
            values = [row[key] if key in row else row["native"][key] for row in group]
            paired[key].append(statistics.mean(values[1:3]) - statistics.mean(values[::3]))
    result = {
        "schema": 1, "mode": args.mode, "process": "fresh-per-request", "order": "ABBA",
        "host": {"platform": platform.platform(), "architecture": platform.machine()},
        "input": {"file": str(args.input.resolve()), "sha256": hashlib.sha256(request).hexdigest(),
                  "prompt_tokens": args.prompt, "continuation_tokens": continuation,
                  "generation_limit": None if teacher else args.tokens},
        "artifacts": artifacts, "sidecar": experts, "controls": envs, "memory_budget_bytes": cap if cap == second else None,
        "memory_budget_bytes_by_role": budgets,
        "repetitions": args.reps, "warmup_per_variant": args.warmup, "max_load": args.max_load,
        "timeout_seconds": args.timeout, "energy_meter": str(args.energy_meter) if args.energy_meter else None,
        "warmup": warmup, "samples": samples, "summary": summary,
        "paired_delta_b_minus_a": {key: {"blocks": values, "summary": describe(values)} for key, values in paired.items()},
    }
    if plan_comparison:
        result["host"]["hardware"] = plan_hardware()
        comparison = "equal-weight-plans" if plan_reports else "attested-equal-weight-plans"
        result.update(comparison=comparison, weight_payload_bytes=weight_payload_bytes,
                      cross_plan_logit_checksum_equal=outputs["A"] == outputs["B"],
                      repeatability_checks=proof, independent_full_gate_required=True)
        if plan_attestation is not None:
            result["plan_evidence"] = plan_attestation["evidence"]
    else:
        result["parity_checks"] = proof
    if local_receipts:
        verify_receipts(receipts)
    return result


def verify_receipts(receipts):
    for path, (baseline, _) in receipts.items():
        if stamp(path) != baseline:
            raise ValueError(f"{path}: artifact changed during the comparison suite")


def run_suite(args):
    prompts = [(args.prompt, args.input)] + [(int(count), Path(path)) for count, path in args.case]
    memory = [args.memory, *args.also_at]
    if args.candidate_memory or len({memory_bytes(cap) for cap in memory}) != len(memory):
        raise ValueError("a suite needs distinct --also-at limits and cannot vary --candidate-memory inside a comparison")
    prefixes, prepared = set(), []
    for prompt, path in prompts:
        ids = request_ids(path)
        if prompt < 1 or (args.mode == "teacher-forced" and prompt >= ids[0]) or (args.mode == "greedy" and prompt != ids[0]):
            raise ValueError(f"{path}: prompt length does not match the requested benchmark mode")
        prefix = tuple(ids[1:prompt + 1])
        if prefix in prefixes:
            raise ValueError(f"{path}: repeat of an existing prompt")
        prefixes.add(prefix)
        prepared.append((prompt, path, ids))
    receipts = {}
    cases = []
    settings = dict(vars(args), baseline=args.baseline.resolve(), candidate=args.candidate and args.candidate.resolve(),
                    experts=args.experts and args.experts.resolve())
    for cap in memory:
        for prompt, path, row in prepared:
            one = argparse.Namespace(**dict(settings, input=path, prompt=prompt, memory=cap))
            cases.append(run_ablation(one, receipts=receipts, row=row))
    verify_receipts(receipts)
    suite = "serial-equal-weight-plans-abba" if getattr(args, "plan_reports", None) else "serial-fixed-payload-abba"
    return {"schema": 1, "suite": suite, "cases": cases}


def main(argv):
    parser = argparse.ArgumentParser(prog="bench_compare.py ablate", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, help="another native binary from the same packed operands by default")
    parser.add_argument("--plan-reports", type=Path, nargs=2, metavar=("A.json", "B.json"),
                        help="compare different plans at equal weight payload bytes with matching compile reports")
    parser.add_argument("--experts", type=Path, help="single common expert sidecar (required for MoE)")
    parser.add_argument("--input", type=Path, required=True, help="one native COUNT ID ... row")
    parser.add_argument("--mode", choices=("teacher-forced", "greedy"), required=True)
    parser.add_argument("--prompt", type=int, required=True, help="prompt token count")
    parser.add_argument("--case", nargs=2, action="append", default=[], metavar=("PROMPT", "INPUT"),
                        help="additional distinct prompt and COUNT ID ... file")
    parser.add_argument("--tokens", type=int, help="generation limit in greedy mode")
    parser.add_argument("--memory", required=True, help="MODEL_MEMORY, such as 6G or 8G")
    parser.add_argument("--candidate-memory", help="vary only the runtime memory budget for B on the same weights")
    parser.add_argument("--also-at", action="append", default=[], metavar="MEMORY", help="repeat all prompts under this fixed A/B cap")
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--kv", type=int, choices=range(6), default=0)
    parser.add_argument("--control", type=setting, action="append", default=[], metavar="MODEL_NAME=VALUE")
    parser.add_argument("--change", type=setting, metavar="MODEL_NAME=VALUE", help="vary one explicit common control")
    parser.add_argument("--warmup", type=int, default=1, help="untimed requests per variant")
    parser.add_argument("--reps", type=int, default=3, help="number of ABBA blocks")
    parser.add_argument("--max-load", type=float, help="abort if one-minute load exceeds this limit")
    parser.add_argument("--timeout", type=float, default=600, help="per-command timeout in seconds")
    parser.add_argument("--energy-meter", type=Path, help="prebuilt tools/energy.c helper; measures the full command")
    parser.add_argument("--out", type=Path, help="new JSON report path (default stdout)")
    args = parser.parse_args(argv)
    if min(args.prompt, args.threads, args.reps) < 1 or args.warmup < 0 or not 0 < args.timeout < math.inf:
        parser.error("prompt, threads, repetitions and timeout must be positive; warm-up must be nonnegative")
    if (args.mode == "greedy" and (args.tokens is None or args.tokens < 1)
            or args.mode == "teacher-forced" and args.tokens is not None):
        parser.error("--tokens is required in greedy mode and excluded in teacher-forced mode")
    if args.max_load is not None and not 0 <= args.max_load < math.inf:
        parser.error("--max-load must be finite and nonnegative")
    if args.energy_meter:
        args.energy_meter = args.energy_meter.resolve()
    if args.out and args.out.exists():
        parser.error(f"{args.out}: report already exists")
    try:
        result = run_suite(args) if args.case or args.also_at else run_ablation(args)
        report = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
        if args.out:
            with args.out.open("x") as output:
                output.write(report)
        else:
            print(report, end="")
    except (OSError, KeyError, ValueError, subprocess.SubprocessError, argparse.ArgumentTypeError) as exc:
        parser.error(str(exc))
