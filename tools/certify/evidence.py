"""Single writer. Each task runs in its own supervised process group."""

import datetime
import fcntl
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from tools.measurement import guard

from .identity import ROOT, canonical, identity, inventory, read, require


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        try:
            f.write(value if isinstance(value, bytes) else canonical(value))
            f.flush()
            os.fsync(f.fileno())
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


def now():
    return datetime.datetime.now(datetime.UTC).isoformat()


def event(out, task, status):
    with (out / "events.jsonl").open("ab") as log:
        log.write(canonical({"task": task, "status": status, "at": now()}) + b"\n")
        log.flush()
        os.fsync(log.fileno())


def restore(out, make_plan):
    saved = read(out / "plan.json")
    state = read(out / "state.json")
    require(
        identity(saved) == state["plan_sha256"] and make_plan(saved["options"]) == saved,
        "immutable inputs changed, start a new run",
    )
    for task, h in state["complete"].items():
        require(identity(inventory(out / "private" / task)) == h, f"changed evidence for {task}")
    return saved, state


def worker(out, task, attempt):
    plan = read(out / "plan.json")
    where = out / "private" / task
    try:
        memory = guard.usage(os.getpgrp(), os.getppid())
        os.environ["MODEL_MEMORY"] = guard.allowance(plan["budget_bytes"], max(memory[0], memory[1] or 0))
        atomic(attempt / "launch.json", {"memory": os.environ["MODEL_MEMORY"], "helpers": memory})
        result = evaluate(plan, task, where, attempt)
        atomic(attempt / "result.json", result)
        return 0
    except guard.Safety as e:
        print(e)
        return 5


def evaluate(plan, task, where, attempt):
    from .native import numerical

    if task == "numerical":
        return numerical(plan, attempt)
    if task == "performance":
        from .performance import performance

        return performance(plan, attempt)
    if task in plan["samples"]:
        from .lm_eval_adapter import evaluate as harness

        return harness(plan, task, where, attempt)
    raise ValueError(f"{task} unavailable")


def execute(out, task, plan, stats):
    where = out / "private" / task
    where.mkdir(parents=True, exist_ok=True)
    attempt = Path(tempfile.mkdtemp(dir=where, prefix="attempt-"))
    stats.update(attempt=attempt.name, started=now())
    with tempfile.TemporaryDirectory(dir=out / "scratch") as tmp, (attempt / "worker.log").open("wb") as log:
        env = dict(
            PATH=os.defpath + ":/usr/sbin:/sbin",
            HOME=tmp,
            TMPDIR=tmp,
            MODELC_TMPDIR=tmp,
            HF_DATASETS_OFFLINE="1",
            HF_HUB_OFFLINE="1",
            HF_HUB_DISABLE_TELEMETRY="1",
            TOKENIZERS_PARALLELISM="false",
            **plan["runtime"],
        )
        args = [
            sys.executable,
            "-IB",
            "-c",
            (
                "import sys,pathlib; sys.path.insert(0,sys.argv[1]); "
                "from tools.certify.evidence import worker; "
                "sys.exit(worker(pathlib.Path(sys.argv[2]),sys.argv[3],pathlib.Path(sys.argv[4])))"
            ),
            ROOT,
            out,
            task,
            attempt,
        ]
        stats["environment"] = guard.calm(task == "performance")
        code = guard.supervise(args, env, log, stats)
        if code == 5:
            raise guard.Safety("worker safety stop")
        if code:
            print(f"{task} failed, see {attempt}/worker.log", file=sys.stderr)
            return "FAILED"
        for launch in ("launch", "effective"):
            if (attempt / (launch + ".json")).exists():
                stats[launch] = read(attempt / (launch + ".json"))
        result = read(attempt / "result.json")
        atomic(where / "result.json", result)
        return result.get("status", "COMPLETE")


def run(a, o, make_plan):
    out = Path(a.run if a.command == "resume" else a.out).absolute()
    if a.command == "run":
        plan = make_plan(o)
        if plan.get("evaluator", {}).get("dirty") and not getattr(a, "allow_dirty", False):
            print("run: the working tree has uncommitted changes; commit them or pass --allow-dirty", file=sys.stderr)
            return 7
        out.mkdir(parents=True)
        for directory in ("private", "scratch", "inputs"):
            (out / directory).mkdir()
        state = {"started": now(), "plan_sha256": identity(plan), "complete": {}, "tasks": {}, "attempts": []}
        atomic(out / "plan.json", plan)
        atomic(out / "state.json", state)
        for name in ("profile", "artifact", "protocol", "samples"):
            if name in plan:
                atomic(out / "inputs" / (name + ".json"), plan[name])
        if "cache_manifest" in plan:
            atomic(out / "inputs/dataset-manifest.json", (Path(o["cache"]) / "manifest.json").read_bytes())
        atomic(out / "inputs/compiler-report.json", Path(o["candidate_report"]).read_bytes())
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if a.command == "resume":
            plan, state = restore(out, make_plan)
        from .verify import protected

        try:
            protected(a.sign_key)
        except (ValueError, OSError, subprocess.SubprocessError) as e:
            print(f"signing: {e}. Run keygen first or resume with --sign-key", file=sys.stderr)
            return 6
        for task in (
            "numerical",
            "gsm8k",
            "ifeval",
            "mmlu_pro",
            "gpqa_diamond",
            "humaneval_plus",
            "performance",
        ):
            if task not in plan["tasks"] or task in state["complete"]:
                continue
            if task in plan["unavailable"]:
                print(f"{task}: {plan['unavailable'][task]}", file=sys.stderr)
                state["tasks"][task] = "UNAVAILABLE"
                atomic(out / "state.json", state)
                continue
            stats = {"task": task}
            print(f"Starting {task}", file=sys.stderr)
            state["attempts"].append(stats)
            state["tasks"][task] = "RUNNING"
            atomic(out / "state.json", state)
            event(out, task, "RUNNING")
            status = "INTERRUPTED"
            try:
                status = execute(out, task, plan, stats)
                if status == "COMPLETE":
                    state["complete"][task] = identity(inventory(out / "private" / task))
            except guard.Safety as e:
                print(e, file=sys.stderr)
                return 5
            finally:
                stats.update(status=status, finished=now())
                state["tasks"][task] = status
                atomic(out / "state.json", state)
                event(out, task, status)
        restore(out, make_plan)
        from .verify import publish

        try:
            return publish(out, plan, state, a.sign_key)
        except (ValueError, KeyError, OSError, subprocess.SubprocessError) as e:
            print(f"signing: {e}", file=sys.stderr)
            return 6
