"""Only detached gate evaluation is permitted here."""

import math
import os
import subprocess
from pathlib import Path

from .evidence import atomic
from .identity import parse, record, require


def check_info(plan):
    a = plan["artifact"]
    info = parse(subprocess.check_output([plan["options"]["model"], "info"], timeout=90))
    for k, expected in {
        "context_limit": a["binding"]["context_limit"],
        "vocab_size": a["binding"]["source_readout"],
        "readout_rows": a["vocabulary"]["readout_rows"],
        "readout_mask_sha256": a["mask"],
        "expert_file_bytes": a["files"].get("experts", {}).get("bytes", 0),
        "ple_file_bytes": a["files"].get("ple", {}).get("bytes", 0),
    }.items():
        require(info.get(k, 0) == expected, f"model info mismatch {k}")
    return info


def numerical(plan, attempt):
    o = plan["options"]
    path = Path(o["references"]) / "gate/teacher-v1.bin"
    teacher = plan["teacher"]
    require(record(path)["sha256"] == teacher["sha256"], "teacher changed")
    require(
        path.is_file() and Path(o["model"]).stat().st_dev == attempt.stat().st_dev,
        "detached gate needs same-volume APFS staging",
    )
    require(record(Path(o["c2si"]).resolve()) == plan["tools"]["c2si"], "evaluator changed")
    budget = os.environ.get("MODEL_MEMORY", plan["runtime"]["MODEL_MEMORY"])
    require(budget.endswith("K") and 0 < int(budget[:-1]) <= 10 * 1024**2, "invalid child memory")
    argv = [
        o["c2si"],
        "gate",
        "--teacher",
        f"{teacher['sha256']}:{path}",
        o["model"],
        "--candidate-report",
        f"{plan['report']['sha256']}:{o['candidate_report']}",
        "--quality",
        "5",
        "--memory",
        str(int(budget[:-1]) / 1024**2),
    ]
    p = subprocess.run(argv, capture_output=True, check=False)
    atomic(attempt / "gate.stderr", p.stderr)
    atomic(attempt / "gate.json", p.stdout)
    atomic(attempt / "exit.json", {"code": p.returncode, "argv": argv})
    require(p.returncode in (0, 2), "detached gate failed, inspect gate.stderr")
    raw = parse(p.stdout)
    require(
        raw["gate_provenance"]
        == {"teacher_sha256": teacher["sha256"], "candidate_report_sha256": plan["report"]["sha256"]}
        and raw["gate_input_ids_sha256"] == teacher["header"]["gate_ids_sha256"]
        and raw["gate_teacher"]["teacher_source"] == "pinned_export",
        "incorrect gate provenance",
    )
    gate = raw["gate"]
    for side, rows in (("prefill", 64), ("decode", 16)):
        group = gate[side]
        require(
            group["rows"] == rows and set(group) == {"rows", *plan["artifact"]["domains"]},
            "missing domains or rows",
        )
        for domain in plan["artifact"]["domains"]:
            m = group[domain]
            require(
                m["tokens"] == rows * 511
                and 0 <= m["top1_agreement_pct"] <= 100
                and m["standard_error_nat"] >= 0
                and math.isfinite(m["kl_nat"]),
                "invalid gate metric",
            )
            m.update(perplexity=math.exp(m["nll"]), reference_perplexity=math.exp(m["nll_reference"]))
    return {
        "status": "COMPLETE",
        "origin": "MEASURED",
        "source": "private/numerical/" + attempt.name + "/gate.json",
        "native_verdict": "FAIL" if p.returncode else "PASS",
        "exit_code": p.returncode,
        "quality_limit_pct": 5,
        "teacher_sha256": teacher["sha256"],
        "kl": "grouped top-16 and tail",
        "gate": gate,
    }
