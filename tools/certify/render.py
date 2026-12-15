"""Public results use inherited origin/source annotations for every numeric field."""

from .evidence import now
from .identity import identity, normalize

SCOPE = (
    "The signature authenticates the issuer and the integrity of the listed bytes. "
    "It does not prove execution, honest measurements, checkpoint authorship, "
    "equivalence, or quality. Trust requires an independently obtained key."
)


def measured(source, **fields):
    return dict(origin="MEASURED", source=source, **fields)


def build(plan, state, results, index, fingerprint):
    tier = plan["protocol"]["tier"]
    partial = (
        bool(plan["options"]["only"])
        or len(state["complete"]) != len(plan["tasks"])
        or any(v != "deferred by tier" for v in plan["exclusions"].values())
    )
    tasks = {}
    for task in set(plan["tasks"]) | set(plan["exclusions"]):
        result = results.get(task, {"status": state["tasks"].get(task, "SKIPPED")})
        if task in plan["unavailable"] or task in plan["exclusions"]:
            result["reason"] = plan["unavailable"].get(task) or plan["exclusions"][task]
        tasks[task] = result
    num = tasks.pop("numerical")
    perf = tasks.pop("performance")
    exit_code = 2 if num.get("native_verdict") == "FAIL" else 3 if partial else 0
    return normalize(
        {
            "schema": "c2si-quality-certificate-v1",
            "signature_scope": SCOPE,
            "conventions": "Numeric fields inherit origin and source from their nearest enclosing record. "
            "Counts, seeds and limits describe the observed protocol. Rates use seconds unless specified.",
            "run": measured(
                "plan.json and state.json",
                tier=tier,
                started_at=state["started"],
                finished_at=now(),
                status=tier.upper() + "_PARTIAL" if partial else "COMPLETE",
                plan_sha256=identity(plan),
                exit_code=exit_code,
                scheduled=sorted(plan["tasks"]),
            ),
            "artifact": measured(
                "inputs/artifact.json",
                **{k: v for k, v in plan["artifact"].items() if k != "source"},
                checkpoint_files=plan["artifact"]["source"],
            ),
            "compiler": measured(
                "inputs/compiler-report.json and plan.json",
                report_sha256=plan["report"]["sha256"],
                producer="UNKNOWN" if plan["producer"] == "UNKNOWN" else identity(plan["producer"]),
                evaluator=plan["evaluator"],
                binaries=plan["tools"],
            ),
            "runtime": measured(
                "plan.json",
                settings=plan["runtime"],
                profile_sha256=identity(plan["profile"]),
                revision="UNAVAILABLE: the runtime exposes no revision; identify it by the executable sha256 under artifact.files.binary",
                group_ceiling_bytes=plan["ceiling_bytes"],
            ),
            "references": measured(
                "plan.json",
                teacher=plan.get("teacher", {}).get("sha256"),
                intelligence_sha256=identity(plan.get("intelligence_references", {})),
            ),
            "evaluation": measured(
                "plan.json",
                dependencies=plan["dependencies"],
                dataset_manifest=plan.get("cache_manifest"),
                tuning_overlap=plan.get("tuning_overlap", "UNKNOWN"),
                prompt=plan["profile"]["prompt"]["format"],
                reasoning_effort=plan["profile"]["prompt"].get("reasoning_effort"),
            ),
            "machine": measured(
                "state.json and plan.json",
                hardware=plan["hardware"],
                host=plan["evaluator"]["host"],
                attempts=state["attempts"],
            ),
            "numerical": num,
            "intelligence": tasks,
            "performance": perf,
            "evidence_index_sha256": identity(index),
            "signer": {"principal": "c2si-release", "fingerprint": fingerprint},
        }
    )


def render(c):
    run = c["run"]
    lines = [
        "# C2Si quality certificate",
        "",
        f"**{run['tier']} · {run['status']}**",
        "",
        f"Package SHA-256 \u0060{c['artifact']['package_sha256']}\u0060",
        "",
        c["signature_scope"],
        "",
        c["conventions"],
    ]
    for name, r in [
        ("Numerical", c["numerical"]),
        *sorted(c["intelligence"].items()),
        ("Performance", c["performance"]),
    ]:
        lines += ["", f"## {name} · {r['status']}", ""]
        if "reason" in r:
            lines.append(r["reason"])
        if "origin" in r:
            lines.append(f"{r['origin']} · {r['source']}")
        if "gate" in r:
            lines += [
                "",
                f"**{r['native_verdict']}** · saved original teacher · grouped top-16 KL plus tail",
                "",
                "| Side | Domain | Reference NLL | Candidate NLL | Δ PPL % | SE nat | KL nat | Top-1 % |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ]
            for side in ("prefill", "decode"):
                for domain, m in sorted(r["gate"][side].items()):
                    if domain != "rows":
                        values = [
                            m[k]
                            for k in (
                                "nll_reference",
                                "nll",
                                "delta_perplexity_pct",
                                "standard_error_nat",
                                "kl_nat",
                                "top1_agreement_pct",
                            )
                        ]
                        lines.append(
                            "| " + " | ".join([side, domain, *[f"{float(v):.6g}" for v in values]]) + " |"
                        )
        if "summary" in r:
            lines.extend(["", *r["summary"]])
    return ("\n".join(lines) + "\n").encode()
