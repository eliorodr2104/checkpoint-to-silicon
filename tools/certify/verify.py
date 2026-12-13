"""Offline trust is always external. No interpreter, template or command from a bundle."""

import base64
import hashlib
import os
import stat
import subprocess
import tempfile
from pathlib import Path

from .evidence import atomic
from .identity import (
    canonical,
    digest,
    files,
    identity,
    inventory,
    parse,
    read,
    record,
    require,
    schema,
)
from .render import build, render

NS = "c2si-certificate"
PRINCIPAL = "c2si-release"
PUBLIC = {"certificate.json", "report.md", "signer.pub", "evidence-index.json"}
ENVELOPE = {"manifest.json", "manifest.sha256", "manifest.json.sig"}


def ssh(*args, data=None):
    process = subprocess.run(["ssh-keygen", *args], input=data, capture_output=True, check=False)
    require(not process.returncode, process.stderr.decode(errors="replace") or "SSH verification failed")
    return process.stdout


def allowed(pub):
    return f'{PRINCIPAL} namespaces="{NS}" '.encode() + pub


def fingerprint(pub):
    return "SHA256:" + base64.b64encode(
        hashlib.sha256(base64.b64decode(pub.split()[1], validate=True)).digest()
    ).decode().rstrip("=")


def protected(key):
    key = Path(key).absolute()
    require(not key.parent.is_symlink(), "unsafe key directory")
    require(
        not key.is_symlink() and key.is_file() and key.stat().st_nlink == 1, "expected private release key"
    )
    require(
        key.stat().st_mode & 0o077 == 0 and key.stat().st_uid == os.getuid(), "private key must be owner-only"
    )
    require(stat.S_IMODE(key.parent.stat().st_mode) == 0o700, "private key directory must be mode 700")
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    git = ["git", "-C", key.parent]
    if any((p / ".git").exists() for p in key.resolve().parents):
        tracked = subprocess.run(
            [*git, "--literal-pathspecs", "ls-files", "-z", "--", key.name],
            env=env,
            capture_output=True,
            check=True,
        )
        require(not tracked.stdout, "refusing git-tracked key")
    return key


def keygen(directory):
    require(not directory.is_symlink(), "unsafe key directory")
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    require(stat.S_IMODE(directory.stat().st_mode) == 0o700, "key directory must be mode 700")
    key = directory / "release"
    for name in ("release", "release.pub", "allowed_signers"):
        require(not os.path.lexists(directory / name), "refusing to overwrite key material")
    ssh("-q", "-t", "ed25519", "-N", "", "-C", PRINCIPAL, "-f", key)
    protected(key)
    pub = key.with_suffix(".pub").read_bytes()
    atomic(directory / "allowed_signers", allowed(pub))
    print(directory / "allowed_signers", fingerprint(pub))


def strict(path):
    data = path.read_bytes()
    obj = parse(data)
    require(canonical(obj) == data, f"noncanonical {path.name}")
    return obj


def validate(c):
    schema("certificate", c)
    a = c["artifact"]
    require(
        identity(a["files"]) == a["package_sha256"]
        and sum(x["bytes"] for x in a["files"].values()) == a["package_bytes"]
        and identity(a["checkpoint_files"]) == a["checkpoint_sha256"],
        "invalid artifact totals",
    )
    n = c["numerical"]
    if n["status"] == "COMPLETE":
        require(
            c["run"]["tier"] != "quick"
            and n["exit_code"] in (0, 2)
            and n["native_verdict"] == ("PASS" if not n["exit_code"] else "FAIL"),
            "invalid native verdict",
        )
        for side, rows in (("prefill", 64), ("decode", 16)):
            g = n["gate"][side]
            require(set(g) == {"rows", *a["domains"]} and g["rows"] == rows, "invalid gate domains")
            for domain in a["domains"]:
                metric = g[domain]
                require(
                    metric["tokens"] == rows * 511 and 0 <= float(metric["top1_agreement_pct"]) <= 100,
                    "invalid gate metric",
                )
    for r in c["intelligence"].values():
        if r["status"] != "COMPLETE":
            continue
        cv = r["coverage"]
        require(
            0 < cv["n"] <= cv["population"]
            and type(cv["seed"]) is int
            and (cv["kind"] == "full") == (cv["n"] == cv["population"]),
            "invalid subset coverage",
        )
        require(
            len(set(cv["item_ids"])) == cv["n"] == len(cv["item_ids"])
            and identity(sorted(cv["item_ids"])) == cv["item_set_sha256"],
            "item manifest mismatch",
        )
        require(r["metrics"][r["metric"]]["n"] == cv["n"], "incorrect evaluated total")
        for metric in r["metrics"].values():
            lo, hi = map(float, metric["ci95"])
            score = float(metric["score"])
            require(0 <= score <= 1 and 0 <= lo <= hi <= 1 and metric["method"], "invalid accuracy")
            if "correct" in metric:
                require(abs(metric["correct"] / metric["n"] - score) < 1e-10, "incorrect derived score")
        for ref in [r["comparison"], *r["references"]]:
            if ref["kind"] in ("NO_REFERENCE", "NOT_COMPARABLE"):
                require(ref.get("delta") is None, "incompatible delta")
            else:
                require(
                    ref["source"]
                    and ref["origin"] in ("MEASURED", "REPORTED")
                    and abs(
                        float(ref["delta"])
                        + float(ref["reference"]["score"])
                        - float(r["metrics"][r["metric"]]["score"])
                    )
                    < 1e-9,
                    "invalid comparison",
                )
    tasks = dict(c["intelligence"], numerical=n, performance=c["performance"])
    run = c["run"]
    expected_exit = 2 if n.get("native_verdict") == "FAIL" else 3 if run["status"].endswith("_PARTIAL") else 0
    require(
        run["exit_code"] == expected_exit
        and run["scheduled"]
        and len(set(run["scheduled"])) == len(run["scheduled"]),
        "inconsistent run",
    )
    for name in c["run"]["scheduled"]:
        r = tasks[name]
        if r["status"] == "COMPLETE":
            require(r["origin"] == "MEASURED" and r["source"], "missing evidence source")
        else:
            require(c["run"]["status"].endswith("_PARTIAL"), "incomplete task")


def verify(root, trusted, model=None, private=None, references=None, revoked_keys=None):
    root, trusted = Path(root), Path(trusted)
    require(not root.is_symlink() and root.is_dir(), "unsafe certificate directory")
    require(not trusted.resolve().is_relative_to(root.resolve()), "supply external trust")
    require({p.name for p in root.iterdir()} == PUBLIC | ENVELOPE, "unexpected public inventory")
    for p in root.iterdir():
        require(p.is_file() and not p.is_symlink(), "unsafe public path")
    manifest = strict(root / "manifest.json")
    schema("manifest", manifest)
    require(set(manifest["files"]) == PUBLIC, "invalid manifest paths")
    signature = (root / "manifest.json.sig").read_bytes()
    require(
        signature.startswith(b"-----BEGIN SSH SIGNATURE-----\n")
        and signature.endswith(b"-----END SSH SIGNATURE-----\n")
        and signature.count(b"-----BEGIN SSH SIGNATURE-----") == 1,
        "malformed signature",
    )
    data = canonical(manifest)
    sha = digest(data)
    require((root / "manifest.sha256").read_bytes() == (sha + "\n").encode(), "manifest digest mismatch")
    verified = ssh(
        "-Y",
        "verify",
        *(["-r", Path(revoked_keys).absolute()] if revoked_keys else []),
        "-f",
        trusted.absolute(),
        "-I",
        PRINCIPAL,
        "-n",
        NS,
        "-s",
        root / "manifest.json.sig",
        data=data,
    )
    for name in PUBLIC:
        require(record(root / name) == manifest["files"][name], f"changed {name}")
    c = strict(root / "certificate.json")
    validate(c)
    require(
        c["signer"]
        == {"principal": PRINCIPAL, "fingerprint": fingerprint((root / "signer.pub").read_bytes())},
        "invalid issuer metadata",
    )
    require(c["signer"]["fingerprint"].encode() in verified.split(), "signature fingerprint mismatch")
    require(render(c) == (root / "report.md").read_bytes(), "inconsistent report")
    index = strict(root / "evidence-index.json")
    require(index["schema"] == "c2si-evidence-index-v1", "invalid evidence index")
    require(identity(index) == c["evidence_index_sha256"], "invalid index")
    for name in index["files"]:
        require(
            Path(name).parts
            and ".." not in Path(name).parts
            and not Path(name).is_absolute()
            and str(Path(name)) == name,
            "invalid evidence path",
        )
    if references:
        root_refs = Path(references)
        expected = c["references"]
        if expected["teacher"]:
            require(
                record(root_refs / "gate/teacher-v1.bin")["sha256"] == expected["teacher"], "changed teacher"
            )
        actual = {
            prefix + "/" + k: v
            for prefix in ("intelligence", "reported")
            for k, v in inventory(root_refs / prefix).items()
        }
        require(identity(actual) == expected["intelligence_sha256"], "changed intelligence references")
    if model:
        require(files(model) == c["artifact"]["files"], "compiled package mismatch")
    if private:
        private = Path(private)
        require(not private.is_symlink() and private.is_dir(), "missing private directory")
        actual = inventory(private)
        for k, v in index["files"].items():
            require(actual.get(k) == v, f"missing or changed private evidence {k}")
        require(actual == index["files"], "unexpected private evidence")
    print(
        f"Verified {sha} · {c['run']['status']} · numerical {c['numerical'].get('native_verdict', 'deferred/unavailable')}"
    )
    print(
        "Model",
        "verified" if model else "not provided",
        "· private evidence",
        "verified" if private else "not provided",
        "· references verified" if references else "· references authenticated digests only",
    )


def publish(out, plan, state, key):
    key = protected(key)
    require(not key.resolve().is_relative_to(out.resolve()), "key inside run directory")
    pub = ssh("-y", "-f", key)
    index = {"schema": "c2si-evidence-index-v1", "files": inventory(out / "private")}
    results = {
        task: read(out / "private" / task / "result.json")
        for task in state["tasks"]
        if state["tasks"][task] in ("COMPLETE", "PARTIAL")
    }
    certificate = build(plan, state, results, index, fingerprint(pub))
    validate(certificate)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        temp = Path(tmp)
        stage = temp / "public"
        stage.mkdir()
        atomic(stage / "signer.pub", pub)
        atomic(stage / "evidence-index.json", index)
        atomic(stage / "certificate.json", certificate)
        atomic(stage / "report.md", render(certificate))
        manifest = canonical({"schema": "c2si-manifest-v1", "files": inventory(stage)})
        atomic(stage / "manifest.json", manifest)
        atomic(stage / "manifest.sha256", (digest(manifest) + "\n").encode())
        atomic(stage / "manifest.json.sig", ssh("-Y", "sign", "-f", key, "-n", NS, data=manifest))
        atomic(temp / "trusted", allowed(pub))
        verify(stage, temp / "trusted", private=out / "private")
        dest = out / "public"
        if dest.exists():
            require(not dest.is_symlink() and set(inventory(dest)) == PUBLIC | ENVELOPE, "unsafe replacement")
            dest.rename(temp / "old")
        try:
            stage.rename(dest)
        except OSError:
            if (temp / "old").exists():
                (temp / "old").rename(dest)
            raise
    return certificate["run"]["exit_code"]
