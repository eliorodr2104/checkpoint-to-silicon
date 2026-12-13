"""Strict records, model packaging and immutable input digests. No inference."""

import hashlib
import json
import math
import re
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GIB = 1 << 30
LIMIT = 10 * GIB
ASSETS = (
    "binary",
    "experts",
    "ple",
    "draft",
    "draft.experts",
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pairs(items):
    result = {}
    for key, value in items:
        require(key not in result, f"duplicate key {key}")
        result[key] = value
    return result


def finite(s):
    f = float(s)
    require(math.isfinite(f), "nonfinite number")
    return f


def parse(data):
    return json.loads(
        data.decode("utf-8") if isinstance(data, bytes) else data,
        object_pairs_hook=pairs,
        parse_float=finite,
        parse_constant=finite,
    )


def read(path):
    return parse(Path(path).read_bytes())


def normalize(x):
    if isinstance(x, dict):
        return pairs((normalize(k), normalize(v)) for k, v in x.items())
    if isinstance(x, (list, tuple)):
        return [normalize(v) for v in x]
    if isinstance(x, str):
        return unicodedata.normalize("NFC", x)
    if isinstance(x, float):
        return format(finite(x), ".17g")
    return x


def canonical(obj):
    return json.dumps(
        normalize(obj), ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def identity(obj):
    return digest(canonical(obj))


def record(path):
    p = Path(path)
    require(not p.is_symlink() and p.is_file(), f"expected regular file {p}")
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return {"sha256": h.hexdigest(), "bytes": p.stat().st_size}


def inventory(root):
    result = {}
    require(not Path(root).is_symlink(), "unsafe inventory root")
    for path in sorted(Path(root).rglob("*")):
        require(not path.is_symlink(), f"symlink {path}")
        if not path.is_dir():
            result[str(path.relative_to(root))] = record(path)
    return result


def schema(name, obj):
    spec = read(HERE / "schemas" / (name + "-v1.json"))
    require(
        isinstance(obj, dict)
        and obj.get("schema") == spec["properties"]["schema"]["const"]
        and set(spec["required"]) <= obj.keys(),
        f"invalid {name} schema",
    )


def memory(value):
    m = re.fullmatch(r"([1-9][0-9]{0,11})(G|M|B)?", value)
    require(m, "expected integer bytes, M or G")
    n = int(m[1]) * {"M": 2**20, "G": GIB}.get(m[2], 1)
    require(2**20 <= n <= LIMIT, "memory outside 1M..10G")
    return n


def files(model):
    entries = {}
    for name in ASSETS:
        path = Path(model if name == "binary" else str(model) + "." + name)
        if name == "binary" or path.exists() or path.is_symlink():
            entries[name] = record(path)
    return entries


def artifact(model, report, profile):
    entries = files(model)
    hashes = report["sha256"]
    for name in ASSETS:
        if hashes.get(name) or name in ("binary", "tokenizer.json", "config.json"):
            require(
                name in entries and hashes.get(name) == entries[name]["sha256"],
                f"missing or mismatched {name}",
            )
        elif name in ("experts", "ple"):
            require(name not in entries, f"unbound {name}")
    binding = report["gate_binding"]
    vocab = report["vocabulary"]
    require(
        type(binding["domain_mask"]) is int
        and binding["domain_mask"] > 0
        and binding["domain_mask"].bit_count() == len(set(report["languages"])) == len(report["languages"]),
        "invalid domain mask",
    )
    require(
        re.fullmatch("[a-f0-9]{64}", report["search_cohort"]["readout_mask_sha256"]),
        "missing effective vocabulary digest",
    )
    require(
        binding["version"] == 1
        and binding["context_limit"] > 0
        and 0 < vocab["readout_rows"] <= binding["source_readout"] <= vocab["tokens"],
        "invalid metadata or vocabulary",
    )
    require(
        hashes["checkpoint"] and all(re.fullmatch("[a-f0-9]{64}", s) for s in hashes["checkpoint"]),
        "missing checkpoint digests",
    )
    fp = profile["tokenizer"].get("expected_fingerprint")
    require(not fp or fp == report.get("tokenizer", {}).get("fingerprint_sha256"), "incorrect codec")
    prompt = profile["prompt"]
    template = None
    if prompt["format"] == "chat":
        config = read(str(model) + ".tokenizer_config.json")
        source = config.get("chat_template")
        if prompt["template_source"] == "native_segments":
            require(config["c2si_chat_protocol"] == prompt["protocol"], "chat protocol mismatch")
            source = prompt["protocol"]
        if not isinstance(source, str):
            source = Path(str(model) + ".chat_template.jinja").read_text()
        template = digest(source.encode())
        require(prompt.get("template_sha256", template) == template, "template mismatch")
    source = {k: hashes.get(k) for k in ("checkpoint", "checkpoint_index", "config.json", "tokenizer.json")}
    return {
        "name": profile["name"],
        "files": entries,
        "package_sha256": identity(entries),
        "package_bytes": sum(f["bytes"] for f in entries.values()),
        "template_sha256": template,
        "source": source,
        "checkpoint_sha256": identity(source),
        "binding": binding,
        "vocabulary": vocab,
        "domains": report["languages"],
        "mask": report["search_cohort"]["readout_mask_sha256"],
    }
