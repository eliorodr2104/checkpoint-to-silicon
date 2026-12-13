"""Only prepare can use remote dataset loaders. Persist local DatasetDict snapshots."""

import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from .evidence import atomic
from .identity import identity, inventory, read, require
from .statistics import sample

SUPPORTED = {"gsm8k", "ifeval", "mmlu_pro"}
TOTALS = {"gsm8k": 1319, "ifeval": 541, "mmlu_pro": 12032}


def offline():
    def deny(event, args):
        if event in ("socket.connect", "socket.getaddrinfo", "socket.sendto"):
            raise PermissionError("offline certification, use prepare")

    sys.addaudithook(deny)


def load(name, root, preparing=False):
    import datasets

    datasets.disable_caching()
    original = datasets.load_dataset
    snapshots = root / "snapshots"

    def local(path, name=None, **kw):
        require(not kw.get("trust_remote_code") and not kw.get("split"), "unsupported dataset loader")
        key = identity([path, name, kw.get("revision")])
        target = snapshots / key
        if preparing and not target.exists():
            kw["trust_remote_code"] = False
            dataset = original(path, name, **kw)
            dataset.save_to_disk(str(target))
            atomic(
                snapshots / (key + ".json"), {"path": path, "config": name, "revision": kw.get("revision")}
            )
        require(target.is_dir(), "missing snapshot, use prepare")
        return datasets.load_from_disk(str(target), keep_in_memory=True)

    with patch.object(datasets, "load_dataset", local):
        from lm_eval.tasks import get_task_dict

        tasks = get_task_dict([name])

    def flatten(mapping):
        for key, task in mapping.items():
            if isinstance(task, dict):
                yield from flatten(task)
            else:
                yield str(key), task

    result = dict(flatten(tasks))
    require(result, "no harness tasks")
    return result


def population(tasks):
    docs = []
    for key, task in sorted(tasks.items()):
        for i, doc in enumerate(task.eval_docs):
            docs.append(
                {
                    "id": identity(doc),
                    "task": key,
                    "index": i,
                    "subject": doc.get("category", key).lower().replace(" ", "_"),
                }
            )
    return docs


def prepare(o):
    from .plan import setup

    plan = setup(o)
    tasks = set(plan["tasks"]) & SUPPORTED
    require(not plan["unavailable"], ", ".join(plan["unavailable"].values()))
    require(tasks, "only supported public evaluation tasks can be prepared")
    require(
        all(v["installed"] == v["required"] for v in plan["dependencies"].values()), "check pins with doctor"
    )
    dest = Path(o["cache"])
    require(not dest.exists(), "choose a new empty cache path")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        root = Path(tmp) / "data"
        root.mkdir()
        os.environ.update(
            HF_HOME=tmp,
            HF_DATASETS_CACHE=tmp + "/datasets",
            HF_HUB_CACHE=tmp + "/hub",
            NLTK_DATA=str(root / "nltk"),
            HF_HUB_DISABLE_TELEMETRY="1",
        )
        if "ifeval" in tasks:
            import nltk

            require(
                nltk.download("punkt_tab", download_dir=os.environ["NLTK_DATA"], raise_on_error=True),
                "failed to prepare punkt_tab",
            )
        for name in sorted(tasks):
            docs = population(load(name, root, True))
            require(len(docs) == TOTALS[name], f"unexpected {name} population")
            atomic(root / (name + ".json"), docs)
        atomic(root / "manifest.json", {"files": inventory(root), "dependencies": plan["dependencies"]})
        root.rename(dest)


def bind(plan):
    root = Path(plan["options"]["cache"])
    tasks = set(plan["tasks"]) & SUPPORTED
    plan["samples"] = {}
    if not tasks:
        return
    if not (root / "manifest.json").is_file():
        plan["unavailable"].update({t: "missing dataset cache, use prepare" for t in tasks})
        return
    manifest = read(root / "manifest.json")
    actual = inventory(root)
    plan["cache_manifest"] = actual.pop("manifest.json")
    require(actual == manifest["files"], "dataset inventory changed")
    require(
        plan["dependencies"] == manifest["dependencies"]
        and all(v["required"] == v["installed"] for v in plan["dependencies"].values()),
        "dataset dependencies changed",
    )
    for t in tasks:
        if t + ".json" not in actual:
            plan["unavailable"][t] = "dataset not prepared"
            continue
        docs = read(root / (t + ".json"))
        require(len(docs) == TOTALS[t], "wrong dataset size")
        dataset = identity(sorted(d["id"] for d in docs))
        from collections import Counter

        selected = sample(t, docs, dataset, plan["seed"], plan["tasks"][t])
        plan["samples"][t] = {
            "seed": plan["seed"],
            "dataset_sha256": dataset,
            "population": len(docs),
            "items": selected,
            "strata": dict(Counter(d["subject"] for d in docs)),
            "item_set_sha256": identity(sorted(d["id"] for d in selected)),
        }
