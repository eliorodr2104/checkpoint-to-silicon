#!/usr/bin/env python3
"""Code, math and reasoning corpora for calibration, the search panels and the gate.

Writes DATA/code-{train,valid,test}.txt, DATA/math-*.txt and DATA/reasoning-*.txt, each split disjoint by source unit
(a file, a problem, a question), and prints their sizes.

- code: the CPython 3.14 standard library (.py files; PSF License 2.0), outside test packages and site-packages, files
  over 256 KB left out (generated tables). Files go to a split by the SHA-256 of their relative path: test and valid
  ~2 MB each, train the rest up to ~10 MB; each file starts with a "# file: PATH" line.
- math: GSM8K (github.com/openai/grade-school-math, MIT): "Question: ...\\nAnswer: ..." with the worked solution, the
  <<calculator>> annotations removed and "#### N" written "The answer is N.". test = GSM8K test; valid = the last
  1,000 train problems; train = the rest.
- reasoning: QASC (allenai, CC BY 4.0, ai2-public-datasets qasc_dataset.tar.gz): question, the eight choices, the two
  facts and their combination as the explanation, then the answer. test = QASC dev (its test has no facts); valid =
  the last 1,000 train questions; train = the rest.

Usage: make_corpora.py STDLIB GSM8K_DIR QASC_DIR DATA
DATA is created after the input directories and records have been read.
"""
import argparse
import hashlib
import json
import pathlib
import re


def write(path, texts):
    path.write_text("\n\n".join(texts) + "\n", encoding="utf-8")
    print(f"{path}: {path.stat().st_size:,} bytes, {len(texts):,} units")


def code(stdlib):
    files = []
    for p in sorted(stdlib.rglob("*.py")):
        rel = p.relative_to(stdlib).as_posix()
        parts = rel.split("/")
        if "site-packages" in parts or any(x in ("test", "tests", "idle_test") for x in parts) or p.stat().st_size > 262144:
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        files.append((hashlib.sha256(rel.encode()).hexdigest(), rel, text))
    if not files:
        raise ValueError(f'{stdlib}: no eligible Python source files')
    files.sort()  # a fixed pseudo-random order
    splits, sizes = {"test": [], "valid": [], "train": []}, {"test": 0, "valid": 0, "train": 0}
    caps = {"test": 2_000_000, "valid": 2_000_000, "train": 10_000_000}
    for _, rel, text in files:
        for s in ("test", "valid", "train"):
            if sizes[s] < caps[s]:
                splits[s].append(f"# file: {rel}\n{text}")
                sizes[s] += len(text)
                break
    return {f"code-{s}.txt": texts for s, texts in splits.items()}


def math(gsm):
    def fmt(item):
        answer = re.sub(r"<<[^>]*>>", "", item["answer"])
        answer = re.sub(r"\n#### (.*)$", r"\nThe answer is \1.", answer.strip())
        return f"Question: {item['question'].strip()}\nAnswer: {answer}"
    train = [json.loads(l) for l in (gsm / "train.jsonl").read_text().splitlines() if l]
    test = [json.loads(l) for l in (gsm / "test.jsonl").read_text().splitlines() if l]
    return {"math-train.txt": [fmt(x) for x in train[:-1000]], "math-valid.txt": [fmt(x) for x in train[-1000:]],
            "math-test.txt": [fmt(x) for x in test]}


def reasoning(qasc):
    def fmt(item):
        q = item["question"]
        choices = " ".join(f"({c['label']}) {c['text']}" for c in q["choices"])
        answer = next(c["text"] for c in q["choices"] if c["label"] == item["answerKey"])
        return (f"Question: {q['stem'].strip()}\nChoices: {choices}\nFact: {item['fact1'].strip()}\n"
                f"Fact: {item['fact2'].strip()}\nSo: {item['combinedfact'].strip()}\nAnswer: ({item['answerKey']}) {answer}")
    train = [json.loads(l) for l in (qasc / "train.jsonl").read_text().splitlines() if l]
    dev = [json.loads(l) for l in (qasc / "dev.jsonl").read_text().splitlines() if l]
    return {"reasoning-train.txt": [fmt(x) for x in train[:-1000]], "reasoning-valid.txt": [fmt(x) for x in train[-1000:]],
            "reasoning-test.txt": [fmt(x) for x in dev]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ('stdlib', 'gsm8k_dir', 'qasc_dir', 'data'):
        parser.add_argument(name, type=pathlib.Path)
    args = parser.parse_args()
    try:
        outputs = {**code(args.stdlib), **math(args.gsm8k_dir), **reasoning(args.qasc_dir)}
    except (OSError, ValueError, KeyError, TypeError, StopIteration) as error:
        parser.error(f'invalid corpus input: {error}')
    args.data.mkdir(parents=True, exist_ok=True)
    for name, texts in outputs.items():
        write(args.data / name, texts)
