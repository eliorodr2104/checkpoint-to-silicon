"""Verify forward-only greedy lookup on an indexed tiny Qwen4 native executable."""
import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import tempfile


SETTINGS = {
    "MODEL_THREADS": "1", "MODEL_PREFILL": "neon", "MODEL_DECODE": "cpu",
    "MODEL_KV": "0", "MODEL_MEMORY": "128M", "MODEL_LOCK": "0",
    "MODEL_QSA": "1", "MODEL_DELTANET_DIRECT_TOKENS": "8",
    "MODEL_DRAFT": "0", "MODEL_GENERATED_Q4": "0", "MODEL_PREFETCH": "0",
    "MODEL_PLE_PREFETCH": "0", "MODEL_BENCH_VERIFY_CHECK": "1",
}


def encoded(ids):
    return " ".join(map(str, (len(ids), *ids))).encode("ascii") + b"\n"


def runtime(binary, args, env, data=b""):
    child = subprocess.run([binary, *args], input=data, env=env, capture_output=True, timeout=60)
    if child.returncode:
        raise AssertionError((args, child.returncode, child.stderr.decode(errors="replace")))
    return child.stdout


def responses(stdout):
    rows, tokens = [], []
    for line in stdout.splitlines():
        if line.startswith(b"TOKEN "):
            tokens.append(int(line.split()[1]))
        elif line.startswith(b"METRICS "):
            rows.append((tuple(tokens), json.loads(line.removeprefix(b"METRICS "))))
            tokens.clear()
    assert not tokens
    return rows


def serve(binary, env, cases):
    data = b"".join(f"generate {limit} ".encode("ascii") + encoded(ids) for ids, limit in cases)
    rows = responses(runtime(binary, ["serve"], env, data))
    assert len(rows) == len(cases)
    return rows


def compare(binary, env, cases):
    control = serve(binary, env, cases)
    lookup = serve(binary, env | {"MODEL_DRAFT": "3"}, cases)
    assert [tokens for tokens, _ in lookup] == [tokens for tokens, _ in control]
    return lookup


def place_draft(prompt, answer, index):
    # The first generated ID completes this suffix. Lookup sees the following three
    # IDs from the earlier copy, so there is no need to change the model or the sampler.
    return prompt[:index] + [*prompt[-3:], *answer] + prompt[index + 7:]


def regular_case(binary, env, rng, length, case):
    prompts = [[rng.randrange(8, 320) for _ in range(length)] for _ in range(16)]
    typed = {
        "accept": lambda m: m["accepted_drafts"] >= 3 and not m["forward_lookup_replays"],
        "reject": lambda m: not m["accepted_drafts"] and m["forward_lookup_rejections"] > 0,
        "partial": lambda m: m["accepted_drafts"] > 0 and m["forward_lookup_rejections"] > 0,
    }
    for _ in range(4):
        rows = serve(binary, env, [(ids, 9) for ids in prompts])
        candidates = []
        for prompt, (answer, _) in zip(prompts, rows):
            if len(answer) < 5:
                continue
            draft = list(answer[:4])
            if case == "reject":
                draft[1] = (draft[1] + 1) % 320
            elif case == "partial":
                draft[2] = (draft[2] + 1) % 320
            candidates.append(place_draft(prompt, draft, 7))
        if not candidates:
            break
        for prompt, (_, metrics) in zip(candidates, compare(binary, env, [(p, 9) for p in candidates])):
            if not typed[case](metrics):
                continue
            if case == "accept":
                (_, short), = compare(binary, env, [(prompt, 2)])
                if short["accepted_drafts"] != 1:
                    continue
            return prompt
        prompts = candidates
    raise AssertionError(f"tiny fixture produced no observable {case} case")


def eos_case(binary, env, stops):
    rng = random.Random(9217)
    prompts = [[rng.randrange(8, 320) for _ in range(40)] for _ in range(128)]
    candidates = []
    for prompt, (answer, _) in zip(prompts, serve(binary, env, [(p, 4) for p in prompts])):
        if len(answer) >= 2 and answer[-1] in stops:
            draft = [*answer, *([74] * (4 - len(answer)))]
            candidates.extend(place_draft(prompt, draft, i) for i in range(12))
    for prompt, (answer, m) in zip(candidates, compare(binary, env, [(p, 9) for p in candidates])):
        if (2 <= len(answer) <= 4 and answer[-1] in stops and m["forward_lookup_trials"] == 1
                and m["forward_lookup_replays"] == 1 and not m["forward_lookup_rejections"]
                and m["accepted_drafts"] == len(answer) - 1):
            return prompt
    raise AssertionError("tiny fixture produced no accepted EOS draft")


def check(binary, scratch):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("MODEL_", "QWEN_"))} | SETTINGS
    info = json.loads(runtime(binary, ["info"], env))
    assert info["qsa"] and info["vocab_size"] == 320 and info["context_limit"] >= 154, info
    stops = set(info["stop_ids"])

    rng = random.Random(67)
    ids = [rng.randrange(8, 320) for _ in range(154)]
    for qsa in ("0", "1"):
        for prefix in (31, 126):
            sums = {
                responses(runtime(binary, ["bench", str(prefix)],
                                  env | {"MODEL_BENCH_STEP": str(T), "MODEL_QSA": qsa}, encoded(ids)))[0][1]["bench_checksum"]
                for T in (1, 2, 4, 8)
            }
            assert len(sums) == 1, (qsa, prefix, sums)

    good = regular_case(binary, env, rng, 125, "accept")
    bad = regular_case(binary, env, rng, 127, "reject")
    partial = regular_case(binary, env, rng, 126, "partial")
    eos = eos_case(binary, env, stops)
    cases = [(good, 9), (bad, 9), (partial, 9), (good, 2), (eos, 9), (good, 9)]
    rows = compare(binary, env, cases)
    good_m, bad_m, partial_m, limit_m, eos_m, last_m = (m for _, m in rows)
    assert rows[0][0] == rows[-1][0] and good_m["accepted_drafts"] == last_m["accepted_drafts"]
    assert good_m["accepted_drafts"] >= 3 and good_m["forward_lookup_replays"] == 0
    assert bad_m["forward_lookup_rejections"] and bad_m["forward_lookup_replays"]
    assert partial_m["accepted_drafts"] and partial_m["forward_lookup_rejections"] and partial_m["forward_lookup_replays"]
    assert len(rows[3][0]) == 2 and limit_m["accepted_drafts"] == 1 and limit_m["forward_lookup_replays"] == 1
    assert rows[4][0][-1] in stops and eos_m["forward_lookup_replays"] == 1 and not eos_m["forward_lookup_rejections"]
    assert all(m["reused_tokens"] == 0 and m["forward_lookup_depth"] == 3 for _, m in rows)
    generated = responses(runtime(binary, ["generate", "9"], env | {"MODEL_DRAFT": "3"}, encoded(good)))
    assert generated[0][0] == rows[0][0] and generated[0][1]["accepted_drafts"] >= 3

    with tempfile.TemporaryDirectory(dir=scratch, prefix="lookup-kv-") as disk:
        for policy in ({"MODEL_KV": "5"}, {"MODEL_KV": "5", "MODEL_KV_SPILL": disk},
                       {"MODEL_DELTANET_DIRECT_TOKENS": "1"}, {"MODEL_PRESSURE": "warn@128"}):
            (_, fallback), = compare(binary, env | policy, [(good, 9)])
            assert fallback["forward_lookup_trials"] == 0
            if "MODEL_PRESSURE" in policy:
                assert fallback["forward_lookup_declined"] > 0
            else:
                assert fallback["forward_lookup_depth"] == 0
        assert not list(Path(disk).iterdir())
    print("Forward-only lookup: logit parity, acceptance, rejection, EOS, limit, reset and serial fallbacks passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    check(args.binary.resolve(), args.scratch)
