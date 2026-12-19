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
    "MODEL_DRAFT": "0", "MODEL_GENERATED_Q4": "0", "MODEL_PREFETCH": "0", "MODEL_SME_DECODE": "0",
    "MODEL_PLE_PREFETCH": "0", "MODEL_BENCH_VERIFY_CHECK": "1",
}


def encoded(ids):
    return " ".join(map(str, (len(ids), *ids))).encode("ascii") + b"\n"


def runtime(binary, args, env, data=b"", *, timeout=60):
    child = subprocess.run([binary, *args], input=data, env=env, capture_output=True, timeout=timeout)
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


def logit_checksum(binary, env, prefix, data, step):
    [(tokens, metrics)] = responses(runtime(binary, ["bench", str(prefix)],
                                            env | {"MODEL_BENCH_STEP": str(step)}, data))
    assert not tokens
    return metrics["bench_checksum"]


def serve(binary, env, cases, *, timeout=60):
    data = b"".join(f"generate {limit} ".encode("ascii") + encoded(ids) for ids, limit in cases)
    rows = responses(runtime(binary, ["serve"], env, data, timeout=timeout))
    assert len(rows) == len(cases)
    return rows


def compare(binary, env, cases, depth=3):
    control = serve(binary, env, cases)
    lookup = serve(binary, env | {"MODEL_DRAFT": str(depth)}, cases)
    assert [tokens for tokens, _ in lookup] == [tokens for tokens, _ in control]
    return lookup


def place_draft(prompt, answer, index):
    # The first generated ID completes this suffix. Lookup sees the following three
    # IDs from the earlier copy, so there is no need to change the model or the sampler.
    return prompt[:index] + [*prompt[-3:], *answer] + prompt[index + 7:]


def regular_case(binary, env, rng, length, case, depth=3, boundary=False, vocabulary=320, stats="forward_lookup"):
    prompts = [[rng.randrange(8, vocabulary) for _ in range(length)] for _ in range(192 if boundary else 16)]
    rejection = stats + "_rejections"
    typed = {
        "accept": lambda m: m["accepted_drafts"] >= depth and not m[rejection],
        "reject": lambda m: not m["accepted_drafts"] and m[rejection] > 0,
        "partial": lambda m: m["accepted_drafts"] > 0 and m[rejection] > 0,
    }
    for _ in range(4):
        rows = serve(binary, env, [(ids, 9) for ids in prompts])
        candidates = []
        for prompt, (answer, _) in zip(prompts, rows):
            if len(answer) < 5:
                continue
            draft = list(answer[:4])
            if case == "reject":
                draft[1] = (draft[1] + 1) % vocabulary
            elif case == "partial":
                draft[2] = (draft[2] + 1) % vocabulary
            candidates.append(place_draft(prompt, draft, 7))
        if not candidates:
            break
        for prompt, (_, metrics) in zip(candidates, compare(binary, env, [(p, 9) for p in candidates], depth)):
            if not typed[case](metrics):
                continue
            if boundary and (metrics[stats + "_trials"] != 1 or metrics[stats + "_kv_crossings"] != 1):
                continue
            if case == "accept":
                (_, short), = compare(binary, env, [(prompt, 2)], depth)
                if short["accepted_drafts"] != 1:
                    continue
            return prompt
        prompts = candidates
    raise AssertionError(f"tiny fixture produced no observable {case} case")


def eos_case(binary, env, stops, depth=3):
    rng = random.Random(9217)
    prompts = [[rng.randrange(8, 320) for _ in range(40)] for _ in range(128)]
    candidates = []
    for prompt, (answer, _) in zip(prompts, serve(binary, env, [(p, depth + 1) for p in prompts])):
        if len(answer) >= 2 and answer[-1] in stops:
            draft = [*answer, *([74] * (4 - len(answer)))]
            candidates.extend(place_draft(prompt, draft, i) for i in range(12))
    for prompt, (answer, m) in zip(candidates, compare(binary, env, [(p, 9) for p in candidates], depth)):
        if (2 <= len(answer) <= depth + 1 and answer[-1] in stops and m["forward_lookup_trials"] == 1
                and m["forward_lookup_replays"] == 1 and not m["forward_lookup_rejections"]
                and m["accepted_drafts"] == len(answer) - 1):
            return prompt
    raise AssertionError("tiny fixture produced no accepted EOS draft")


def rejected_copy(binary, env, good, accepted, depth):
    # Keep the suffix and the rest of a known accepting prompt. Change only the
    # copied draft ID after the repeated 4-gram placed by regular_case.
    offset = 11 + accepted
    candidates = [good[:offset] + [(good[offset] + n) % 320] + good[offset + 1:] for n in range(1, 17)]
    for prompt, (_, m) in zip(candidates, compare(binary, env, [(p, 9) for p in candidates], depth)):
        if (m["accepted_drafts"] == accepted and m["forward_lookup_rejections"] == 1
                and m["forward_lookup_trials"] == m["forward_lookup_kv_crossings"] == 1):
            return prompt
    raise AssertionError(f"no rejected copy after {accepted} accepted drafts")


def check_compact(binary, env, context, stops, scratch):
    # This fixture has two 32-wide KV heads and one positional state. Its FP16 ring is
    # 32 KiB and each record is 17,664 bytes. Keep the prefill hot and force the next group to spill.
    prefix = 254 if context >= 282 else 126
    hot = "72K" if prefix == 254 else "64K"
    depth = 2
    for qsa in ("0", "1"):
        rng = random.Random(1603)
        ram = env | {"MODEL_KV": "5", "MODEL_QSA": qsa, "MODEL_DELTANET_DIRECT_TOKENS": "3"}
        good = regular_case(binary, ram, rng, prefix, "accept", depth, boundary=True)
        reject = rejected_copy(binary, ram, good, 0, depth)
        partial = rejected_copy(binary, ram, good, 1, depth)
        eos = eos_case(binary, ram, stops, depth)
        cases = [(good, 9), (reject, 9), (partial, 9), (good, 2), (eos, 9), (good, 9)]
        raw_ids = encoded([rng.randrange(8, 320) for _ in range(prefix + 17)])
        with tempfile.TemporaryDirectory(dir=scratch, prefix="lookup-kv-") as disk:
            spill = ram | {"MODEL_KV_SPILL": disk, "MODEL_KV_SPILL_RAM": hot}
            reference = compare(binary, ram, cases, depth)
            spilled = compare(binary, spill, cases, depth)
            for policy, rows in ((ram, reference), (spill, spilled)):
                assert [tokens for tokens, _ in rows] == [tokens for tokens, _ in reference]
                repaired = compare(binary, policy | {"MODEL_DRAFT_REPAIR": "1"}, cases, depth)
                for (a, old), (b, new) in zip(rows, repaired):
                    assert a == b and not new["forward_lookup_replays"]
                    assert new["forward_lookup_repairs"] == old["forward_lookup_replays"]
                m = [metrics for _, metrics in rows]
                assert all(row["forward_lookup_depth"] == depth and row["reused_tokens"] == 0 for row in m)
                assert m[0]["accepted_drafts"] == depth and m[0]["forward_lookup_replays"] == 0
                assert m[1]["forward_lookup_rejections"] == m[1]["forward_lookup_replays"] == 1
                assert m[1]["accepted_drafts"] == 0
                assert m[2]["accepted_drafts"] == m[2]["forward_lookup_rejections"] == m[2]["forward_lookup_replays"] == 1
                assert all(row["forward_lookup_trials"] == row["forward_lookup_kv_crossings"] == 1 for row in m[:3])
                assert m[3]["accepted_drafts"] == m[3]["forward_lookup_replays"] == 1
                assert rows[4][0][-1] in stops and m[4]["forward_lookup_replays"] == 1 and not m[4]["forward_lookup_rejections"]
                assert rows[0][0] == rows[-1][0]
                draft_on = policy | {"MODEL_DRAFT": str(depth)}
                generated = responses(runtime(binary, ["generate", "9"], draft_on, encoded(good)))
                assert generated[0][0] == rows[0][0] and generated[0][1]["forward_lookup_kv_crossings"] == 1
                if policy is spill:
                    assert all(row["kv_spill"]["write_bytes"] > 0 for row in m[:3])
                    assert any(row["kv_spill"]["read_bytes"] > 0 for row in m[:3])
            checksums = {logit_checksum(binary, policy, prefix, raw_ids, T)
                         for policy in (ram, spill) for T in (1, 3)}
            assert len(checksums) == 1, (qsa, prefix, checksums)
            assert not list(Path(disk).iterdir())
    print(f"Compact lookup: depth 2 KV5 RAM/disk parity across position {prefix + 2}, QSA off and on.")


def check_legacy_disk(binary, scratch):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("MODEL_", "QWEN_"))} | SETTINGS
    ram = env | {"MODEL_KV": "5", "MODEL_QSA": "0"}
    info = json.loads(runtime(binary, ["info"], ram))
    assert info["legacy_lookup_disk5_available"] and not info["forward_lookup_available"], info
    assert info["vocab_size"] == 300 and info["context_limit"] >= 400, info
    # The retained tiny Inkling has five full KV states, 48-position window rings,
    # and 32-position convolution rings. All three group/ring boundaries meet at 384.
    prefix = 382
    rng = random.Random(1603)
    with tempfile.TemporaryDirectory(dir=scratch, prefix="lookup-kv-") as disk:
        # 80 KiB of FP16 rings plus 15 records, three full KV groups per state.
        spill = ram | {"MODEL_KV_SPILL": disk, "MODEL_KV_SPILL_RAM": "220K"}
        partial, bad = (regular_case(binary, spill, rng, prefix, case, 2, boundary=True,
                                     vocabulary=300, stats="disk_lookup")
                        for case in ("partial", "reject"))
        cases = [(partial, 9), (bad, 9), (partial, 2), (partial, 9)]
        rows = compare(binary, spill, cases, depth=2)
        control = serve(binary, ram, cases)
        assert [tokens for tokens, _ in rows] == [tokens for tokens, _ in control]
        assert rows[0][0] == rows[-1][0]
        metrics = [m for _, m in rows]
        assert all(m["reused_tokens"] == 0 and m["disk_lookup_depth"] == 2 for m in metrics)
        assert all(m["disk_lookup_trials"] == m["disk_lookup_kv_crossings"] == 1 for m in metrics[:2])
        assert [m["accepted_drafts"] for m in metrics] == [1, 0, 1, 1]
        assert [m["disk_lookup_rejections"] for m in metrics] == [1, 1, 0, 1]
        assert all(m["kv_spill"]["write_bytes"] > 0 and m["kv_spill"]["read_bytes"] > 0 for m in metrics[:2])
        generated = responses(runtime(binary, ["generate", "9"], spill | {"MODEL_DRAFT": "2"}, encoded(bad)))
        assert generated[0][0] == rows[1][0] and generated[0][1]["disk_lookup_rejections"] == 1
        raw_ids = encoded([rng.randrange(8, 300) for _ in range(prefix + 11)])
        checksums = {logit_checksum(binary, policy, prefix, raw_ids, T)
                     for policy in (ram, spill) for T in (1, 3)}
        assert len(checksums) == 1, checksums
        assert not list(Path(disk).iterdir())
    print("Classic disk lookup: depth 2 Inkling accept/reject parity across the KV and loop ring boundaries.")


def check(binary, scratch):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("MODEL_", "QWEN_"))} | SETTINGS
    info = json.loads(runtime(binary, ["info"], env))
    assert info["qsa"] and info["vocab_size"] == 320 and info["context_limit"] >= 154, info
    assert info["forward_lookup_available"] and info["forward_lookup_kv_formats"] & 0x21 == 0x21, info
    assert info["forward_lookup_disk5_available"], info
    stops = set(info["stop_ids"])

    rng = random.Random(67)
    ids = [rng.randrange(8, 320) for _ in range(154)]
    for qsa in ("0", "1"):
        for prefix in (31, 126):
            sums = {logit_checksum(binary, env | {"MODEL_QSA": qsa}, prefix, encoded(ids), T) for T in (1, 2, 4, 8)}
            assert len(sums) == 1, (qsa, prefix, sums)

    good = regular_case(binary, env, rng, 125, "accept")
    bad = regular_case(binary, env, rng, 127, "reject")
    partial = regular_case(binary, env, rng, 126, "partial")
    eos = eos_case(binary, env, stops)
    cases = [(good, 9), (bad, 9), (partial, 9), (good, 2), (eos, 9), (good, 9)]
    rows = compare(binary, env, cases)
    cpu_env = env | {"MODEL_PREFILL": "cpu", "MODEL_SME_DECODE": "0", "MODEL_SME_TOKENS": "16",
                     "MODEL_DRAFT_REPAIR": "1"}
    cpu_rows = compare(binary, cpu_env, cases)
    assert all(m["forward_lookup_depth"] == 3 for _, m in cpu_rows)
    assert any(m["forward_lookup_trials"] for _, m in cpu_rows)
    repaired = compare(binary, env | {"MODEL_DRAFT_REPAIR": "1"}, cases)
    for (a, old), (b, new) in zip(rows, repaired):
        assert a == b and not new["forward_lookup_replays"]
        assert new["forward_lookup_repairs"] == old["forward_lookup_replays"]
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

    for policy in ({"MODEL_KV": "1"}, {"MODEL_DELTANET_DIRECT_TOKENS": "1"}, {"MODEL_PRESSURE": "warn@128"}):
        (_, fallback), = compare(binary, env | policy, [(good, 9)])
        assert fallback["forward_lookup_trials"] == 0
        if "MODEL_PRESSURE" in policy:
            assert fallback["forward_lookup_declined"] > 0
        else:
            assert fallback["forward_lookup_depth"] == 0
    check_compact(binary, env, info["context_limit"], stops, scratch)
    print("Forward-only lookup: logit parity, acceptance, rejection, EOS, limit, reset and serial fallbacks passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--legacy-disk", action="store_true", help="use the three-pass Inkling fixture")
    args = parser.parse_args()
    (check_legacy_disk if args.legacy_disk else check)(args.binary.resolve(), args.scratch)
