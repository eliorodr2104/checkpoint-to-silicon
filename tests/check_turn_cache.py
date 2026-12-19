"""Integration probe for disk5 on a recurrent MoE link with QSA and a counted code prompt."""
import argparse
import json
import os
from pathlib import Path
import tempfile

from check_forward_lookup import runtime, serve


def check_compact_head(binary, env, ids):
    if not json.loads(runtime(binary, ["info"], env)).get("compact_greedy_q4"):
        return
    with tempfile.TemporaryDirectory(dir=env["MODEL_KV_SPILL"]) as tmp:
        dump = Path(tmp) / "logits"
        flags = env | dict(MODEL_REUSE="aligned", MODEL_ALIGNED_PREFIX="auto", MODEL_HEAD_GREEDY="1")
        cases = [(ids[:144], 6), (ids[:148], 6)]
        ref = serve(binary, flags | dict(MODEL_DUMP_LOGITS=str(dump)), cases, timeout=180)
        got = serve(binary, flags, cases, timeout=180)
        assert dump.stat().st_size and not any(m.get("compact_head_calls") for _, m in ref)
        assert [x for x, _ in ref] == [x for x, _ in got]
        assert [m["reused_tokens"] for _, m in got] == [0, 128]
        # Neither saving nor restoring a prefix should project its intermediate logits.
        assert all(m["compact_head_calls"] == len(tokens) for tokens, m in got)


def check_prefix(binary, env, ids):
    # The checkpoint is inside a KV group and the first prompt crosses the group's end.
    changed = ids[:126] + [(ids[126]+1) % 1000] + ids[127:134]
    cases = [(ids[:134], 3), (changed, 3), (changed, 3), (ids[:126], 3), (ids[1:135], 3)]
    full_bytes = None
    for half in ("0", "1"):
        flags = env | dict(MODEL_REUSE="turn", MODEL_TURN_PREFIX="126", MODEL_TURN_FP16=half)
        rows = serve(binary, flags, cases, timeout=240)
        assert [m["reused_tokens"] for _, m in rows] == [0, 126, 134, 0, 0]
        checkpoints = [m["turn_cache"] for _, m in rows]
        assert [m["prefix"] for m in checkpoints] == [126, 126, 126, 0, 126]
        assert all(m["fp16"] == (half == "1") for m in checkpoints)
        assert all(m["prefix_bytes"] == m["bytes"] for m in checkpoints if m["prefix"])
        if half == "0":
            # Compare the same block shapes, including for the last partial group.
            cold = serve(binary, flags, [cases[1]], timeout=120)
            assert rows[1][0] == rows[2][0] == cold[0][0]
            full_bytes = checkpoints[0]["bytes"]
        else:
            assert 0 < checkpoints[0]["bytes"] < full_bytes
    print("prefix, branch, exact-length fallback and FP16 checkpoint passed", flush=True)


def check_aligned_prefix(binary, env, ids):
    # At 256 the compact ring still holds the first group in FP16. At 270 it
    # must be read as codes. At 385 the cutoff changes again, invalidating reuse.
    seq = (ids * 4)[:514]
    edit = seq[:256] + [(seq[256] + 1) % 1000] + seq[257:272]
    cases = [(seq[:270], 3), (edit, 3), (seq[:385], 3), (seq[:514], 3)]
    with tempfile.TemporaryDirectory(dir=env["MODEL_KV_SPILL"]) as tmp:
        cold, split = Path(tmp)/"cold", Path(tmp)/"split"
        ref = serve(binary, env | dict(MODEL_REUSE="0", MODEL_DUMP_LOGITS=str(cold)), cases, timeout=300)
        flags = env | dict(MODEL_REUSE="aligned", MODEL_ALIGNED_PREFIX="256", MODEL_TURN_FP16="1")
        got = serve(binary, flags | dict(MODEL_DUMP_LOGITS=str(split)), cases, timeout=300)
        assert [m["reused_tokens"] for _, m in got] == [0, 256, 0, 0]
        assert [m["turn_cache"]["prefix"] for _, m in got] == [256, 256, 256, 0]
        assert not any(m["turn_cache"]["fp16"] for _, m in got)
        assert cold.stat().st_size and cold.read_bytes() == split.read_bytes()
        assert [x for x, _ in ref] == [x for x, _ in got]
        # A chunked DeltaNet scan must not be split into two separate passes.
        skipped = serve(binary, flags | dict(MODEL_DELTANET_DIRECT_TOKENS="8"), cases[:1], timeout=120)
        assert skipped[0][1]["turn_cache"]["prefix"] == 0
    print("aligned prefix, logits, cutoff invalidation and chunked fallback passed", flush=True)


def check(binary, prompt, memory):
    n, *ids = map(int, prompt.read_text().split())
    assert n == len(ids) and n >= 148
    env = {k: v for k, v in os.environ.items() if not k.startswith(("MODEL_", "QWEN_"))}
    with tempfile.TemporaryDirectory(dir=prompt.parent) as disk:
        env.update(MODEL_MEMORY=memory, MODEL_KV="5", MODEL_KV_SPILL=disk, MODEL_KV_SPILL_RAM="3M",
                   MODEL_PREFILL="neon", MODEL_DECODE="cpu", MODEL_DRAFT="0", MODEL_PREFETCH="0", MODEL_SKIP="0")
        for qsa in ("0", "1"):
            env["MODEL_QSA"] = qsa
            check_compact_head(binary, env, ids)
            check_prefix(binary, env, ids)
            check_aligned_prefix(binary, env, ids)
            # Cross a group during decode, then restore the incomplete group and overwrite it.
            base = ids[:126]
            first = (base, 8)
            other = (ids[1:127], 4)
            expected = serve(binary, env | dict(MODEL_REUSE="0"), [first, other])
            short = serve(binary, env | dict(MODEL_REUSE="aligned"), [first, first, (ids[:144], 4)])
            assert [m["reused_tokens"] for _, m in short] == [0, 126, 0]
            assert short[0][0] == short[1][0] == expected[0][0]
            answer = list(expected[0][0])
            assert len(answer) == 8
            edit = base + [(answer[0]+1) % 1000] + ids[127:144]
            rows = serve(binary, env | dict(MODEL_REUSE="turn"),
                         [first, first, (edit, 4), (edit + [1 + (ids[144] % 1000)] + ids[145:148], 4), other])
            assert [m["reused_tokens"] for _, m in rows] == [0, 126, 126, 144, 0]
            assert rows[0][0] == rows[1][0] == tuple(answer) and rows[-1][0] == expected[-1][0]
            assert rows[0][1]["kv_spill"]["write_bytes"] and rows[1][1]["kv_spill"]["read_bytes"]
            assert rows[1][1]["turn_cache"]["restore_ms"] > 0
            direct = serve(binary, env | dict(MODEL_REUSE="turn"), [first, (base + answer + ids[:5], 4)])
            assert direct[-1][1]["reused_tokens"] == 133
            assert not list(Path(disk).iterdir())
            print("turn, QSA", qsa, "replay, edit, invalidation, append and disk I/O passed", flush=True)
        env["MODEL_QSA"] = "0"
        prefix = (ids * (1024 // n + 1))[:1024]
        cases = [(prefix + ids[:17], 4), (prefix + ids[1:23], 4)]
        expected = serve(binary, env | dict(MODEL_REUSE="0"), cases, timeout=180)
        actual = serve(binary, env | dict(MODEL_REUSE="aligned"), cases, timeout=180)
        assert [m["reused_tokens"] for _, m in actual] == [0, 1024]
        assert [x for x, _ in actual] == [x for x, _ in expected]
        assert not list(Path(disk).iterdir())
        print("aligned block matched cold greedy output")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("prompt", type=Path)
    parser.add_argument("--memory", default="3G")
    check(**vars(parser.parse_args()))
