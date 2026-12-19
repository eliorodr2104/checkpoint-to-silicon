"""Integration check for a QSA addendum with DFlash and a reordered vocabulary.

Pass a real link and a counted prompt of at least 126 tokens that yields a fork.
The same input exercises the packed tree, request reset and KV5 lazy fallback.
"""
import argparse
import os
import tempfile
from pathlib import Path

from check_forward_lookup import SETTINGS, serve


def check_dflash_reuse(binary, spill, ids):
    base = ids[:126]
    edited = base[:96] + [(base[96]+1) % 1000] + base[97:]
    cases = [(base, 1), (base, 8), (base, 8), (edited, 8), (ids[1:127], 8)]
    common = spill | dict(MODEL_PREFILL="neon", MODEL_DELTANET_DIRECT_TOKENS="256")
    cold = serve(binary, common, cases, timeout=180)
    draft = common | dict(MODEL_DRAFT="2", MODEL_DFLASH="1", MODEL_DRAFT_REPAIR="1",
                          MODEL_DFLASH_FUSED="1", MODEL_DFLASH_ROWS="16384", MODEL_VERIFY_FIXED="auto")
    aligned = draft | dict(MODEL_REUSE="aligned", MODEL_ALIGNED_PREFIX="96")
    got = serve(binary, aligned, cases, timeout=180)
    assert [x for x, _ in got] == [x for x, _ in cold]
    assert [m["reused_tokens"] for _, m in got] == [0, 126, 126, 96, 0]
    assert [m["dflash_reused_kv"] for _, m in got] == [0, 0, 126, 96, 0]
    assert all(m["forward_lookup_trials"] for _, m in got[1:])
    # Compare proposal quality too. A greedy verifier can mask stale draft rows.
    ref = serve(binary, draft, cases[1:], timeout=180)
    for (tokens, m), (expected, control) in zip(got[1:], ref):
        assert tokens == expected
        for key in ("dflash_proposed", "accepted_drafts", "forward_lookup_trials", "forward_lookup_rejections"):
            assert m[key] == control[key], (key, m[key], control[key])
    # Auto picks a full group, then invalidates it when the cold KV cutoff moves.
    seq = ids * 3
    edit = seq[:128] + [(seq[128]+1) % 1000] + seq[129:146]
    cases = [(seq[:144], 4), (edit, 4), (seq[:270], 4), (seq[:272], 4)]
    with tempfile.TemporaryDirectory(dir=spill["MODEL_KV_SPILL"]) as tmp:
        cold, split = Path(tmp)/"cold", Path(tmp)/"split"
        flags = dict(MODEL_DELTANET_DIRECT_TOKENS="512", MODEL_QSA="1")
        ref = serve(binary, common | flags | dict(MODEL_DUMP_LOGITS=str(cold)), cases, timeout=240)
        auto = aligned | flags | dict(MODEL_ALIGNED_PREFIX="auto", MODEL_DFLASH_KV16="0",
                                      MODEL_DFLASH_PIPELINE="1", MODEL_DUMP_LOGITS=str(split))
        got = serve(binary, auto, cases, timeout=240)
        assert [x for x, _ in ref] == [x for x, _ in got]
        assert cold.stat().st_size and cold.read_bytes() == split.read_bytes()
        assert [m["turn_cache"]["prefix"] for _, m in got] == [128, 128, 256, 256]
        assert [m["reused_tokens"] for _, m in got] == [0, 128, 0, 256]
        for _, m in got:
            assert m["dflash_reused_kv"] == m["reused_tokens"]
            assert m["dflash_timing"]["prefill_rows"] == m["prompt_tokens"] - m["reused_tokens"]
    print("disk5 aligned DFlash reused pending features, prompt KV and edited prefix, then invalidated both")


def check(binary, prompt, memory, disk_only=False):
    ids = list(map(int, prompt.read_text().split()))
    assert ids[0] == len(ids)-1 and ids[0] >= 126
    cases = [(ids[1:127], 8), (ids[1:127], 3)]
    clean = {k: v for k, v in os.environ.items() if not k.startswith("MODEL_")}
    env = clean | SETTINGS | dict(MODEL_MEMORY=memory, MODEL_THREADS="4", MODEL_SPIN_US="0",
                                  MODEL_PREFILL="cpu", MODEL_SME_TOKENS="16", MODEL_REUSE="0",
                                  MODEL_DFLASH_KV16="1", MODEL_DFLASH_FAST="1", MODEL_EXPERT_READY="1")
    # Force cold groups onto disk even on a short request. Keep the CPU control on the same store.
    with tempfile.TemporaryDirectory(dir=prompt.parent) as disk:
        spill = env | dict(MODEL_KV="5", MODEL_KV_SPILL=disk, MODEL_KV_SPILL_RAM="3M", MODEL_QSA="0")
        cases_disk = [(ids[1:127], 18), (ids[1:127], 3)]
        expected = serve(binary, spill, cases_disk)
        draft = spill | dict(MODEL_DRAFT="2", MODEL_DFLASH="1", MODEL_DRAFT_REPAIR="1", MODEL_VERIFY_SHARE="1",
                             MODEL_HEAD_GREEDY="1", MODEL_DFLASH_FUSED="1", MODEL_DFLASH_ROWS="16384")
        actual = serve(binary, draft | dict(MODEL_DFLASH_AUTO="1", MODEL_VERIFY_FIXED="1",
                                           MODEL_DFLASH_AUDIT="1", MODEL_WEIGHT_RESIDENCY="1"), cases_disk)
        assert [x for x, _ in actual] == [x for x, _ in expected]
        first, second = [m for _, m in actual]
        assert first["kv_spill"]["write_bytes"] and first["kv_spill"]["read_bytes"]
        assert first["forward_lookup_trials"] and first["dflash_auto"]["plain"] >= 2
        a = first["dflash_audit"]
        assert 0 < a["judged"] and a["selected"] <= a["top16"] <= a["judged"]
        depths = a["by_depth"]
        assert sum(d["n"] for d in depths) == a["judged"]
        assert sum(d["hits_pct_0_50_100_150_200"][2] for d in depths) == a["selected"]
        assert sum(d["hits_pct_0_50_100_150_200"][0] for d in depths) == a["raw"]
        assert a["raw"] <= a["top16"] and first["weight_pages"]["head"]["total"]
        assert second["dflash_auto"]["plain"] == 2 and not second["dflash_audit"]["judged"]
        predicted = serve(binary, draft | dict(MODEL_DFLASH_AUTO="2", MODEL_VERIFY_FIXED="auto"), cases_disk)
        assert [x for x, _ in predicted] == [x for x, _ in expected]
        first, second = [m for _, m in predicted]
        assert sum(first["verify_batch"]["kernel_steps"]) == first["forward_lookup_trials"] > 0
        assert second["verify_batch"]["kernel_steps"] == [0, 0]
        assert second["dflash_auto"] == dict(plain=2, pauses=0, probes=0)
        limited = serve(binary, draft | dict(MODEL_DFLASH_AUTO="3", MODEL_VERIFY_FIXED="auto"),
                        [cases_disk[0], (ids[1:127], 4)])
        assert limited[0][0] == expected[0][0] and limited[1][0] == expected[0][0][:4]
        assert limited[0][1]["forward_lookup_trials"] > 0
        # Two CPU probes and one plain final step. No draft can save work at the output limit.
        assert not limited[1][1]["forward_lookup_trials"]
        reads = limited[0][1]["dflash_reads"]
        assert 0 <= reads["rejected_bytes"] <= reads["cold_bytes"] and reads["cold_bytes"]
        assert limited[1][1]["dflash_reads"] == dict(pauses=0, tail_cuts=1, cold_bytes=0, rejected_bytes=0)
        check_dflash_reuse(binary, spill, ids[1:])
        assert not list(Path(disk).iterdir())
        print("disk5 matched greedy generation with cold reads and writes, adaptive probes reset")
    if disk_only:
        return
    for kv in ("0", "5"):
        env["MODEL_KV"] = kv
        expected = serve(binary, env, cases)
        actual = serve(binary, env | dict(MODEL_DRAFT="2", MODEL_DFLASH="1", MODEL_DRAFT_REPAIR="1",
                                         MODEL_DFLASH_TREE="2", MODEL_HEAD_GREEDY="1", MODEL_DFLASH_FUSED="1",
                                         MODEL_DFLASH_ROWS="16384", MODEL_VERIFY_FIXED="1", MODEL_VERIFY_SHARE="1"), cases)
        assert [x for x, _ in actual] == [x for x, _ in expected]
        forks = branches = crossings = 0
        for tokens, metrics in actual:
            v, p = metrics["verify_batch"], metrics["dflash_policy"]
            assert not metrics["forward_lookup_declined"] and len(tokens) >= 3
            assert 0 < v["direct"] <= v["routes"] and 0 < v["unique"] < v["routes"]
            assert v["alternate"] <= v["parallel"] <= p["branches"]
            assert 4*v["parallel"] <= p["verified"]
            forks += v["parallel"]
            branches += p["branches"]
            crossings += metrics["forward_lookup_kv_crossings"]
        assert branches and (forks if kv == "0" else not forks and crossings)
        print(f"KV{kv} matched greedy generation, {forks} packed forks, {crossings} compact crossings")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("prompt", type=Path)
    parser.add_argument("--memory", default="6G")
    parser.add_argument("--disk-only", action="store_true")
    args = parser.parse_args()
    check(args.binary, args.prompt, args.memory, args.disk_only)
