#!/usr/bin/env python3
"""Acceptance of the draft head per domain from `c2si mtp-accept` JSON lines (stdin or files).

Position t (decode region: from the last prompt token on) drafts token t+2 from (hidden t, ids[t+1]). A draft is
accepted when it equals the target's greedy token after ids[:t+2]. Only positions whose anchor ids[t+1] is the
target's own greedy token (target[t] == ids[t+1]) are what a decoding run produces; the rest are reported apart."""
import json, sys, collections

def rows(files):
    for f in files or ["-"]:
        for line in (sys.stdin if f == "-" else open(f)):
            if line.strip().startswith("{"): yield json.loads(line)

def main():
    s = collections.defaultdict(lambda: collections.Counter())
    for r in rows(sys.argv[1:]):
        ids, tgt, dr, P = r["ids"], r["target"], r["draft"], r["prompt"]
        c = s[r["label"]]
        for t in range(P - 1, len(ids) - 2):
            anchor = tgt[t] == ids[t + 1]
            acc = dr[t] == tgt[t + 1]
            c["n"] += 1; c["anchor"] += anchor
            c["acc_all"] += acc
            c["n_anchor"] += anchor; c["acc_anchor"] += anchor and acc
            c["acc_text"] += dr[t] == ids[t + 2]
    out = {}
    tot = collections.Counter()
    for k, c in sorted(s.items()):
        tot.update(c)
        out[k] = summary(c)
    out["all"] = summary(tot)
    print(json.dumps(out, indent=1))

def summary(c):
    n, na = c["n"], c["n_anchor"]
    return {"positions": n, "anchor_greedy_pct": round(100 * c["anchor"] / n, 1),
            "accept_pct_all": round(100 * c["acc_all"] / n, 1),
            "accept_pct_greedy_anchor": round(100 * c["acc_anchor"] / max(na, 1), 1),
            "draft_equals_text_pct": round(100 * c["acc_text"] / n, 1)}

if __name__ == "__main__": main()
