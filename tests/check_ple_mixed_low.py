#!/usr/bin/env python3
"""Lower the tiny Qwen4 fixture with mixed PLE widths (ternary to INT8), then compare the native runtime with the C reference.

Usage: check_ple_mixed_low.py C2SI FIXTURE EMPTY_SCRATCH_DIR
Generate FIXTURE with tools/make_tiny_qwen4.py --indexer-budget 512 --ngram-vocab-base 4001: the original 272-row table
fits one block at every width, so no width could save a byte. Needs about 1 GB of memory and a few minutes.
"""
import json, os, random, re, shutil, struct, subprocess, sys
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_layer_ple as lp
import check_layer_quant as q

cli, source, scratch = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve()
GROUP_ROWS = int(os.environ.get("E2E_GROUP", "3000"))  # 2, 3, 4, 6 and 8 blocks at ternary, INT3, INT4, INT6 and INT8


def run(command, row=b"", error=None, timeout=900):
    result = subprocess.run([str(c) for c in command], input=row, capture_output=True, timeout=timeout)
    if error is None:
        assert result.returncode == 0, (command[:4], result.stderr.decode(errors="replace")[-2000:])
    else:
        assert result.returncode == 1 and error.encode() in result.stderr, (error, result.returncode, result.stderr[-600:])
    return result.stdout


lp.run = q.run = run
os.environ.update(MODELC_THREADS="1", VECLIB_MAXIMUM_THREADS="1", MODELC_MOE_WEIGHTING="2", MODELC_MOE_PRIOR="64",
                  MODELC_TMPDIR=str(scratch))
pinned, digest = q.pinned, lp.digest
IDS = q.IDS

layout, manifest, shards, ple, bindings = q.stage_fixture(cli, source, scratch)
lower = [cli, "lower-stages", layout, manifest]
plan = scratch / "plan.json"
plan.write_bytes(run([*lower, "--plan-uniform", "4"]))

# Packed fits and the BF16 head source, as in tests/check_layer_quant.py
entries, previous = [], "-"
for stage in ("embed", 0, 1, 2, 3):
    out = scratch / f"q-{stage}"
    run(q.stage_command(cli, layout, manifest, plan, ple, bindings, stage, previous, out), row=IDS)
    entries.append(out / "receipt.json")
    previous = pinned(entries[-1])
carry, prev_receipt = "-", None
for stage in ("embed", 0, 1, 2, 3):
    d = scratch / f"bf16-{stage}"
    d.mkdir()
    data, receipt = d / "carry.f32", d / "receipt.json"
    receipt.write_bytes(run([cli, "apply-layer", layout, manifest, str(stage), "--memory", "1", "--calibrate", carry, data,
                             *(["--after", pinned(prev_receipt)] if prev_receipt else []), *(ple if stage == 1 else []),
                             *bindings[stage]], row=IDS))
    carry, prev_receipt = pinned(data), receipt
head = scratch / "q-head"
run(q.stage_command(cli, layout, manifest, plan, ple, bindings, "head", pinned(prev_receipt), head), row=IDS)
entries.append(head / "receipt.json")
ordered = ("\n".join(pinned(e) for e in entries) + "\n").encode()
deps = run([*lower, "--deps", "--ple-bundle"])
(scratch / "lower-fragments").mkdir()
operands = q.extract(cli, source, shards, deps, scratch / "lower-fragments")

bf16_receipt = json.loads(ple[2].read_bytes())
row_bytes, layers = bf16_receipt["row_bytes"], bf16_receipt["layers"]
print("table: row_bytes", row_bytes, "layers", [(l["layer"], l["rows"]) for l in layers], flush=True)


def lower_with(name, *extra):
    out = scratch / name
    raw = run([*lower, "--bits", pinned(plan), out, *ple, *extra, *operands], row=ordered)
    return out, json.loads(raw)


# CLI rejections happen before any output exists.
junk = scratch / "junk"
for spec, message in (("mixed:3.0", "below the all-INT4 size"), ("mixed:1.0:8:ternary", "below the all-ternary size"),
                      ("mixed:2.5:8:5", "expected 4, 6, 8 or mixed"), ("mixed:2.5:0", "GROUP_ROWS must be 1 to"),
                      ("mixed:2.5:8:3:x", "expected 4, 6, 8 or mixed"), ("mixed:20", "expected 4, 6, 8 or mixed"),
                      ("mixed:2.0:8:3", "below the all-INT3 size")):
    run([*lower, "--bits", pinned(plan), junk, *ple, "--ple-bits", spec, *operands], row=ordered, error=message)
    assert not junk.exists() and not list(scratch.glob("junk*")), spec
print("CLI rejections ok", flush=True)

base, base_receipt = lower_with("lower-bf16")
def floor_bits(minimum):
    spec = "mixed:0.5:%d" % GROUP_ROWS + (":" + minimum if minimum else "")
    result = subprocess.run([str(c) for c in [*lower, "--bits", pinned(plan), junk, *ple, "--ple-bits", spec, *operands]],
                            input=ordered, capture_output=True, timeout=900)
    assert result.returncode == 1
    return float(re.search(rb"size of ([0-9.e+-]+) bits", result.stderr).group(1))


FLOORS = {"4": floor_bits(None), "3": floor_bits("3"), "ternary": floor_bits("ternary")}
print("floors (bits per value, all-lowest width)", FLOORS, flush=True)
assert FLOORS["ternary"] < FLOORS["3"] < FLOORS["4"]
mid = lambda a, b, t: a + (b - a) * t
SPECS = {"m4_low": "mixed:%.4f:%d" % (FLOORS["4"] * 1.02, GROUP_ROWS),
         "m4_high": "mixed:%.4f:%d" % (FLOORS["4"] * 1.6, GROUP_ROWS),
         "m3": "mixed:%.4f:%d:3" % (mid(FLOORS["3"], FLOORS["4"], 0.5), GROUP_ROWS),
         "mt": "mixed:%.4f:%d:ternary" % (mid(FLOORS["ternary"], FLOORS["3"], 0.5), GROUP_ROWS),
         "mt_floor": "mixed:%.4f:%d:ternary" % (FLOORS["ternary"] * 1.001, GROUP_ROWS),
         "mt_wide": "mixed:%.4f:%d:ternary" % (mid(FLOORS["ternary"], FLOORS["4"] * 1.6, 0.6), GROUP_ROWS)}
lowered = {}
for name, spec in SPECS.items():
    out, record = lower_with(f"lower-{name}", "--ple-bits", spec)
    for f in ("weights.bin", "weights.bin.experts"):
        assert (out / f).read_bytes() == (base / f).read_bytes(), f
    mixed = record["ple_mixed"]
    assert record["files"]["weights.bin.ple"]["sha256"] == digest(out / "weights.bin.ple")
    assert sum(mixed["groups"].values()) > 0
    lowered[name] = (out, record)
    print(name, spec, json.dumps(mixed), "ple bytes", (out / "weights.bin.ple").stat().st_size, flush=True)
    # a rerun gives the same bytes
    again, again_record = lower_with(f"lower-{name}-again", "--ple-bits", spec)
    assert (again / "weights.bin.ple").read_bytes() == (out / "weights.bin.ple").read_bytes()
    shutil.rmtree(again)
# Calibration touch counts weigh the rows: the ids file is the calibration cohort and the receipt says so.
(scratch / "calibration.ids").write_bytes(IDS)
out, record = lower_with("lower-ids", "--ple-bits", SPECS["mt"], "--ple-ids", pinned(scratch / "calibration.ids"))
assert record["ple_mixed"]["importance"] == "calibration-touches" and record["ple_mixed"]["touches"] > 0
lowered["ids"] = (out, record)
run([*lower, "--bits", pinned(plan), junk, *ple, "--ple-bits", SPECS["mt"], "--ple-ids", "0" * 64 + ":" + str(scratch / "calibration.ids"),
     *operands], row=ordered, error="SHA-256 pin")
assert not junk.exists()
print("lower-stages mixed ok", flush=True)

# ---- independent Python encoder: every record of the written file, every block, the index -----------------------------
BLOCK = 16384
TAG = {"ternary": 7, "int3": 6, "int4": 3, "int6": 4, "int8": 2}
bf16_bytes = ple[3].read_bytes()


def f16(x):
    return struct.pack("<e", x)


def unf16(b):
    return struct.unpack("<e", b)[0]


def bf(b2):
    return struct.unpack("<f", b"\0\0" + b2)[0]


def pack_int(vals, bits):
    limit = (1 << (bits - 1)) - 1
    peak = max(abs(v) for v in vals)
    stored = f16(max(peak / limit, 2 ** -24)) if peak else f16(0.0)
    scale = unf16(stored)
    stream = 0
    for i, v in enumerate(vals):
        magnitude = round(min(limit, abs(v) / scale)) if scale else 0
        stream |= ((-magnitude if v < 0 else magnitude) & ((1 << bits) - 1)) << (i * bits)
    return stored + stream.to_bytes((len(vals) * bits + 7) // 8, "little")


def pack_ternary(vals):
    a = [abs(v) for v in vals]
    peak = max(a)
    s = 0.0
    for x in a:
        s += x
    s /= len(a)
    for _ in range(4 if s else 0):
        total, n = 0.0, 0
        for x in a:
            if x > s / 2:
                total += x
                n += 1
        s = total / n
    stored = f16(max(s, 2 ** -24)) if peak else f16(0.0)
    step = unf16(stored)
    digits = [(0 if v < 0 else 2) if step and abs(v) / step > 0.5 else 1 for v in vals]
    digits += [1] * (-len(digits) % 5)
    return stored + bytes(sum(d * 3 ** j for j, d in enumerate(digits[i:i + 5])) for i in range(0, len(digits), 5))


def pack(vals, name):
    return pack_ternary(vals) if name == "ternary" else pack_int(vals, int(name[3:]))


def record_bytes(name, count):
    return 2 + ((count + 4) // 5 if name == "ternary" else (count * int(name[3:]) + 7) // 8)


NAME = {v: k for k, v in TAG.items()}


def independent_table(path, receipt):
    data = path.read_bytes()
    width, offset, expected = row_bytes // 2, 0, bytearray()
    formats_seen = {}
    for layer in layers:
        rows = layer["rows"]
        assert data[offset:offset + 4] == b"PLMX"
        group_rows, groups = struct.unpack_from("<II", data, offset + 4)
        assert group_rows == int(receipt["ple_mixed"]["group_rows"]) and groups == -(-rows // group_rows)
        room = BLOCK - 4
        header_blocks = -(-(12 + groups) // room)
        formats = [data[offset + 12 + g] for g in range(min(groups, room - 12))]
        for b in range(1, header_blocks):  # the width map spills into later header blocks
            formats += list(data[offset + b * BLOCK: offset + b * BLOCK + min(groups - len(formats), room)])
        assert len(formats) == groups
        header = bytearray()
        meta = b"PLMX" + struct.pack("<II", group_rows, groups) + bytes(formats)
        for b in range(header_blocks):
            chunk = meta[b * room:(b + 1) * room]
            header += chunk + bytes(room - len(chunk)) + b"PL" + bytes((5, width))
        body = bytearray()
        for g, code in enumerate(formats):
            name = NAME[code]
            formats_seen[name] = formats_seen.get(name, 0) + 1
            rec = record_bytes(name, width)
            slots = room // rec
            first = g * group_rows
            n = min(group_rows, rows - first)
            for start in range(0, n, slots):
                block = bytearray()
                for r in range(first + start, first + min(n, start + slots)):
                    raw = bf16_bytes[layer["offset"] + r * row_bytes: layer["offset"] + (r + 1) * row_bytes]
                    block += pack([bf(raw[2 * i:2 * i + 2]) for i in range(width)], name)
                body += block + bytes(room - len(block)) + b"PL" + bytes((code, width))
        expected += header + body
        offset += len(header) + len(body)
    payload = bytes(expected)
    index = b"".join(sha256(payload[i:i + BLOCK]).digest() for i in range(0, len(payload), BLOCK))
    assert data == payload + index, "independent encoder disagrees with the written table"
    return formats_seen


for name, (out, record) in lowered.items():
    seen = independent_table(out / "weights.bin.ple", record)
    counts = {k: v for k, v in record["ple_mixed"]["groups"].items() if v}
    assert {k: v for k, v in seen.items()} == counts, (seen, counts)
    print("independent encoder matches", name, seen, flush=True)
print("independent Python encoder byte-identical to the written tables", flush=True)

# ---- native runtime on the linked tiny model vs the C reference (preview of the same plan) -----------------------------
PREVIEW_MODES = q.PREVIEW_MODES
rng = random.Random(11_718)
ROWS = int(os.environ.get("E2E_ROWS", "54"))
rows = [[rng.randrange(q.VOCAB) for _ in range(q.SEARCH_LENGTH)] for _ in range(ROWS)]
test_ids = q.encode_rows(rows)
ids = sha256(struct.pack("<7I", 1, 3, 5, 6, q.SEARCH_LENGTH, q.SEARCH_MASK, len(rows)))
for row in rows:
    ids.update(struct.pack("<512I", *row))
workload = scratch / "search.json"
(scratch / "calibration.ids").write_bytes(IDS)
workload.write_text(json.dumps(dict(kind="c2si-search-workload-v1", manifest_sha256=manifest, domain_mask=q.SEARCH_MASK,
                                    ids_sha256=ids.hexdigest(),
                                    readout_mask_sha256=sha256(struct.pack("<2I", 1, q.VOCAB) + b"\1" * q.VOCAB).hexdigest(),
                                    calibration_ids_sha256=json.loads(entries[0].read_bytes())["ids_sha256"])))
stages = ("embed", 0, 1, 2, 3, "readout")
commands = {}
for stage in stages:
    cmd = [cli, "apply-layer", layout, manifest, str(stage)]
    paged = ple if stage == 1 else []
    d = run([*cmd, "--deps", "--packed", *(["--ple-bundle"] if paged else [])])
    part = scratch / f"search-parts-{stage}"
    part.mkdir()
    commands[stage] = cmd, [*paged, *q.extract(cli, source, shards, d, part)]


def replay(name, preview=None):
    directory = scratch / name
    directory.mkdir()
    incoming, previous = "-", None
    for stage, quant in zip(stages, entries, strict=True):
        cmd, fragments = commands[stage]
        output = directory / f"{stage}.data"
        args = [*cmd, "--memory", "1", "--score", incoming, output, *(["--after", pinned(previous)] if previous else []),
                "--packed", pinned(plan), pinned(quant), "--search", pinned(workload),
                *(["--ple-preview-mixed", preview] if preview else []), *fragments]
        previous = directory / f"{stage}.json"
        previous.write_bytes(run(args, row=test_ids))
        incoming = pinned(output)
    return output.read_bytes()


def native_score(package):
    run([cli, "link", package / "schedule.h", package / "weights.bin", package / "bin", "--target", "m4"])
    with patch.dict(os.environ, PREVIEW_MODES):
        return run([package / "bin", "score"], row=test_ids)


c_base = q.row_losses(replay("c-bf16"))
n_base = q.row_losses(native_score(base))
assert len(c_base) == len(n_base) == ROWS
print("BF16 table: max |C - native| per token", max(abs(c[0] - n[0]) for c, n in zip(c_base, n_base)), flush=True)
results = {}
for name, spec in SPECS.items():
    c_rows = q.row_losses(replay(f"c-{name}", spec.removeprefix("mixed:")))
    n_rows = q.row_losses(native_score(lowered[name][0]))
    assert len(c_rows) == len(n_rows) == ROWS
    assert all(c[1] == n[1] == q.SEARCH_LENGTH - 1 for c, n in zip(c_rows, n_rows))
    delta = max(abs(c[0] - n[0]) for c, n in zip(c_rows, n_rows))
    paired = max(abs((c[0] - bc[0]) - (n[0] - bn[0])) for c, n, bc, bn in zip(c_rows, n_rows, c_base, n_base))
    moved = max(abs(c[0] - bc[0]) for c, bc in zip(c_rows, c_base))
    mean_c = sum(c[0] for c in c_rows) / ROWS
    mean_n = sum(n[0] for n in n_rows) / ROWS
    mean_b = sum(c[0] for c in c_base) / ROWS
    ok = delta <= q.PACKED_NLL_LIMIT and paired <= q.PACKED_NLL_LIMIT
    results[name] = dict(spec=spec, groups=lowered[name][1]["ple_mixed"]["groups"], max_native_vs_c=delta, max_paired=paired,
                         max_change_vs_bf16_table_c=moved, mean_nll_c=mean_c, mean_nll_native=mean_n, mean_nll_bf16_table=mean_b,
                         within_limit=ok)
    print(name, json.dumps(results[name]), flush=True)
    assert ok, name
print("E2E OK", json.dumps(results))
