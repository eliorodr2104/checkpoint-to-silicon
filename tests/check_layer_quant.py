#!/usr/bin/env python3
"""Verify fragment-backed calibration against eager packed codes and complete-row carries."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import shutil
import struct
import tempfile
from unittest.mock import patch
from check_qwen4_native import PACKED_NLL_LIMIT

from check_layer_ple import digest, extract, layout_for, run
from check_link_staged import export_fixture_teacher, gate_run


IDS = b"8 19 7 11 1 4 19 11 23\n8 1 4 11 7 19 23 37 9\n8 23 7 83 11 19 7 1 23\n"


def pinned(path):
    return f"{digest(path)}:{path}"


def measure(record):
    return {key: record[key] for key in ("codes_file_bytes", "codes_allocated_bytes", "process_peak_rss_bytes")}


def score_summary(data, rows, predictions):
    lines = data.splitlines()
    totals = [line.split() for line in lines if line.startswith(b"SCORE ")]
    assert len(totals) == 1 and sum(line.startswith(b"ROW ") for line in lines) == rows
    _, nll, tokens, hits = totals[0]
    assert int(tokens) == predictions and 0 <= int(hits) <= predictions
    mean = float(nll)
    assert 0 <= mean < float("inf")
    return dict(rows=rows, scored_tokens=predictions, hits=int(hits), mean_nll=mean, sha256=sha256(data).hexdigest())


PREVIEW_MODES = dict(MODEL_THREADS="1", MODEL_DRAFT="0", MODEL_REUSE="0", MODEL_PREFILL="neon",
                 MODEL_DECODE="cpu", MODEL_KV="0", MODEL_DELTANET_DIRECT_TOKENS="512")

SEARCH_MASK = 28
SEARCH_ROWS, SEARCH_LENGTH, VOCAB = 54, 512, 320


def encode_rows(rows):
    return b"".join((str(len(row)) + " " + " ".join(map(str, row)) + "\n").encode() for row in rows)


def row_losses(data):
    return [(float(words[1])/int(words[2]), int(words[2])) for words in map(bytes.split, data.splitlines())
            if words and words[0] == b"ROW"]


def check_preview(scratch, requests, test_ids, bits, baseline):
    # All branches start from the same authenticated carry immediately before the first PLE layer.
    previous = scratch / "search-0/receipt.json"
    carry = scratch / "search-0/carry.f32"
    case = scratch / f"preview-{bits}"
    case.mkdir()
    for stage, original in requests:
        args = original.copy()
        after, search = args.index("--after"), args.index("--search")
        out = case / f"{stage}.output"
        args[args.index("--score")+1:after] = [pinned(carry), out]
        args[after+1] = pinned(previous)
        args[search+2:search+2] = ["--ple-preview-bits", str(bits)]
        if stage == 2:
            changed = args.copy()
            changed[changed.index("--ple-preview-bits")+1] = "6" if bits == 4 else "4"
            run(changed, row=test_ids, error="different PLE precision")
            assert not out.exists()
        raw = run(args, row=test_ids)
        result = json.loads(raw)
        assert result["ple_preview_bits"] == bits
        if stage == 1:
            assert result["ple_rows"] > 0
            assert result["carry_sha256"] != json.loads((scratch/"search-1/receipt.json").read_bytes())["carry_sha256"]
        if carry.parent == case:
            carry.unlink()
        carry, previous = out, case / f"{stage}.json"
        previous.write_bytes(raw)
    with patch.dict(os.environ, PREVIEW_MODES):
        native = run([scratch / "compact-ple" / f"moved-{bits}" / "model", "score"], row=test_ids)
    c_rows, native_rows = row_losses(carry.read_bytes()), row_losses(native)
    assert len(c_rows) == len(native_rows) == SEARCH_ROWS
    assert all(c[1] == native[1] == SEARCH_LENGTH-1 for c, native in zip(c_rows, native_rows, strict=True))
    delta = max(abs(c[0]-n[0]) for c,n in zip(c_rows, native_rows, strict=True))
    baseline_c, baseline_native = baseline
    # Cancel the small native/C rounding difference already present with the BF16 table.
    paired = max(abs((c[0]-bc[0]) - (n[0]-bn[0])) for c,n,bc,bn in
                 zip(c_rows, native_rows, baseline_c, baseline_native, strict=True))
    assert delta <= PACKED_NLL_LIMIT and paired <= PACKED_NLL_LIMIT, (bits, delta, paired)
    return dict(bits=bits,rows=len(c_rows),max_absolute_native_delta_nat_per_token=delta,
                max_paired_change_error_nat_per_token=paired)


def check_preview_plan(scratch, requests, test_ids, ple, baseline):
    previous, carry = scratch / "search-0/receipt.json", scratch / "search-0/carry.f32"
    case = scratch / "preview-codebook3"
    case.mkdir()
    plan, other, wrong_width = [case / name for name in ("plan.json", "other.json", "wrong-width.json")]
    width = json.loads(Path(ple[2]).read_bytes())["row_bytes"] // 2
    spec = dict(format="c2si-ple-codec-v1", codec="codebook3", row_values=width, group_values=width,
                levels=[-63, -32, -14, -4, 4, 14, 32, 63], training_sha256=sha256(b"synthetic codebook fixture").hexdigest())
    plan.write_text(json.dumps(spec))
    other.write_bytes(plan.read_bytes() + b"\n")
    wrong_width.write_text(json.dumps({**spec, "row_values": width + 1, "group_values": width + 1}))
    pin = digest(plan)
    for stage, original in requests:
        args = original.copy()
        after, search = args.index("--after"), args.index("--search")
        output = case / f"{stage}.output"
        args[args.index("--score") + 1:after] = [pinned(carry), output]
        args[after + 1] = pinned(previous)
        preview = search + 2
        args[preview:preview] = ["--ple-preview-plan", pinned(plan)]
        if stage == 1:
            bad = args.copy()
            bad[preview + 1] = f"{'0' * 64}:{plan}"
            run(bad, row=test_ids, error="plan SHA-256 mismatch")
            bad[preview + 1] = pinned(wrong_width)
            run(bad, row=test_ids, error="does not match the row geometry")
            run(args[:preview] + ["--ple-preview-bits", "4"] + args[preview:], row=test_ids, error="choose one PLE preview option")
            run(args[:args.index("--packed")] + args[preview:], row=test_ids, error="PLE preview requires --packed --search")
        if stage == 2:
            altered = args.copy()
            altered[preview + 1] = pinned(other)
            run(altered, row=test_ids, error="different PLE preview plan")
            run(args[:preview] + args[preview + 2:], row=test_ids, error="different PLE preview plan")
            run(args[:preview] + ["--ple-preview-bits", "4"] + args[preview + 2:], row=test_ids, error="different PLE precision")
        if stage == "readout":
            run(args[:preview] + args[preview + 2:], row=test_ids, error="different PLE preview plan")
        assert not output.exists()
        raw = run(args, row=test_ids)
        result = json.loads(raw)
        assert result["ple_preview_plan_sha256"] == pin and "ple_preview_bits" not in result
        if stage == 1:
            before = json.loads((scratch / "search-1/receipt.json").read_bytes())
            assert result["ple_rows"] == before["ple_rows"] > 0
            assert result["carry_sha256"] != before["carry_sha256"]
        if carry.parent == case:
            carry.unlink()
        carry, previous = output, case / f"{stage}.json"
        previous.write_bytes(raw)
    scores = carry.read_bytes()
    observed = score_summary(scores, SEARCH_ROWS, SEARCH_ROWS * (SEARCH_LENGTH - 1))
    assert observed["sha256"] == result["scores_sha256"] and scores != baseline
    return {"codec": "codebook3", "plan_sha256": pin, **observed}


def check_packed_search(cli, source, scratch, layout, manifest, shards, plan, entries, ple, oracle, rows, compact=False):
    def search_digest(values):
        body = b"".join(struct.pack("<512I", *row) for row in values)
        return sha256(struct.pack("<7I", 1, 3, 5, 6, SEARCH_LENGTH, SEARCH_MASK, len(values)) + body).hexdigest()

    receipt = scratch / "search.json"
    (scratch / "calibration.ids").write_bytes(IDS)
    test_ids = encode_rows(rows)
    record = dict(kind="c2si-search-workload-v1", manifest_sha256=manifest, domain_mask=SEARCH_MASK,
                  ids_sha256=search_digest(rows),
                  readout_mask_sha256=sha256(struct.pack("<2I", 1, VOCAB) + b"\1" * VOCAB).hexdigest(),
                  calibration_ids_sha256=json.loads(entries[0].read_bytes())["ids_sha256"])
    receipt.write_text(json.dumps(record))
    incoming, previous, prior_output = "-", None, None
    inputs, preview_requests = [], []
    for stage, quant in zip(("embed", 0, 1, 2, 3, "readout"), entries, strict=True):
        command = [cli, "apply-layer", layout, manifest, str(stage)]
        paged = ple if stage == 1 else []
        deps = run([*command, "--deps", "--packed", *(["--ple-bundle"] if paged else [])])
        assert b"lm_head.weight\0" not in deps and b".ngram_embedding.shard_" not in deps
        prefix = scratch / f"search-{stage}"
        prefix.mkdir()
        operands = extract(cli, source, shards, deps, prefix)
        out = prefix / ("scores.txt" if stage == "readout" else "carry.f32")
        previous_arg = ["--after", pinned(previous)] if previous else []
        args = [*command, "--memory", "1", "--score", incoming, out, *previous_arg,
                "--packed", pinned(plan), pinned(quant), "--search", pinned(receipt), *paged, *operands]
        if compact and stage in (1, 2, 3, "readout"):
            preview_requests.append((stage, args))
        raw = run(args, row=test_ids)
        if stage == "embed":
            assert not operands
            rejected = scratch / "rejected-search"
            mask = scratch / "masked-search.json"
            mask.write_text(json.dumps({**record, "readout_mask_sha256": "0" * 64}))
            failure = args.copy()
            failure[failure.index("--score") + 2] = rejected
            failure[failure.index("--search") + 1] = pinned(mask)
            run(failure, row=test_ids, error="sealed full-readout mask")
            training = list(map(int, IDS.splitlines()[0].split()[1:]))
            overlap = [training + rows[0][len(training):], *rows[1:]]
            contaminated = scratch / "contaminated-search.json"
            contaminated.write_text(json.dumps({**record, "ids_sha256": search_digest(overlap)}))
            failure[failure.index("--search") + 1] = pinned(contaminated)
            run(failure, row=encode_rows(overlap), error="contains calibration row")
            stale = scratch / "different-embedding-plan.json"
            widths = json.loads(plan.read_bytes())
            widths["bits"]["embedding"] = 3 if widths["bits"]["embedding"] != 3 else 4
            stale.write_text(json.dumps(widths))
            wrong_plan = args.copy()
            wrong_plan[wrong_plan.index("--score") + 2] = rejected
            wrong_plan[wrong_plan.index("--packed") + 1] = pinned(stale)
            run(wrong_plan, row=test_ids, error="stage plan or calibration prefix differs")
            assert not rejected.exists()
        if stage == 0:
            altered = json.loads(quant.read_bytes())
            original = quant.read_bytes()
            altered["previous_receipt_sha256"] = "f" * 64
            quant.write_text(json.dumps(altered))
            wrong = args.copy()
            wrong[wrong.index("--packed") + 2] = pinned(quant)
            run(wrong, row=test_ids, error="different packed calibration predecessor")
            quant.write_bytes(original)
        if prior_output and not (compact and stage == 1):
            prior_output.unlink()
        previous = prefix / "receipt.json"
        previous.write_bytes(raw)
        result = json.loads(raw)
        assert result["kind"] == "packed-search" and result["rows"] == len(rows) and result["tokens"] == SEARCH_LENGTH - 1
        assert result["search_ids_sha256"] == record["ids_sha256"] and result["readout_mask_sha256"] == record["readout_mask_sha256"]
        assert result["quant_stage_sha256"] == digest(quant)
        assert result["packed_code_opens"] == result["packed_code_sha_passes"] == 1
        assert result["packed_code_file_bytes"] == quant.with_name("codes.bin").stat().st_size
        assert result["fragment_opens"] == result["fragment_sha_passes"] == len(operands) // 3
        if stage == 1:
            assert result["ple_table_tensor_bytes"] and result["ple_payload_read_bytes"] and result["ple_block_reads"]
            assert b".ple.ple_embedding.layer_multipliers\0" in deps and b".mlp.shared_expert." in deps
        inputs.append({k: result[k] for k in ("packed_code_file_bytes", "fragment_file_bytes", "ple_payload_read_bytes")})
        prior_output, incoming = out, f"{result.get('carry_sha256', '')}:{out}"
    scores = prior_output.read_bytes()
    assert scores == (oracle / "packed-search.txt").read_bytes() and result["scores_sha256"] == sha256(scores).hexdigest()
    previews, custom_preview = [], None
    if compact:
        with patch.dict(os.environ, PREVIEW_MODES):
            native = run([scratch / "compact-ple/moved-0/model", "score"], row=test_ids)
        baseline = row_losses(scores), row_losses(native)
        previews = [check_preview(scratch, preview_requests, test_ids, b, baseline) for b in (4, 6, 8)]
        custom_preview = check_preview_plan(scratch, preview_requests, test_ids, ple, scores)
    return dict(reference_mode="eager packed C parity", stages=inputs, compact_previews=previews, custom_preview=custom_preview,
                **score_summary(scores, len(rows), len(rows) * (SEARCH_LENGTH - 1)))


def compact_oracle(source, receipt, bits):
    # Compute packed bytes from the BF16 source using Python's independent bit-stream and half-float codecs.
    block, tag = 16384, {8: 2, 4: 3, 6: 4}[bits]
    width = receipt["row_bytes"] // 2
    limit = (1 << (bits - 1)) - 1
    stride = 2 + width * bits // 8
    slots = (block - 4) // stride
    assert source.stat().st_size < 1 << 20
    bfloat = source.read_bytes()
    payload, index = bytearray(), bytearray()

    for layer in receipt["layers"]:
        for first in range(0, layer["rows"], slots):
            page = bytearray()
            for row in range(first, min(first + slots, layer["rows"])):
                offset = layer["offset"] + row * receipt["row_bytes"]
                data = bfloat[offset:offset + receipt["row_bytes"]]
                values = struct.unpack(f"<{width}f", b"".join(b"\0\0" + data[i:i+2] for i in range(0, len(data), 2)))
                peak = max(map(abs, values))
                half = struct.pack("<e", max(peak / limit, 2**-24) if peak else 0)
                scale = struct.unpack("<e", half)[0]
                word = 0
                for i, value in enumerate(values):
                    q = max(-limit, min(limit, round(value / scale))) if scale else 0
                    word |= (q & ((1 << bits) - 1)) << (i * bits)
                page.extend(half + word.to_bytes(stride - 2, "little"))
            page.extend(bytes(block - len(page) - 4))
            page.extend(b"PL" + bytes((tag, width)))
            payload.extend(page)
            index.extend(sha256(page).digest())
    return payload + index


def check_compact_ple(cli, source, scratch, layout, manifest, plan, ordered, ple, fragments, staged):
    # All four packages share one fit, one fixed BF16 teacher and the same gate cohort.
    case = scratch / "compact-ple"
    case.mkdir()
    domains = ("code", "math", "reasoning")
    languages = ",".join(domains)
    modes = dict(os.environ, MODEL_THREADS="1", MODEL_DRAFT="0", MODEL_REUSE="0", MODEL_PREFILL="neon",
                 MODEL_DECODE="cpu", MODEL_KV="0", MODELC_METAL_HYBRID="0")
    origin = json.loads(ple[2].read_bytes())
    bf16_pin = digest(ple[3])
    results = {}
    teacher = baseline = None
    for bits in (0, 4, 6, 8):
        lower = staged if bits == 0 else case / f"lower-{bits}"
        if bits:
            argv = [cli, "lower-stages", layout, manifest, "--bits", pinned(plan), lower, *ple]
            record = json.loads(run([*argv, "--ple-bits", str(bits), *fragments], row=ordered))
            assert record["ple_bits"] == bits and record["bf16_ple_receipt_sha256"] == digest(ple[2])
            assert record["files"]["weights.bin.ple"]["sha256"] == digest(lower / "weights.bin.ple")
            for name in ("weights.bin", "weights.bin.experts", "forward.h"):
                assert (lower / name).read_bytes() == (staged / name).read_bytes(), name
            assert (lower / "weights.bin.ple").read_bytes() == compact_oracle(ple[3], origin, bits)
            assert digest(ple[3]) == bf16_pin
        out = case / f"package-{bits}"
        argv = [cli, "link-staged", layout, manifest, pinned(lower / "receipt.json"), out, "--target", "m4", "--languages", languages]
        with patch.dict(os.environ, modes):
            run(argv)
            info = json.loads(run([out / "model", "info"]))
        assert info.get("ple_bits", 0) == bits and info["ple_file_bytes"] == (out / "model.ple").stat().st_size
        if not bits:
            teacher, baseline = export_fixture_teacher(cli, source, domains, languages, out / "model", case, modes, {})
        moved = case / f"moved-{bits}"
        out.rename(moved)
        status, gate = gate_run([cli, "gate", "--teacher", teacher, moved / "model", "--candidate-report",
                                 pinned(moved / "model.json"), "--memory", "1"], case, modes)
        gate.pop("gate_provenance")
        gate.pop("gate_teacher")
        if not bits:
            ordinary_status, ordinary = baseline
            ordinary.pop("gate_teacher")
            assert status == ordinary_status and gate == ordinary
            cohort = gate["gate_input_ids_sha256"]
        assert gate["gate_input_ids_sha256"] == cohort
        assert all(gate["gate"][mode][domain]["tokens"] == rows * 511
                   for mode, rows in (("prefill", 64), ("decode", 16)) for domain in domains)
        results[str(bits or 16)] = {"ple_bytes": info["ple_file_bytes"], "gate_exit": status, "gate": gate["gate"]}
    return dict(teacher_sha256=teacher.split(":", 1)[0], cohort_sha256=cohort, results=results)


def stage_fixture(cli, source, scratch):
    layout = scratch / "layout"
    manifest, shards = layout_for(source, layout)
    manifest_path = layout / "shards.json"
    known = json.loads(manifest_path.read_bytes())
    for name, field in (("generation_config.json", "generation_config_sha256"), ("tokenizer.json", "tokenizer_json_sha256")):
        shutil.copyfile(source / name, layout / name)
        known[field] = digest(layout / name)
    known["tokenizer_fingerprint_sha256"] = ""
    manifest_path.write_text(json.dumps(known))
    manifest = digest(manifest_path)
    bundle, ple_receipt = scratch / "tables.ple", scratch / "tables.json"
    export = [cli, "export-ple", layout, manifest]
    deps = run([*export, "--deps"])
    events = run([*export, source, bundle], row=deps).splitlines(keepends=True)
    assert json.loads(events[-1])["event"] == "bundle"
    ple_receipt.write_bytes(events[-1])
    ple = ["--ple-bundle", digest(ple_receipt), ple_receipt, bundle]
    bindings = {}
    for stage in ("embed", 0, 1, 2, 3, "head"):
        dep = [cli, "apply-layer", layout, manifest, "readout" if stage == "head" else str(stage), "--deps"]
        if stage == 1: dep.append("--ple-bundle")
        pieces = scratch / f"part-{stage}"
        pieces.mkdir()
        bindings[stage] = extract(cli, source, shards, run(dep), pieces)
    assert not list(layout.glob("*.safetensors"))

    return layout, manifest, shards, ple, bindings


def stage_command(cli, layout, manifest, plan, ple, bindings, layer, previous, output):
    return [cli, "quantize-layer", layout, manifest, str(layer), "--bits", pinned(plan), previous, output,
            "--memory", "1", *(ple if layer == 1 else []), *bindings[layer]]


def check_incremental(cli, source, layout, manifest, shards, scratch, plan, entries, stage_cmd, head_input, ple, operands):
    scratch.mkdir()
    lower = [cli, "lower-stages", layout, manifest]
    original = json.loads(plan.read_bytes())
    layer_uses = json.loads(entries[2].read_bytes())["expert_uses"]
    expert = max(range(len(layer_uses)), key=layer_uses.__getitem__)
    assert layer_uses[expert] > 0
    candidate = scratch / "candidate.json"
    changed = json.loads(plan.read_bytes())
    changed["experts"][1][expert] = 4 if changed["experts"][1][expert] != 4 else 3
    candidate.write_text(json.dumps(changed))
    stale = scratch / "stale.json"
    changed["bits"]["embedding"] = 3 if original["bits"]["embedding"] != 3 else 4
    stale.write_text(json.dumps(changed))
    head_only = scratch / "head-only.json"
    original["bits"]["head"] = 3 if original["bits"]["head"] != 3 else 4
    head_only.write_text(json.dumps(original))

    def reuse(target, prefix, first, *, embedding=True, head=True):
        result = json.loads(run([*lower, "--plan-reuse", pinned(plan), pinned(target)]))
        assert {k: result[k] for k in ("reuse_embedding", "reuse_decoder_prefix_layers", "first_layer_to_refit",
                                       "reuse_head")} == dict(reuse_embedding=embedding, reuse_decoder_prefix_layers=prefix,
                                                              first_layer_to_refit=first, reuse_head=head)
    reuse(candidate, 1, 1)
    reuse(stale, 0, 0, embedding=False)
    reuse(head_only, 4, None, head=False)

    def fit(stage, previous, output, widths=candidate, error=None):
        args = stage_cmd(stage, previous, output)
        args[args.index("--bits") + 1] = pinned(widths)
        run(args, row=IDS, error=error)
        return output / "receipt.json"

    rejected = scratch / "rejected-fit"
    old_prefix = [pinned(entry) for entry in entries[:2]]
    fit(1, old_prefix[-1], rejected, stale, "previous stage plan or calibration prefix differs")
    assert not rejected.exists()

    packages = {}
    for branch in ("clean", "resumed"):
        fresh = branch == "clean"
        branch_dir = scratch / branch
        branch_dir.mkdir()
        completed = [] if fresh else entries[:2]
        for stage in (("embed", 0, 1, 2, 3) if fresh else (1, 2, 3)):
            previous = pinned(completed[-1]) if completed else "-"
            completed.append(fit(stage, previous, branch_dir / f"q-{stage}"))
        completed.append(fit("head", head_input, branch_dir / "q-head") if fresh else entries[-1])
        out = branch_dir / "lower"
        run([*lower, "--bits", pinned(candidate), out, *ple, *operands],
            row=("\n".join(pinned(entry) for entry in completed) + "\n").encode())
        packages[branch] = (out, completed)

    clean, clean_entries = packages["clean"]
    resumed, resumed_entries = packages["resumed"]
    for stage in ("q-1", "q-2", "q-3"):
        for name in ("carry.f32", "codes.bin"):
            assert (clean.parent / stage / name).read_bytes() == (resumed.parent / stage / name).read_bytes()
    lowered = json.loads((clean / "receipt.json").read_bytes())["files"]
    assert lowered == json.loads((resumed / "receipt.json").read_bytes())["files"]
    assert all((clean / name).read_bytes() == (resumed / name).read_bytes() for name in lowered)
    assert (clean.parent / "q-1/codes.bin").read_bytes() != entries[2].with_name("codes.bin").read_bytes()
    assert [pinned(entry) for entry in entries[:2]] == old_prefix

    # The mixed receipt chain must also resume search at the changed layer, with the original sealed search rows.
    rng = random.Random(11_718)
    rows = [[rng.randrange(VOCAB) for _ in range(SEARCH_LENGTH)] for _ in range(SEARCH_ROWS)]
    test_ids = encode_rows(rows)
    workload = scratch / "search.json"
    (scratch / "calibration.ids").write_bytes(IDS)
    ids = sha256(struct.pack("<7I", 1, 3, 5, 6, SEARCH_LENGTH, SEARCH_MASK, len(rows)))
    for row in rows:
        ids.update(struct.pack("<512I", *row))
    workload.write_text(json.dumps(dict(kind="c2si-search-workload-v1", manifest_sha256=manifest,
                                        domain_mask=SEARCH_MASK, ids_sha256=ids.hexdigest(),
                                        readout_mask_sha256=sha256(struct.pack("<2I", 1, VOCAB) + b"\1" * VOCAB).hexdigest(),
                                        calibration_ids_sha256=json.loads(entries[0].read_bytes())["ids_sha256"])))
    stages = ("embed", 0, 1, 2, 3, "readout")
    commands = {}
    for stage in stages:
        cmd = [cli, "apply-layer", layout, manifest, str(stage)]
        paged = ple if stage == 1 else []
        deps = run([*cmd, "--deps", "--packed", *(["--ple-bundle"] if paged else [])])
        part = scratch / f"search-parts-{stage}"
        part.mkdir()
        commands[stage] = cmd, [*paged, *extract(cli, source, shards, deps, part)]

    def replay(directory, widths, packages, start, stop, incoming="-", previous=None):
        directory.mkdir()
        for stage, quant in zip(stages[start:stop], packages[start:stop], strict=True):
            cmd, fragments = commands[stage]
            output = directory / f"{stage}.data"
            args = [*cmd, "--memory", "1", "--score", incoming, output,
                    *(["--after", pinned(previous)] if previous else []),
                    "--packed", pinned(widths), pinned(quant), "--search", pinned(workload), *fragments]
            previous = directory / f"{stage}.json"
            previous.write_bytes(run(args, row=test_ids))
            incoming = pinned(output)
        return output, previous

    prefix, predecessor = replay(scratch / "search-base", plan, entries, 0, 2)
    clean_scores, _ = replay(scratch / "search-clean", candidate, clean_entries, 0, len(stages))
    resumed_scores, _ = replay(scratch / "search-resumed", candidate, resumed_entries, 2, len(stages),
                               pinned(prefix), predecessor)
    scores = clean_scores.read_bytes()
    assert scores == resumed_scores.read_bytes()
    return dict(reused_decoder_prefix_layers=1, **score_summary(scores, SEARCH_ROWS, SEARCH_ROWS * (SEARCH_LENGTH - 1)))


def incremental_fixture(cli, source, scratch):
    layout, manifest, shards, ple, bindings = stage_fixture(cli, source, scratch)
    lower = [cli, "lower-stages", layout, manifest]
    plan = scratch / "baseline.json"
    plan.write_bytes(run([*lower, "--plan-uniform", "4"]))

    def stage_cmd(layer, previous, output):
        return stage_command(cli, layout, manifest, plan, ple, bindings, layer, previous, output)

    receipts = []
    for stage in ("embed", 0, 1):
        output = scratch / f"baseline-{stage}"
        run(stage_cmd(stage, pinned(receipts[-1]) if receipts else "-", output), row=IDS)
        receipts.append(output / "receipt.json")

    carry, previous = "-", None
    for stage in ("embed", 0, 1, 2, 3):
        directory = scratch / f"bf16-{stage}"
        directory.mkdir()
        data, receipt = directory / "carry.f32", directory / "receipt.json"
        receipt.write_bytes(run([cli, "apply-layer", layout, manifest, str(stage), "--memory", "1",
                                 "--calibrate", carry, data, *(["--after", pinned(previous)] if previous else []),
                                 *(ple if stage == 1 else []), *bindings[stage]], row=IDS))
        carry, previous = pinned(data), receipt
    output = scratch / "baseline-head"
    source_pin = pinned(previous)
    run(stage_cmd("head", source_pin, output), row=IDS)
    receipts.append(output / "receipt.json")
    deps = run([*lower, "--deps", "--ple-bundle"])
    parts = scratch / "lower-fragments"
    parts.mkdir()
    operands = extract(cli, source, shards, deps, parts)
    print(json.dumps(check_incremental(cli, source, layout, manifest, shards, scratch / "incremental", plan,
                                       receipts, stage_cmd, source_pin, ple, operands)))


def test(cli, peer, source, scratch, link, search, retain_link, compact_ple):
    plan = scratch / "widths.json"
    widths = json.loads(run([peer, "plan", source]))
    assert {2, 3, 4} <= set(widths["bits"].values())
    widths["experts"][0][0] = 2
    widths["experts"][1][1] = 3
    plan.write_text(json.dumps(widths))
    oracle = scratch / "eager"
    oracle.mkdir()
    heldout = scratch / "search.ids"
    search_rows = None
    if search:
        rng = random.Random(51_294)
        search_rows = [[rng.randrange(VOCAB) for _ in range(SEARCH_LENGTH)] for _ in range(SEARCH_ROWS)]
        heldout.write_bytes(encode_rows(search_rows))
    eager = json.loads(run([peer, "calibration", source, plan, oracle, *([heldout] if search else [])], row=IDS))
    baseline_codes = (oracle / "codes.bin").read_bytes()
    spans = {entry["matrix"]: entry for entry in eager["codes"]}
    assert (oracle / "baseline-embed.f32").read_bytes() != (oracle / "embed.f32").read_bytes()

    layout, manifest, shards, ple, bindings = stage_fixture(cli, source, scratch)

    def stage_cmd(layer, previous, output):
        return stage_command(cli, layout, manifest, plan, ple, bindings, layer, previous, output)

    previous = "-"
    measurements = []
    emitted = set()
    for stage in ("embed", 0, 1, 2, 3):
        package = scratch / f"q-{stage}"
        result = run(stage_cmd(stage, previous, package), row=IDS)
        assert result == (package / "receipt.json").read_bytes()
        receipt = json.loads(result)
        assert receipt["kind"] == "packed-calibration" and receipt["rows"] == 3 and receipt["tokens"] == 8
        assert receipt["weighting"] == 2 and receipt["prior"] == 64
        assert receipt["manifest_sha256"] == manifest and receipt["widths_sha256"] == digest(plan)
        code = package / "codes.bin"
        data = code.read_bytes()
        assert len(data) == receipt["codes_file_bytes"] and code.stat().st_blocks * 512 == receipt["codes_allocated_bytes"]
        assert digest(code) == receipt["codes_sha256"]
        for entry in receipt["codes"]:
            name, where, n = entry["matrix"], entry["offset"], entry["bytes"]
            original = spans[name]
            assert n == original["bytes"] and name not in emitted
            old = original["offset"]
            assert data[where:where + n] == baseline_codes[old:old + n], name
            emitted.add(name)
        carry = package / "carry.f32"
        assert carry.read_bytes() == (oracle / f"{stage}.f32").read_bytes()
        assert digest(carry) == receipt["carry_sha256"] and carry.stat().st_blocks * 512 == receipt["carry_allocated_bytes"]
        assert receipt["expert_uses"] == ([] if stage == "embed" else eager["expert_uses"][stage])
        if stage == 1:
            assert receipt["ple_receipt_sha256"] == digest(ple[2])
        measurements.append({"stage": stage, **measure(receipt), "carry_allocated_bytes": receipt["carry_allocated_bytes"],
                             "fragment_allocated_bytes": receipt["fragment_allocated_bytes"]})
        previous = pinned(package / "receipt.json")
    wrong = scratch / "wrong-carry"
    wrong.mkdir()
    receipt = wrong / "receipt.json"
    good = json.loads((scratch / "q-embed" / "receipt.json").read_bytes())
    receipt.write_text(json.dumps(good))
    (wrong / "carry.f32").write_bytes((oracle / "baseline-embed.f32").read_bytes())
    rejected = scratch / "rejected"
    run(stage_cmd(0, pinned(receipt), rejected), row=IDS, error="SHA-256 mismatch for incoming carry")
    receipt.write_text(json.dumps({**good, "kind": "fp-reference", "carry_sha256": digest(wrong / "carry.f32")}))
    run(stage_cmd(0, pinned(receipt), rejected), row=IDS, error="requires the preceding packed calibration carry receipt")
    run(stage_cmd(1, pinned(scratch / "q-embed" / "receipt.json"), rejected), row=IDS,
        error="requires the preceding packed calibration carry receipt")
    with patch.dict(os.environ, {"MODELC_THREADS": "2"}):
        run(stage_cmd(0, pinned(scratch / "q-embed" / "receipt.json"), rejected), row=IDS,
            error="previous stage used different reference settings")
    changed = IDS.replace(b" 83 ", b" 84 ")
    run(stage_cmd(0, pinned(scratch / "q-embed" / "receipt.json"), rejected), row=changed,
        error="differs in source, reference or ordered calibration IDs")

    incoming, previous_carry, previous_receipt = "-", None, None
    head_output = scratch / "q-head"
    packed_final = pinned(scratch / "q-3" / "receipt.json")
    run(stage_cmd("head", packed_final, head_output), row=IDS, error="head requires the final BF16 calibration receipt")
    for step, stage in enumerate(("embed", 0, 1, 2, 3), 1):
        state = scratch / f"bf16-{stage}"
        state.mkdir()
        carry, receipt_file = state / "carry.f32", state / "receipt.json"
        after = ["--after", pinned(previous_receipt)] if previous_receipt else []
        receipt_file.write_bytes(run([cli, "apply-layer", layout, manifest, str(stage), "--memory", "1",
                                      "--calibrate", incoming, carry, *after, *(ple if stage == 1 else []), *bindings[stage]], row=IDS))
        receipt = json.loads(receipt_file.read_bytes())
        assert receipt["kind"] == "bf16-calibration" and not receipt["scored_prefix"] and receipt["chain_steps"] == step
        assert (receipt["rows"], receipt["tokens"], receipt["input_tokens"]) == (3, 8, 8)
        assert receipt["carry_sha256"] == digest(carry)
        if previous_carry:
            previous_carry.unlink()
        incoming, previous_carry, previous_receipt = pinned(carry), carry, receipt_file

    row_bytes = receipt["carry_bytes"] // receipt["rows"]
    oracle_final = bytearray()
    for row in IDS.splitlines(keepends=True):
        raw = scratch / "source-hidden.f32"
        run([cli, "hidden", source, raw], row=row)
        oracle_final += raw.read_bytes()[3 * row_bytes:4 * row_bytes]
        raw.unlink()
    final = previous_carry.read_bytes()
    assert final == oracle_final and final != (scratch / "q-3" / "carry.f32").read_bytes()
    source_pin = pinned(previous_receipt)
    run(stage_cmd("head", pinned(scratch / "bf16-2" / "receipt.json"), head_output), row=IDS,
        error="does not continue the embedding and layer sequence")
    last_target = IDS.removesuffix(b"23\n") + b"24\n"
    run(stage_cmd("head", source_pin, head_output), row=last_target, error="ordered IDs or carry")
    with patch.dict(os.environ, {"MODELC_THREADS": "2"}):
        run(stage_cmd("head", source_pin, head_output), row=IDS, error="previous reference settings differ")

    head_receipt = run(stage_cmd("head", source_pin, head_output), row=IDS)
    new = json.loads(head_receipt)
    assert new["stage"] == "head" and new["previous_receipt_sha256"] == digest(previous_receipt)
    assert new["bf16_carry_input_sha256"] == digest(previous_carry) and new["bf16_carry_input_bytes"] == len(final)
    assert new["carry_bytes"] == new["carry_allocated_bytes"] == 0 and not (head_output / "carry.f32").exists()
    expected = spans["head"]
    assert new["codes"] == [{"matrix": "head", "offset": 0, "bytes": expected["bytes"]}]
    head_codes = (head_output / "codes.bin").read_bytes()
    start, size = expected["offset"], expected["bytes"]
    assert head_codes[:size] == baseline_codes[start:start + size] and not any(head_codes[size:])
    assert new["codes_sha256"] == digest(head_output / "codes.bin")
    assert (head_output / "receipt.json").read_bytes() == head_receipt
    previous_carry.write_bytes(final[:-1] + bytes([final[-1] ^ 1]))
    run(stage_cmd("head", source_pin, head_output), row=IDS, error="SHA-256 mismatch for incoming carry")
    assert (head_output / "codes.bin").read_bytes() == head_codes and (head_output / "receipt.json").read_bytes() == head_receipt
    emitted.add("head")
    measurements.append({"stage": "head", **measure(new), "bf16_carry_input_bytes": len(final)})
    assert emitted == spans.keys() and max(stage["codes_file_bytes"] for stage in measurements) < eager["codes_file_bytes"]

    lower = [cli, "lower-stages", layout, manifest]
    deps = run([*lower, "--deps", "--ple-bundle"])
    assert b"lm_head.weight\0" not in deps and b".ngram_embedding.shard_" not in deps
    small = scratch / "only-native-source"
    small.mkdir()
    operands = extract(cli, source, shards, deps, small)
    entries = [scratch / f"q-{stage}" / "receipt.json" for stage in ("embed", 0, 1, 2, 3, "head")]
    pins = [pinned(entry) for entry in entries]
    ordered = ("\n".join(pins) + "\n").encode()
    staged = scratch / "native"
    command = [*lower, "--bits", pinned(plan), staged, *ple, *operands]
    receipt_raw = run(command, row=ordered)
    packed = json.loads(receipt_raw)
    assert receipt_raw == (staged / "receipt.json").read_bytes()
    assert packed["stages"] == [digest(entry) for entry in entries] and packed["widths_sha256"] == digest(plan)
    assert packed["readout"] == {"kind": "full", "rows": 320, "vocabulary": 320}
    assert packed["retained_stage_code_bytes"] == sum(entry.with_name("codes.bin").stat().st_size for entry in entries)
    assert set(packed["files"]) == {"schedule.h", "forward.h", "weights.bin", "weights.bin.experts", "weights.bin.ple"}
    for name, metadata in packed["files"].items():
        file = staged / name
        assert metadata == {"bytes": file.stat().st_size, "sha256": digest(file)}
        assert file.read_bytes() == (oracle / name).read_bytes(), name
    assert [pinned(entry) for entry in entries] == pins

    failed = scratch / "unpublished"
    reject = [*lower, "--bits", pinned(plan), failed, *ple, *operands]
    swapped = ("\n".join((pins[0], pins[2], pins[1], *pins[3:])) + "\n").encode()
    run(reject, row=swapped, error="expected staged embed, decoder layers, and head")
    head_codes_path = head_output / "codes.bin"
    head_codes_path.write_bytes(head_codes[:-1] + bytes([head_codes[-1] ^ 1]))
    run(reject, row=ordered, error="SHA-256 mismatch or changed input")
    head_codes_path.write_bytes(head_codes)
    wrong_span = json.loads(head_receipt)
    wrong_span["codes"][0]["matrix"] = "embedding"
    entries[-1].write_text(json.dumps(wrong_span))
    mislabeled = ("\n".join((*pins[:-1], pinned(entries[-1]))) + "\n").encode()
    run(reject, row=mislabeled, error="invalid packed span for head")
    entries[-1].write_bytes(head_receipt)
    first_layer = entries[1].read_bytes()
    wrong_uses = json.loads(first_layer)
    observed = next(i for i, count in enumerate(wrong_uses["expert_uses"]) if count)
    wrong_uses["expert_uses"][observed] -= 1
    entries[1].write_text(json.dumps(wrong_uses))
    wrong_routing = ("\n".join((pins[0], pinned(entries[1]), *pins[2:])) + "\n").encode()
    run(reject, row=wrong_routing, error="incomplete calibration routing counts")
    entries[1].write_bytes(first_layer)
    bad_bundle = scratch / "wrong.ple"
    content = ple[3].read_bytes()
    bad_bundle.write_bytes(bytes([content[0] ^ 1]) + content[1:])
    run([*lower, "--bits", pinned(plan), failed, *ple[:-1], bad_bundle, *operands], row=ordered,
        error="SHA-256 mismatch or changed input")
    generation = layout / "generation_config.json"
    generation.write_bytes(generation.read_bytes() + b"\n")
    run(reject, row=ordered, error="does not match the pinned JSON")
    shutil.copyfile(source / "generation_config.json", generation)
    assert not failed.exists() and not list(scratch.glob("*.part.*"))
    assert (staged / "receipt.json").read_bytes() == receipt_raw
    run(command, row=ordered, error="output must be a new directory")
    assert "model_token_of" not in (staged / "schedule.h").read_text()

    native_scores = {}
    if link:
        for directory in (oracle, staged):
            run([cli, "link", directory / "schedule.h", directory / "weights.bin", directory / "bin", "--target", "m4"])
        modes = {"MODEL_THREADS": "1", "MODEL_PREFILL": "neon", "MODEL_DECODE": "cpu", "MODEL_KV": "0"}
        with patch.dict(os.environ, modes):
            prefill = run([staged / "bin", "score"], row=IDS)
            assert prefill == run([oracle / "bin", "score"], row=IDS)
            native_scores["prefill"] = score_summary(prefill, 3, 21)
            with patch.dict(os.environ, {"MODEL_SCORE_STEP": "1"}):
                decode = run([staged / "bin", "score"], row=IDS)
                assert decode == run([oracle / "bin", "score"], row=IDS)
                native_scores["stepwise"] = score_summary(decode, 3, 21)

    widths["expert_projection_version"] = 1
    widths["experts"][0][0] = {"gate": 2, "up": 2, "down": 3}
    projected = scratch / "projected-plan.json"
    projected.write_text(json.dumps(widths))
    embed_dir, layer_dir = (scratch / "projected-embed"), (scratch / "projected-layer0")

    def fit_projected(stage, previous, destination, plan=projected):
        args = stage_cmd(stage, previous, destination)
        args[args.index("--bits") + 1] = pinned(plan)
        run(args, row=IDS)
        return destination / "receipt.json"

    projected_embed = fit_projected("embed", "-", embed_dir)
    projected_first = fit_projected(0, pinned(projected_embed), layer_dir)
    new = json.loads(projected_first.read_bytes())
    original = json.loads(entries[1].read_bytes())
    assert new["widths_sha256"] == digest(projected) and new["expert_uses"] == original["expert_uses"]
    old_experts = next(span for span in original["codes"] if span["matrix"] == "0.experts")
    new_experts = next(span for span in new["codes"] if span["matrix"] == "0.experts")
    config = json.loads((source / "config.json").read_bytes())["text_config"]
    width, hidden = config["hidden_size"], config["moe_intermediate_size"]
    assert new_experts["bytes"] - old_experts["bytes"] == width * (hidden // 64) * 8
    gate_up_bytes = 2 * hidden * (2 + width // 64 * (2 + 8 * 2))
    old_codes = entries[1].with_name("codes.bin").read_bytes()
    new_codes = projected_first.with_name("codes.bin").read_bytes()
    a, b = old_experts["offset"], new_experts["offset"]
    assert old_codes[a:a+gate_up_bytes] == new_codes[b:b+gate_up_bytes]

    # A ternary matrix in either position (projection version 2): the fit's codes keep the 2-bit compute layout (the
    # expert file packs them base-3 at lowering), and the ternary matrices use no code 3.
    def no_code_three(blob, rows, columns):
        tile = 8 + columns // 64 * 72
        for t in range(rows // 4):
            for g in range(columns // 64):
                crumbs = blob[t * tile + 8 + g * 72 + 8:t * tile + 8 + (g + 1) * 72]
                assert all((byte >> shift) & 3 != 3 for byte in crumbs for shift in (0, 2, 4, 6))

    def layout_bytes(rows, columns, bits):
        return rows * (2 + columns // 64 * (2 + 8 * bits))

    widths["expert_projection_version"] = 2
    for name, spec in (("gate", {"gate": 1, "up": 1, "down": 3}), ("down", {"gate": 3, "up": 3, "down": 1})):
        widths["experts"][0][0] = spec
        ternary = scratch / f"ternary-{name}-plan.json"
        ternary.write_text(json.dumps(widths))
        ternary_embed = fit_projected("embed", "-", scratch / f"ternary-{name}-embed", ternary)
        ternary_first = fit_projected(0, pinned(ternary_embed), scratch / f"ternary-{name}-layer0", ternary)
        receipt = json.loads(ternary_first.read_bytes())
        assert receipt["widths_sha256"] == digest(ternary) and receipt["expert_uses"] == original["expert_uses"]
        span = next(span for span in receipt["codes"] if span["matrix"] == "0.experts")
        gate_bits, down_bits = (2, 3) if name == "gate" else (3, 2)
        assert span["bytes"] - old_experts["bytes"] == (2 * layout_bytes(hidden, width, gate_bits) + layout_bytes(width, hidden, down_bits)
                                                         - (2 * layout_bytes(hidden, width, 2) + layout_bytes(width, hidden, 2)))
        codes = ternary_first.with_name("codes.bin").read_bytes()[span["offset"]:span["offset"] + span["bytes"]]
        part = layout_bytes(hidden, width, gate_bits)
        if name == "gate":
            no_code_three(codes[:part], hidden, width), no_code_three(codes[part:2 * part], hidden, width)
        else:
            no_code_three(codes[2 * part:2 * part + layout_bytes(width, hidden, 2)], width, hidden)
    widths["expert_projection_version"] = 1
    for position in ({"gate": 1, "up": 1, "down": 3}, {"gate": 3, "up": 3, "down": 1}):
        widths["experts"][0][0] = position
        ternary = scratch / "ternary-version-1-plan.json"
        ternary.write_text(json.dumps(widths))
        rejected_args = stage_cmd("embed", "-", rejected)
        rejected_args[rejected_args.index("--bits") + 1] = pinned(ternary)
        run(rejected_args, row=IDS, error="needs expert_projection_version 2")
        assert not rejected.exists() and not list(scratch.glob("*.part.*"))
    widths["experts"][0][0] = {"gate": 2, "up": 2, "down": 3}

    unequal = scratch / "unequal-gate-up-plan.json"
    widths["experts"][0][0]["up"] = 4
    unequal.write_text(json.dumps(widths))
    rejected_args = stage_cmd("embed", "-", rejected)
    rejected_args[rejected_args.index("--bits") + 1] = pinned(unequal)
    run(rejected_args, row=IDS, error="with matching gate/up widths")
    assert not rejected.exists() and not list(scratch.glob("*.part.*"))
    output = {"eager": measure(eager), "stages": measurements, "lowered": packed["files"], "runtime_parity": link}
    if link:
        output["native_scores"] = native_scores
    if compact_ple:
        output["compact_ple"] = check_compact_ple(cli, source, scratch, layout, manifest, plan, ordered, ple, operands, staged)
    if search:
        output["packed_search"] = check_packed_search(cli, source, scratch, layout, manifest, shards, plan, entries, ple,
                                                      oracle, search_rows, compact=compact_ple)
    if retain_link:
        retain_link.mkdir()
        shutil.copytree(layout, retain_link / "layout")
        (retain_link / "lower").mkdir()
        for name in (*packed["files"], "receipt.json"):
            shutil.copyfile(staged / name, retain_link / "lower" / name)
        if compact_ple:
            for path in (plan, bundle, ple_receipt):
                shutil.copyfile(path, retain_link / path.name)
            (retain_link / "calibration.ids").write_bytes(IDS)
            if search:
                shutil.copyfile(heldout, retain_link / "search.ids")
            for entry in entries:
                package = retain_link / entry.parent.name
                package.mkdir()
                for path in (entry, entry.with_name("codes.bin")):
                    shutil.copyfile(path, package / path.name)
            for bits in (0, 4, 6, 8):
                package = scratch / "compact-ple" / f"moved-{bits}"
                shutil.copytree(package, retain_link / package.name)
    print(json.dumps(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("c2si", type=Path)
    parser.add_argument("peer", type=Path)
    parser.add_argument("vendor_tiny", type=Path)
    parser.add_argument("--scratch", type=Path, default=Path("build"))
    parser.add_argument("--link", action="store_true", help="also link both tiny payloads and compare native scores")
    parser.add_argument("--search", action="store_true", help="exercise the complete packed search protocol on the 512-position fixture")
    parser.add_argument("--retain-link", type=Path, help="retain the verified tiny layout and lowered link inputs after success")
    parser.add_argument("--compact-ple", action="store_true", help="compare BF16 and INT4/6/8 from one fit against one tiny teacher")
    parser.add_argument("--incremental", action="store_true", help="compare a suffix refit and resumed search with a clean tiny build")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=args.scratch, prefix="layer-quant.") as directory:
        os.environ.update(MODELC_THREADS="1", VECLIB_MAXIMUM_THREADS="1", MODELC_MOE_WEIGHTING="2",
                          MODELC_MOE_PRIOR="64", MODELC_TMPDIR=directory)
        if args.incremental:
            incremental_fixture(args.c2si.resolve(), args.vendor_tiny.resolve(), Path(directory).resolve())
        else:
            test(args.c2si.resolve(), args.peer.resolve(), args.vendor_tiny.resolve(), Path(directory).resolve(),
                 args.link, args.search, args.retain_link, args.compact_ple)
