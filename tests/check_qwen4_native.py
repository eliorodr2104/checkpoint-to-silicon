#!/usr/bin/env python3
"""Exercise the public C2Si CLI on the ≤2.5 MB vendor Qwen4 fixture."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import struct
import subprocess
import sys

MODEL_LIMIT = 2_500_000
VOCAB = 320
PACKED_NLL_LIMIT = 0.025  # same per-token agreement limit as a compiler search
NATIVE_MODE_LIMIT = 2e-6
DOMAINS = ("en", "it", "code", "math", "reasoning")
PANELS = ("heldout", "second_test", "audit")
METADATA = ("config.json", "generation_config.json", "tokenizer.json")
PANEL_ROWS, PANEL_LENGTH = 6, 512
SETTINGS = dict(MODELC_THREADS="1", VECLIB_MAXIMUM_THREADS="1", MODELC_MOE_ROWS="1",
                MODELC_MOE_REFIT="0", MODELC_METAL_HYBRID="0",
                MODEL_THREADS="1", MODEL_PREFILL="neon", MODEL_DECODE="cpu", MODEL_SME_DECODE="0",
                MODEL_KV="0", MODEL_DRAFT="0", MODEL_SKIP="0", MODEL_GENERATED_Q4="0",
                MODEL_LOCK="0", MODEL_MEMORY="128M")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def file_identity(path):
    return dict(bytes=path.stat().st_size, sha256=digest(path))


def read_json(path):
    return json.loads(path.read_bytes())


def inputs(path):
    config = read_json(path / "config.json")["text_config"]
    require(config["vocab_size"] == VOCAB and config["hidden_size"] == 128 and config["num_hidden_layers"] == 4
            and config["layer_types"] == ["linear_attention"] * 3 + ["full_attention"]
            and config["ple_layer_ids"] and config["num_experts"] == 4, "expected the vendor synthetic decoder shape")
    index = read_json(path / "model.safetensors.index.json")
    shards = sorted(set(index["weight_map"].values()))
    require(shards and all(Path(name).name == name and name.endswith(".safetensors") for name in shards), "invalid fixture index")
    weights = [path / name for name in shards]
    sizes = {p.name: p.stat().st_size for p in weights}
    require(sum(sizes.values()) <= MODEL_LIMIT, "refusing to run a checkpoint above 2.5 MB")
    context = min(config["max_position_embeddings"], config["indexer_budget"])
    oracle = read_json(path / "oracle.json")
    rows = oracle["ids"]
    require(4 <= len(rows) < context and all(0 <= token < VOCAB for token in rows)
            and all(len(oracle[side]) == len(rows) and all(len(logits) == VOCAB and all(map(math.isfinite, logits))
                                                           for logits in oracle[side]) for side in ("prefill", "decode")),
            "vendor oracle does not cover the expected vocabulary and positions")
    require(oracle["arithmetic"] == "FP32 CPU, BF16 checkpoint weights", "unexpected oracle arithmetic")
    variant = rows[:-2] + [(rows[-2] + 1) % VOCAB, (rows[-1] + 3) % VOCAB]
    binding = {p.name: file_identity(p)
               for p in weights + [path / name for name in (*METADATA, "model.safetensors.index.json", "oracle.json")]}
    return (rows, variant, rows), oracle, context, binding


def corpora(path):
    path.mkdir()
    rng = random.Random(20261208)
    alphabet = " abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    for domain in ("wiki", "it", "code", "math", "reasoning"):
        for split in ("train", "valid", "test"):
            # Italian training includes the reserved gate range. Its byte BPE must leave gaps outside that range.
            count = 280000 if domain == "it" and split == "train" else 35000 if split == "test" else 8192
            lines = ["".join(rng.choices(alphabet, k=min(128, count - i))) for i in range(0, count, 128)]
            if domain == "it":
                name = f"it-{'dev' if split == 'valid' else split}.conllu"
                lines = [f"# text = {line}" for line in lines]
            else:
                name = f"{domain}-{split}.txt"
            (path / name).write_text("\n".join(lines))


def ids_bytes(rows):
    return "".join(str(len(row)) + " " + " ".join(map(str, row)) + "\n" for row in rows).encode("ascii")


def logits(raw, rows):
    require(len(raw) == sum(map(len, rows)) * VOCAB * 4, "binary logits stream has an unexpected length")
    data = struct.iter_unpack(f"<{VOCAB}f", raw)
    result = [[next(data) for _ in row] for row in rows]
    require(all(math.isfinite(x) for batch in result for row in batch for x in row), "nonfinite fixture logits")
    return result


def nll(predictions, ids):
    scores = []
    for row, token in zip(predictions, ids[1:]):
        mx = max(row)
        scores.append(mx + math.log(math.fsum(math.exp(x - mx) for x in row)) - row[token])
    return math.fsum(scores)


def compare(a, b, ids):
    require(len(a) == len(b) == len(ids), "comparison lacks positions")
    errors = [abs(x - y) for left, right in zip(a, b, strict=True) for x, y in zip(left, right, strict=True)]
    return dict(max_abs=max(errors), rms=math.sqrt(math.fsum(x * x for x in errors) / len(errors)),
                top1_matches=sum(max(range(VOCAB), key=x.__getitem__) == max(range(VOCAB), key=y.__getitem__)
                                 for x, y in zip(a, b, strict=True)),
                positions=len(ids), nll_change_per_token=(nll(a, ids) - nll(b, ids)) / (len(ids) - 1))


def score_scores(data, rows):
    lines = data.decode().splitlines()
    records = [line.split() for line in lines if line.startswith("ROW ")]
    require(all(len(fields) >= 3 for fields in records), "incomplete native row score")
    got = [(float(fields[1]), int(fields[2])) for fields in records]
    require(len(got) == len(rows)
            and all(count == len(row) - 1 and math.isfinite(loss) and loss >= 0
                    for (loss, count), row in zip(got, rows, strict=True)), "invalid native per-row scores")
    sums = [f for line in lines if line.startswith("SCORE ") for f in (line.split(),)]
    tokens = sum(count for _, count in got)
    require(len(sums) == 1 and len(sums[0]) >= 3 and int(sums[0][2]) == tokens
            and abs(float(sums[0][1]) - math.fsum(x for x, _ in got) / tokens) < 2e-12, "native SCORE does not match ROW sums")
    return [loss for loss, _ in got]


def prefill_comparison(run, label, command, requests, rows, decode, **settings):
    try:
        raw = run(label, command, requests, **settings)
        losses = score_scores(raw, rows)
        require(len(rows) == 1 or losses[0] == losses[-1], "repeated fixture input produced different scores")
        stepped = score_scores(decode, rows)
        gap = max(abs(a - b) / (len(row) - 1) for a, b, row in zip(losses, stepped, rows, strict=True))
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        return None, dict(max_nll_gap=None, score_text_equal=None, within_limit=False, error=str(error))
    return losses, dict(max_nll_gap=gap, score_text_equal=raw == decode, within_limit=gap <= NATIVE_MODE_LIMIT)


def served(data):
    replies, tokens = [], []
    for line in data.decode().splitlines():
        if line.startswith("TOKEN "):
            tokens.append(int(line.split()[1]))
        elif line.startswith("METRICS "):
            metrics = json.loads(line.removeprefix("METRICS "))
            require(tokens and metrics["reused_tokens"] == metrics["accepted_drafts"] == 0,
                    "recurrent serve unexpectedly reused or speculated")
            replies.append(tokens)
            tokens = []
    require(not tokens, "incomplete serve reply")
    return replies


def full_readout_digest():
    return hashlib.sha256(struct.pack("<II", 1, VOCAB) + bytes([1]) * VOCAB).hexdigest()


def checked_compile_report(path, artifacts, source, context):
    report = read_json(path)
    require(report["verification"] == dict(mode="search", full_gate="deferred", native_c_agrees=True),
            "compile did not record successful search-only agreement")
    hashes = report["sha256"]
    require(sorted(hashes["checkpoint"]) == sorted(value["sha256"] for key, value in source.items() if key.endswith(".safetensors")),
            "compile report names different checkpoint weights")
    for field, name in (("payload", "weights.bin"), ("experts", "bin.experts"), ("binary", "bin"), ("ple", "bin.ple")):
        require(hashes[field] == artifacts[name]["sha256"], f"compile published a different digest for {field}")
    for name in METADATA:
        require(hashes[name] == source[name]["sha256"], f"compile recorded different input metadata for {name}")
    require(hashes["checkpoint_index"] == source["model.safetensors.index.json"]["sha256"],
            "compile recorded a different checkpoint index")
    binding = report["gate_binding"]
    require(binding["version"] == 1 and binding["prefill_rows"] == 64 and binding["decode_rows"] == 16
            and binding["tokens_per_row"] == PANEL_LENGTH and binding["domain_mask"] == 31
            and binding["source_readout"] == VOCAB and binding["context_limit"] == context
            and report["search_cohort"]["readout_mask_sha256"] == full_readout_digest(),
            "compile has a different native gate binding")
    require(report["ple_file_bytes"] == artifacts["bin.ple"]["bytes"], "compile report has a different PLE size")
    tokens = PANEL_ROWS * (PANEL_LENGTH - 1)
    for result in (report, report["native"]):
        panels = result["panels"]
        require(set(panels) == set(PANELS)
                and all(set(panel) == set(DOMAINS) and all(row["tokens"] == tokens for row in panel.values())
                        for panel in panels.values()), "compile changed calibration-independent search coverage")
    cohorts = report["workload_cohorts"]
    require(cohorts["calibration_rows"] == len(DOMAINS) and cohorts["calibration_tokens_per_row"] == PANEL_LENGTH
            and cohorts["gate_ids_sha256"] is None, "compile report has an unexpected calibration or gate cohort")
    return dict(report=file_identity(path), verification=report["verification"], search_cohort=report["search_cohort"],
                nll_gap=report["native_nll_gap"], rows=len(PANELS) * len(DOMAINS) * PANEL_ROWS,
                target_tokens=len(PANELS) * len(DOMAINS) * tokens,
                domains={name: dict(c=report["quality"][name], native=report["native"]["quality"][name])
                         for name in DOMAINS})


def execute(args, rows, oracle, context, identity):
    out, checkpoint = args.out, args.fixture
    c2si, peer = args.c2si, args.peer
    out.mkdir()  # progress stays under this distinct trial directory on any failure
    (out / "tmp").mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("MODEL_", "MODELC_", "QWEN_", "VECLIB_"))}
    env.update(SETTINGS, MODELC_TMPDIR=str(out / "tmp"))
    if "MODELC_METAL" in os.environ:
        env["MODELC_METAL"] = os.environ["MODELC_METAL"]

    def run(label, command, stdin=None, ok=True, **settings):
        with (out / f"{label}.stderr").open("xb") as err:
            p = subprocess.run(list(map(str, command)), input=stdin, env=dict(env, **settings),
                               stdout=subprocess.PIPE, stderr=err, timeout=600)
        (out / f"{label}.stdout").write_bytes(p.stdout)
        require((p.returncode == 0) == ok, f"{label} exited {p.returncode}; see {out}/{label}.stderr")
        return p.stdout

    corp = out / "corpora"
    corpora(corp)
    recipe = out / "widths.json"
    recipe.write_bytes(run("plan", [peer, "plan", checkpoint]))
    ids = out / "ids"
    ids.write_bytes(ids_bytes(rows))
    payload = out / "lowered"
    reference = out / "peer"
    reference.mkdir()
    cache = out / "cache" if args.cache else None
    if cache:
        cache.mkdir()
    flags = ["--corpora", corp, "--memory", "1", "--reconstruct", "off"]
    if cache:
        flags += ["--cache", cache]
    binary = out / "bin"
    if args.entry == "compile":
        run("compile", [c2si, "compile", checkpoint, "-o", binary, "--bits", recipe, "--target", "m4",
                        "--verification", "search", "--report", out / "compile.json", "--keep-build", payload, *flags])
    else:
        payload.mkdir()
        run("lower", [c2si, "lower", checkpoint, recipe, "-o", payload, *flags])
        # These prefixes contain only DeltaNet blocks. Layer 1 is the fixture's single PLE injection (zero-based).
        for layers in (1, 2):
            cut = out / f"cut-{layers}"
            cut.mkdir()
            run(f"lower-cut-{layers}", [c2si, "lower", checkpoint, recipe, "-o", cut, *flags], MODELC_LAYERS=str(layers))
            schedule, forward = ((cut / name).read_text() for name in ("schedule.h", "forward.h"))
            require("block_full_mixer" not in forward and "full_mixer_o" not in forward,
                    f"lowering an all-DeltaNet prefix emitted an unreferenced full-attention block ({layers} layers)")
            has_ple = layers == 2
            require((cut / "weights.bin.ple").is_file() == has_ple
                    and ("#define MODEL_PLE_LAYERS 1" in schedule) == has_ple,
                    f"lowering mishandled the PLE table when retaining {layers} layers")
        run("link", [c2si, "link", payload / "schedule.h", payload / "weights.bin", binary])
        if context < 512:
            run("compile-context", [c2si, "compile", checkpoint, "-o", out / "outside", "--bits", recipe, "--verification", "search",
                                    "--target", "m4", *flags], ok=False)
            require(b"cannot score 512-token panels" in (out / "compile-context.stderr").read_bytes(),
                    "short fixture was refused for the wrong compile reason")
    run("peer", [peer, "peer", checkpoint, recipe, corp, cache or "-", ids, reference])
    files = ("weights.bin", "weights.bin.experts", "weights.bin.ple", "schedule.h", "forward.h")
    artifacts = {name: file_identity(payload / name) for name in files}
    for name in files:
        if name == "schedule.h" and args.entry == "compile":
            # A normal compile appends target tuning constants after lowering.
            compiled = (payload / name).read_bytes()
            lowered = (reference / name).read_bytes()
            require(compiled.startswith(lowered) and compiled[len(lowered):]
                    and all(line.startswith(b"#define TUNE_") for line in compiled[len(lowered):].splitlines()),
                    "compile changed the schedule before tuning definitions")
        else:
            require(file_identity(reference / name) == artifacts[name], f"CLI and packed reference disagree on {name}")
    sys.path.insert(0, str(c2si.parent.parent))
    from tools.bench_ablation import embedded_payload
    require(embedded_payload(binary) == artifacts["weights.bin"], "linked core differs from lowering")
    artifacts["bin"] = file_identity(binary)
    for suffix in ("experts", "ple"):
        linked = file_identity(binary.with_suffix(f".{suffix}"))
        require(linked == artifacts[f"weights.bin.{suffix}"], f"linked {suffix} sidecar differs from lowering")
        artifacts[f"bin.{suffix}"] = linked
    search = None
    if args.entry == "compile":
        # Legacy checkpoints export the tokenizer JSON. The declared codec also exports both configs.
        exported = METADATA if (checkpoint / "tokenizer-source.json").is_file() else ("tokenizer.json",)
        for name in exported:
            linked = file_identity(binary.with_suffix(f".{name}"))
            require(linked == identity[name], f"compiled {name} differs from checkpoint")
            artifacts[f"bin.{name}"] = linked
        search = checked_compile_report(out / "compile.json", artifacts, identity, context)
    info = json.loads(run("info", [binary, "info"]))
    require(info["context_limit"] == context and info["vocab_size"] == VOCAB and info["layers"] == 4,
            "native runtime reports different admitted geometry")
    require(info["readout_mask_sha256"] == full_readout_digest(), "native reports a different effective logit mask")
    outside = ids_bytes(([rows[0][0]] * (context + 1),))
    run("context-overrun", [binary, "logits", "1"], outside, ok=False)
    require(b"expected a valid token count" in (out / "context-overrun.stderr").read_bytes(),
            "native input beyond dense context failed for an unrelated reason")
    c_teacher = logits((reference / "teacher.f32").read_bytes(), rows)
    packed = logits((reference / "packed.f32").read_bytes(), rows)
    native = [logits(run(f"logits-{i}", [binary, "logits", "1"], ids_bytes((row,))), (row,))[0] for i, row in enumerate(rows)]
    require(native[0] == native[2] and packed[0] == packed[2], "identical fixture inputs produced different logits")
    score = [binary, "score"]
    short_ids = ids.read_bytes()
    decode_raw = run("score-decode", score, short_ids, MODEL_SCORE_STEP="1")
    decode = score_scores(decode_raw, rows)
    require(decode[0] == decode[2], "native decode scoring depends on preceding requests")

    commands = [b"generate 2\n" + ids_bytes((row,)) for row in rows]
    actual = served(run("serve-rewind", [binary, "serve"], b"".join(commands), MODEL_REUSE="1"))
    cold = [served(run(f"serve-cold-{i}", [binary, "serve"], command))[0] for i, command in enumerate(commands)]
    require(actual == cold, "recurrent serve rewind disagrees with a cold process")

    boundary = ((rows[0] * ((context + len(rows[0]) - 1) // len(rows[0])))[:context],)
    boundary_ids = ids_bytes(boundary)
    (out / "score-boundary.ids").write_bytes(boundary_ids)
    boundary_decode_raw = run("score-decode-boundary", score, boundary_ids, MODEL_SCORE_STEP="1")
    score_scores(boundary_decode_raw, boundary)
    prefill, default_short = prefill_comparison(run, "score-prefill", score, short_ids, rows, decode_raw)
    _, default_boundary = prefill_comparison(run, "score-prefill-boundary", score, boundary_ids, boundary,
                                            boundary_decode_raw)
    # This fixture is MoE. Its generated runtime uses the 1024-token BLOCK in runtime/native.c.
    direct_limit = min(context, 1024)
    direct = {"MODEL_DELTANET_DIRECT_TOKENS": str(direct_limit)}
    _, direct_short = prefill_comparison(run, "score-prefill-direct", score, short_ids, rows, decode_raw, **direct)
    _, direct_boundary = prefill_comparison(run, "score-prefill-direct-boundary", score, boundary_ids, boundary,
                                           boundary_decode_raw, **direct)

    comparisons = []
    for i, row in enumerate(rows):
        count = len(row) - 1
        native_nll, ref_nll = nll(native[i], row), nll(packed[i], row)
        require(abs(decode[i] - native_nll) / count <= NATIVE_MODE_LIMIT, "native decode and incremental logits disagree")
        require(max(abs(x - ref_nll) for x in (decode[i], native_nll)) / count <= PACKED_NLL_LIMIT,
                "native exceeds the fixed C agreement margin on identical packed codes")
        prefill_nll = prefill[i] if prefill is not None else None
        comparisons.append(dict(native_vs_packed=compare(native[i], packed[i], row), native_prefill_nll=prefill_nll,
                                native_decode_nll=decode[i], packed_nll=ref_nll,
                                native_prefill_decode_gap=abs(prefill_nll - decode[i]) / count if prefill is not None else None,
                                native_decode_logits_gap=abs(decode[i] - native_nll) / count))

    source = compare(c_teacher[0], oracle["prefill"], rows[0])
    require(source["max_abs"] <= 2e-5, "unaltered C fixture prefill differs from the vendor BF16 oracle")
    mode_agrees = default_short["within_limit"] and default_boundary["within_limit"]
    direct_agrees = direct_short["within_limit"] and direct_boundary["within_limit"]
    measurements = dict(schema=2, entry=args.entry, context=context, checkpoint=identity, artifacts=artifacts, search=search,
                        boundary_prefill_decode_gap=default_boundary["max_nll_gap"],
                        short_prefill_decode_gap=default_short["max_nll_gap"],
                        native_modes_within_limit=mode_agrees,
                        deltanet_scans=dict(default=dict(threshold_tokens=1, short=default_short, boundary=default_boundary,
                                                        within_limit=mode_agrees),
                                            direct=dict(threshold_tokens=direct_limit, short=direct_short, boundary=direct_boundary,
                                                        within_limit=direct_agrees)),
                        settings=SETTINGS, packed_nll_limit=PACKED_NLL_LIMIT, native_mode_limit=NATIVE_MODE_LIMIT,
                        per_row=comparisons, c_source_vs_vendor=source, packed_vs_vendor=compare(packed[0], oracle["prefill"], rows[0]),
                        native_vs_vendor_decode=compare(native[0], oracle["decode"], rows[0]),
                        recurrent_replay_matches_cold=True, note="synthetic fixture only")
    receipt = out / "result.json.tmp"
    receipt.write_text(json.dumps(measurements, indent=2, allow_nan=False) + "\n")
    receipt.replace(out / "result.json")
    print(out / "result.json")
    require(prefill is None or all(abs(a - row["packed_nll"]) / (len(ids_row) - 1) <= PACKED_NLL_LIMIT
                                   for a, row, ids_row in zip(prefill, comparisons, rows, strict=True)),
            "native default prefill exceeds the fixed C agreement margin on identical packed codes")
    failures = [name for name, agrees in (("default", mode_agrees), ("direct", direct_agrees)) if not agrees]
    require(not failures, f"DeltaNet prefill/decode check failed for {', '.join(failures)}; see result.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixture", "c2si", "peer", "out"):
        parser.add_argument(f"--{name}", type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument("--entry", choices=("lower", "compile"), default="lower")
    parser.add_argument("--cache", action="store_true", help="reuse the CLI's authenticated calibration caches for the C peer")
    parser.add_argument("--run", action="store_true", help="run the bounded fixture after confirming readiness")
    args = parser.parse_args()
    try:
        rows, oracle, context, identity = inputs(args.fixture)
        if args.entry == "compile":
            require(context >= 512, "compile's fixed 512-token search panels need a vendor fixture with index budget ≥512")
        if args.run:
            execute(args, rows, oracle, context, identity)
        else:
            print(json.dumps(dict(context=context, entry=args.entry, fixture=identity, rows=[len(row) for row in rows]), indent=2))
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        sys.exit(f"Qwen4 native fixture: {error}")


if __name__ == "__main__":
    main()
