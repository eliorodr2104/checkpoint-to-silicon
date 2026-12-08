"""Compare workspace modes on one tiny lowered driver."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def check_general(binaries, settings, schedule, info, draft_prompt):
    ring = int(re.search(r"(?m)^#define MODEL_RING_SLOTS (\d+)$", schedule)[1])
    prompt = 2 * ring + 7
    assert ring and prompt + 11 < info["context_limit"]
    ids = [7 + (j * 171 + j // 3) % (info["vocab_size"] - 7) for j in range(prompt + 11)]
    switchable = info.get("workspace_plan_available", False)
    modes = (0, 1) if info.get("block_program_available", False) else (0,)

    def request(tokens):
        return f"{len(tokens)} " + " ".join(map(str, tokens)) + "\n"

    def run_mode(workspace, program, args, data):
        controls = dict(settings, MODEL_BLOCK_PROGRAM=str(program))
        if switchable:
            controls["MODEL_REUSE_WORKSPACE"] = str(workspace)
        binary = binaries[0] if switchable else binaries[workspace]
        result = subprocess.run([binary, *args], input=data, capture_output=True, check=True, env=controls)
        pools = [tuple(map(int, row)) for row in re.findall(rb"(?m)^ROW_POOL (\d+) (\d+)$", result.stderr)]
        assert pools and pools == sorted(pools), pools
        metrics = [json.loads(line[8:]) for line in result.stdout.splitlines() if line.startswith(b"METRICS ")]
        if metrics:
            assert (metrics[-1]["block_row_pool_buffers"], metrics[-1]["block_row_pool_bytes"]) == pools[-1]
        return result.stdout, metrics, pools[-1]

    def tokens(output):
        return [line for line in output.splitlines() if line.startswith(b"TOKEN ")]

    def compare(result):
        _, records, _ = result
        keys = ("prompt_tokens", "reused_tokens", "decode_steps", "bench_checksum", "accepted_drafts")
        return [tuple(row.get(key) for key in keys) for row in records]

    def run(args, data):
        results = []
        for workspace in (0, 1):
            direct, *interpreted = (run_mode(workspace, program, args, data) for program in modes)
            if interpreted:
                program, = interpreted
                assert direct[2] == program[2], (args, workspace, direct[2], program[2])
                if args[0] == "logits":
                    assert direct[0] == program[0]
                else:
                    assert compare(direct) == compare(program) and tokens(direct[0]) == tokens(program[0])
            results.append(direct)
        return results

    traces = run(["logits", "17"], request(ids).encode())
    assert traces[0][0] and traces[0][0] == traces[1][0]
    for step in (1, 7):
        settings["MODEL_BENCH_STEP"] = str(step)
        results = run(["bench", str(prompt)], request(ids).encode())
        a, b = [m[0] for _, m, _ in results]
        assert a["decode_steps"] == b["decode_steps"] > 0 and a["bench_checksum"] == b["bench_checksum"]
        assert a["prefill_experts"]["misses"] and b["prefill_experts"]["misses"], "expected a streamed prompt"
        old, new = (v[2] for v in results)
        assert new[0] < old[0] and new[1] < old[1], results
        print(f"row pool after {prompt} prefill tokens, decode batch {step}: {old[0]} -> {new[0]} buffers, {old[1] - new[1]} allocated bytes saved")

    first = ids[:prompt]
    alternate = first[:-2] + [1 + (first[-2] % (info["vocab_size"] - 1)), first[-1]]
    commands = "".join("generate 5 " + request(seq) for seq in (first, alternate)).encode()
    served = run(["serve"], commands)
    for _, metrics, _ in served:
        assert [m["reused_tokens"] for m in metrics] == [0, prompt - 2], metrics
    assert tokens(served[0][0]) and tokens(served[0][0]) == tokens(served[1][0])

    if switchable and draft_prompt.is_file():
        data = draft_prompt.read_bytes()
        cold = run(["generate", "24"], data)
        del settings["MODEL_DRAFT"]  # adaptive prompt lookup, as in test_inkling_native
        drafted = run(["generate", "24"], data)
        settings["MODEL_DRAFT"] = "0"
        assert drafted[0][1][0]["accepted_drafts"] == drafted[1][1][0]["accepted_drafts"] > 0
        assert tokens(cold[0][0]) and all(tokens(result[0]) == tokens(cold[0][0]) for result in cold + drafted)

    settings["MODEL_SKIP"] = "0.25"
    skipped = run(["logits", "17"], request(ids).encode())
    assert skipped[0][0] == skipped[1][0] and skipped[0][2] == skipped[1][2]
    print("general workspace: exact logits, streamed prefill and decode checksums, greedy output after ring rewind, and skip fallback")
    if len(modes) == 2:
        print("block interpreter: both workspace modes match direct outputs and row pool allocations in one binary")


def check(compiler, lowered):
    schedule = (lowered / "schedule.h").read_text()
    forward = (lowered / "forward.h").read_text()
    weights = lowered / "weights.bin"
    override = re.compile(r"(?m)^#define MODEL_REUSE_WORKSPACE [01]$")
    assert len(override.findall(forward)) == 1, "expected a driver lowered with workspace planning"
    general = bool(re.search(r"(?m)^#define MODEL_RUN ", forward))
    if general:
        assert "static void planned_block_" in forward, "no general block accepted workspace reuse"
        assert weights.stat().st_size + lowered.joinpath("weights.bin.experts").stat().st_size < 16 << 20, "use a tiny checkpoint"
        # All owners have returned their rows here, so spares counts all row buffers allocated so far.
        original = "    carry_free(&s);\n"
        assert forward.count(original) == 1
        forward = forward.replace(original, original +
                                  '    fprintf(stderr, "ROW_POOL %u %zu\\n", spares, spares * sizeof(row_t) * BLOCK);\n')
    # Both links are CPU-only, including on hosts where the default schedule requests Metal.
    schedule = re.sub(r"(?m)^#define MODEL_GPU 1$", "#define MODEL_GPU 0", schedule)
    moe = bool(re.search(r"(?m)^#define MODEL_EXPERTS ", schedule))
    block = 1024 if moe else 256
    settings = {k: v for k, v in os.environ.items() if not k.startswith(("MODEL_", "MODELC_", "QWEN_"))}
    settings.update(MODEL_THREADS="2", MODEL_KV="0", MODEL_PREFILL="neon", MODEL_DECODE="cpu",
                    MODEL_DRAFT="0", MODEL_BENCH_VERIFY_CHECK="1")
    if moe:
        settings["MODEL_BUDGET"] = "1"  # force streamed expert reads

    def run(binary, args, data=None):
        return subprocess.check_output([binary, *args], input=data, env=settings)

    def request(count):
        ids = " ".join(str(7 + (j * 171 + j // 3) % (info["vocab_size"] - 7)) for j in range(count))
        return f"{count} {ids}\n".encode()

    with tempfile.TemporaryDirectory(dir=lowered.parent, prefix="workspace-check-") as temp:
        path = Path(temp)
        settings["TMPDIR"] = str(path)
        (path / "schedule.h").write_text(schedule)
        binaries = []
        switchable = "#define MODEL_HAS_WORKSPACE_PLAN MODEL_REUSE_WORKSPACE" in forward
        for enabled in ((1,) if switchable else (0, 1)):
            (path / "forward.h").write_text(override.sub(f"#define MODEL_REUSE_WORKSPACE {enabled}", forward))
            binary = path / f"reuse-{enabled}"
            subprocess.run([compiler, "link", path / "schedule.h", weights, binary], env=settings, check=True)
            binaries.append(binary)
        infos = [json.loads(run(bin, ["info"])) for bin in binaries]
        info = infos[0]
        assert all(record["weights_bytes"] == weights.stat().st_size for record in infos)
        assert all(record["expert_file_bytes"] == info["expert_file_bytes"] for record in infos)
        assert info.get("workspace_plan_available", False) == switchable
        if general:
            settings["MODEL_MEMORY"] = "1"
            check_general(binaries, settings, schedule, info, lowered / "prompt")
            return
        assert run(binaries[0], ["logits", "10"], request(13)) == run(binaries[1], ["logits", "10"], request(13))
        for step in (1, 7):
            settings["MODEL_BENCH_STEP"] = str(step)
            prompt = min(block + 3, info["context_limit"] - 11)
            data = request(prompt + 11)
            results = []
            for binary in binaries:
                output = run(binary, ["bench", str(prompt)], data).decode()
                record, = (json.loads(line[8:]) for line in output.splitlines() if line.startswith("METRICS "))
                results.append((record["decode_steps"], record["bench_checksum"]))
            assert results[0] == results[1]

    dims = {k: int(v) for k, v in re.findall(r"(?m)^#define MODEL_(Q|KV|HIDDEN|WIDTH) (\d+)$", schedule)}
    saved = 4 * block * min(2 * (dims["Q"] + dims["KV"]), 2 * dims["HIDDEN"])
    if re.search(r"(?m)^#define DRIVER_REUSE_NORM_ROWS 1$", forward):
        saved += 4 * block * dims["WIDTH"]
    assert saved > 0
    print(f"workspace: exact decode logits and batched checksums, {saved} planned static bytes saved")


if __name__ == "__main__":
    compiler, lowered = map(lambda value: Path(value).resolve(), sys.argv[1:])
    check(compiler, lowered)
