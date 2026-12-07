"""Relink one tiny lowered driver with and without workspace reuse."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def check_general(binaries, settings, schedule, info):
    ring = int(re.search(r"(?m)^#define MODEL_RING_SLOTS (\d+)$", schedule)[1])
    prompt = 2 * ring + 7
    assert ring and prompt + 11 < info["context_limit"]
    ids = [7 + (j * 171 + j // 3) % (info["vocab_size"] - 7) for j in range(prompt + 11)]

    def request(tokens):
        return f"{len(tokens)} " + " ".join(map(str, tokens)) + "\n"

    def run(binary, args, data):
        result = subprocess.run([binary, *args], input=data, capture_output=True, check=True, env=settings)
        pools = [tuple(map(int, row)) for row in re.findall(rb"(?m)^ROW_POOL (\d+) (\d+)$", result.stderr)]
        assert pools and pools == sorted(pools), pools
        metrics = [json.loads(line[8:]) for line in result.stdout.splitlines() if line.startswith(b"METRICS ")]
        return result.stdout, metrics, pools[-1]

    traces = [run(bin, ["logits", "17"], request(ids).encode()) for bin in binaries]
    assert traces[0][0] and traces[0][0] == traces[1][0]
    for step in (1, 7):
        settings["MODEL_BENCH_STEP"] = str(step)
        results = [run(bin, ["bench", str(prompt)], request(ids).encode()) for bin in binaries]
        a, b = [m[0] for _, m, _ in results]
        assert a["decode_steps"] == b["decode_steps"] > 0 and a["bench_checksum"] == b["bench_checksum"]
        assert a["prefill_experts"]["misses"] and b["prefill_experts"]["misses"], "expected a streamed prompt"
        assert results[1][2][0] < results[0][2][0] and results[1][2][1] < results[0][2][1], results
        old, new = (v[2] for v in results)
        print(f"row pool after {prompt} prefill tokens, decode batch {step}: {old[0]} -> {new[0]} buffers, {old[1] - new[1]} allocated bytes saved")

    first = ids[:prompt]
    alternate = first[:-2] + [1 + (first[-2] % (info["vocab_size"] - 1)), first[-1]]
    commands = "".join("generate 5 " + request(seq) for seq in (first, alternate)).encode()
    served = [run(bin, ["serve"], commands) for bin in binaries]
    for _, metrics, _ in served:
        assert [m["reused_tokens"] for m in metrics] == [0, prompt - 2], metrics
    tokens = [[line for line in output.splitlines() if line.startswith(b"TOKEN ")] for output, _, _ in served]
    assert tokens[0] and tokens[0] == tokens[1]

    settings["MODEL_SKIP"] = "0.25"
    skipped = [run(bin, ["logits", "17"], request(ids).encode()) for bin in binaries]
    assert skipped[0][0] == skipped[1][0] and skipped[0][2] == skipped[1][2]
    print("general workspace: exact logits, streamed prefill and decode checksums, greedy output after ring rewind, and skip fallback")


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
        for enabled in (0, 1):
            (path / "forward.h").write_text(override.sub(f"#define MODEL_REUSE_WORKSPACE {enabled}", forward))
            binary = path / f"reuse-{enabled}"
            subprocess.run([compiler, "link", path / "schedule.h", weights, binary], env=settings, check=True)
            binaries.append(binary)
        info, reused_info = (json.loads(run(bin, ["info"])) for bin in binaries)
        assert info["weights_bytes"] == reused_info["weights_bytes"] == weights.stat().st_size
        assert info["expert_file_bytes"] == reused_info["expert_file_bytes"]
        if general:
            settings["MODEL_MEMORY"] = "1"
            check_general(binaries, settings, schedule, info)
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
