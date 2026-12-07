# Checkpoint to Silicon — C2Si

**English** · [Italiano](../it/README.md) · [Español VE](../es-VE/README.md)

*“See to see”* · English edition

On a Mac with unified memory, can the CPU generate tokens competitively while keeping model size, prediction error and energy in view? C2Si reads the checkpoint’s configuration and tensors, fits precision to the model, then emits a native execution schedule and packed weights. A dense model carries the core weights in its executable. A mixture-of-experts model adds an expert file that the runtime can read on demand. [Start with the thesis](thesis/README.md)

## Read the handbook

**First visit?** Start with [the thesis](thesis/README.md). It asks when specializing a checkpoint can repay compilation, and gives a counterexample for each major claim. Then [follow layer 8 of Inkling](thesis/inkling.md) from a pair of integers in a generated header to an expert read on the Mac.

| Part | Question | Chapters in reading order |
|---|---|---|
| I. Represent the model | Which decisions are possible before a prompt arrives? | [From checkpoint to executable](compiler/pipeline.md) → [Fit a matrix](compiler/weights/mixed-precision.md) → [Allocate experts](compiler/weights/experts.md) → [Share or replace a matrix](compiler/weights/matrix-reuse.md) |
| II. Execute a request | Where do the time and memory go once a token arrives? | [Prefill and decode](runtime/decode-and-prefill.md) → [Context, KV and prefix reuse](runtime/context-and-cache.md) → [Execution units](hardware/execution-units.md) → [Assembly and C](hardware/assembly-and-c.md) → [Memory and energy](hardware/memory-and-energy.md) |
| III. Test the thesis | Which comparisons can support the claim? | [Protocol](measurements/protocol.md) → [Measured results and Ollama](measurements/results.md) → [Research decisions](research/README.md) |
| IV. Use or extend C2Si | What does this checkout support? | [Supported compositions](support/matrix.md) → [Compiler and chat interface](interfaces/cli-and-chat.md) → [Roadmap with evidence](roadmap/README.md) |

## Try the local compiler

The repository name is `checkpoint-to-silicon`. The compiler command is `build/c2si`. `build/modelc` remains available for existing scripts. From the repository root on Apple Silicon with the Apple toolchain installed, inspect a local checkpoint with:

```sh
make -j1
build/c2si inspect data/models/qwen2.5-0.5b-instruct
```

For a dense compile, place the checkpoint and the EN/IT corpora in the paths used below. The chat client needs the dependencies in [requirements](../../tools/requirements.txt).

```sh
build/c2si compile data/models/qwen2.5-0.5b-instruct -o build/qwen \
  --target host --reduction 70 --corpora data/corpora
build/qwen info
python3 frontend/chat/run.py --binary build/qwen --model data/models/qwen2.5-0.5b-instruct --chat --metrics
```

## What the results show

The recorded M4 comparison with the 0.5B Qwen favored CPU decode and GPU prefill at 512 prompt tokens. Dense Qwen builds passed their native EN/IT quality checks. Qwen3-30B-A3B and Inkling have partial results with different protocols. The measurement chapter keeps those cases separate. [Results and conditions](measurements/results.md)

With a 29-token Italian prompt, the Inkling runtime generated the same 32 tokens at total RAM caps of 4, 6 and 8 GiB. The matched trials separate the effect of more resident expert weights from the effect of prefetch depth. [Inkling throughput and expert reads](../measurements/inkling-runtime.md)

## Repository and tests

The compiler lives in `src/`. Weight fitting is in `src/quant/` and `src/analysis/`. Generated schedules call the kernels in `runtime/`. The chat client is in `frontend/chat/`. `tests/` contains parity and integration checks, `tools/` prepares and evaluates data, and `bench/` isolates individual kernels. `make runtime-check` syntax-checks the runtime. `make test` and `make features` require their local fixtures/checkpoints. [Source map](compiler/pipeline.md) · [Build and test prerequisites](../../README.md#tests)
