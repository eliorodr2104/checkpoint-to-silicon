# Checkpoint to Silicon — C2Si

**English** · [Italiano](../it/README.md) · [Español VE](../es-VE/README.md)

*“See to see”* · English edition

On a Mac with unified memory, can the CPU generate tokens competitively while keeping model size, prediction error and energy in view? C2Si reads the checkpoint’s configuration and tensors, fits precision to the model, then emits a native execution schedule and packed weights. A dense model carries the core weights in its executable. A mixture-of-experts model adds an expert file that the runtime can read on demand. [Start with the thesis](thesis/README.md)

## Read the project

- [Argument and evidence](thesis/README.md)
- [How compilation works](compiler/pipeline.md)
- [Mixed precision and the weight file](compiler/weights/mixed-precision.md)
- [Ternary and pruned experts](compiler/weights/experts.md)
- [Prefill, decode and speculative verification](runtime/decode-and-prefill.md)
- [Context, KV and prefix reuse](runtime/context-and-cache.md)
- [Execution units and dispatch](hardware/execution-units.md)
- [Assembly instructions and C routines](hardware/assembly-and-c.md)
- [RAM, disk and energy](hardware/memory-and-energy.md)
- [Supported models and technologies](support/matrix.md)
- [Compiler CLI, token protocol and chat](interfaces/cli-and-chat.md)
- [How we measure](measurements/protocol.md)
- [Measured results, including Ollama](measurements/results.md)
- [Research questions and findings](research/README.md)
- [Roadmap and completed work](roadmap/README.md)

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

## Repository and tests

The compiler lives in `src/`. Weight fitting is in `src/quant/` and `src/analysis/`. Generated schedules call the kernels in `runtime/`. The chat client is in `frontend/chat/`. `tests/` contains parity and integration checks, `tools/` prepares and evaluates data, and `bench/` isolates individual kernels. `make runtime-check` syntax-checks the runtime. `make test` and `make features` require their local fixtures/checkpoints. [Source map](compiler/pipeline.md) · [Build and test prerequisites](../../README.md#tests)
