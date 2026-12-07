# Checkpoint to Silicon — C2Si

[English handbook](en/README.md) · [Manuale italiano](it/README.md) · [Manual en Español VE](es-VE/README.md)

Each edition has the same chapters on the thesis, compiler, runtime, hardware, interfaces, support and measurements. The thesis connects the transformation of a checkpoint to the execution costs on a particular Mac. Its chapters link to implementation, measurements and open questions. All editions share the same roadmap records.

| | English | Italiano | Español VE |
|---|---|---|---|
| Thesis | [Read](en/thesis/README.md) | [Leggi](it/thesis/README.md) | [Leer](es-VE/thesis/README.md) |
| Measurements | [Results](en/measurements/results.md) | [Risultati](it/measurements/results.md) | [Resultados](es-VE/measurements/results.md) |
| Roadmap | [Work and evidence](en/roadmap/README.md) | [Attività e prove](it/roadmap/README.md) | [Trabajo y evidencia](es-VE/roadmap/README.md) |

## Follow a model through the project

| Question | Where to start |
|---|---|
| What does `compile` do to a checkpoint? | [Compiler pipeline](design/compiler-pipeline.md) follows the files from the original tensors to the executable, expert payload and quality report. |
| Which coefficients change, and how is the precision chosen? | [Weight transformations](design/weight-transforms.md) describes mixed precision, rotation, GPTQ, ternary experts, pruning and the quality evidence for each. |
| Where does native execution begin? | [Runtime](design/runtime.md) maps the generated driver to the CPU, SME and Metal implementations. |
| What can I run and which files do I get? | [Compiler specification](spec.md) gives the commands, flags, inputs and outputs. The [project README](../README.md) includes a build and chat example. |
| What was measured on a full model? | [Measurements](measurements/evidence.md) records the checkpoint, settings, test scope and results. The [feature coverage matrix](en/support/matrix.md) traces individual capabilities across dense, MoE and looped test cases. |
| Which checks or optimizations are outstanding? | [Roadmap](en/roadmap/README.md) gives the priority order, evidence and acceptance conditions. |

## Where to read the implementation

| Source | Responsibility |
|---|---|
| [frontend/](../frontend/) | User-facing entry points. The existing text client sends token IDs to a compiled model. The compiler command line is implemented in [src/main.c](../src/main.c). |
| [src/frontend/](../src/frontend/) | Checkpoint reader. `recipes.c` describes supported families, `compose.c` binds tensors to operations and checks their shapes, and `safetensors.c` and `nvfp4.c` read stored weights. The tokenizer and corpus readers supply token IDs. |
| [src/ir/](../src/ir/) | The model and composition data structures. They describe each operation's parameters, tensor bindings and the order in which the stored layers are applied. |
| [src/reference/](../src/reference/) | The numerical reference used for calibration and evaluation. `interpret.c` executes the composition. The `tech_*.c` files implement reference operations. This is also where the compiler can run the candidate reconstructed from its quantized codes. |
| [src/analysis/](../src/analysis/) | Measures the error from changing precision. `sensitivity.c` evaluates dense matrices and structural probes. `moe.c` measures routed-expert errors and builds the per-expert allocation. |
| [src/quant/](../src/quant/) | Creates the new coefficients and their representation. `calibrate.c` collects activation statistics, `quant.c` encodes matrices and fits their scales, `experts.c` handles routed experts, and `block.c` contains optional dense reconstruction. |
| [src/compile.c](../src/compile.c) | Connects the stages. Applies the requested budget, selects width plans, runs candidate evaluation and decides whether the emitted binary passes. |
| [src/lower/](../src/lower/) | Turns a calibrated candidate into a compact payload, a schedule and a generated forward driver. `tune.c` measures eligible configurations on the host. |
| [src/target/](../src/target/) and [src/emit/](../src/emit/) | The target profile describes the available hardware. The linker builds the model executable with its generated headers, core weights and eligible GPU code, and places the expert file alongside it. |
| [runtime/](../runtime/) | The code that actually processes a prompt and generates tokens. `native.c` hosts the engine, `tech/` provides operation kernels, and the Metal host and shader files implement supported GPU paths. |
| [src/eval/](../src/eval/) and [src/common/](../src/common/) | `eval.c` compares the original, candidate and native results. `bench.c` measures performance. Shared utilities provide file mappings, hashing, process helpers, table formats and JSON handling. |
| [tests/](../tests/), [tools/](../tools/) and [bench/](../bench/) | Tests check numerical and runtime behavior with versioned [fixtures](../tests/fixtures/). Tools prepare data, replay workloads and compare outputs. Standalone benchmarks isolate kernels and include [ANE experiments](../bench/ane/). |

## Research and evidence

The [research guide](en/research/README.md) connects results to the design decisions they informed. Read the [M4 measurements](measurements/evidence.md) for numerical comparisons, or browse the [roadmap by status](roadmap/status.md) for open verification work.
