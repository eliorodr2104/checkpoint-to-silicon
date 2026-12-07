# Checkpoint to Silicon — C2Si handbook

Read the handbook in [English](en/README.md), [Italiano](it/README.md) or [Español VE](es-VE/README.md). Each edition follows a checkpoint from learned tensors to a running token and then tests the result against the source model.

| Start here if you want to… | English | Italiano | Español VE |
|---|---|---|---|
| Understand the claim and how it can fail | [The thesis](en/thesis/README.md) | [La tesi](it/thesis/README.md) | [La tesis](es-VE/thesis/README.md) |
| Trace one real layer into the executable | [Inkling layer 8](en/thesis/inkling.md) | [Il layer 8 di Inkling](it/thesis/inkling.md) | [La capa 8 de Inkling](es-VE/thesis/inkling.md) |
| Follow a coefficient through compression | [Mixed precision](en/compiler/weights/mixed-precision.md) | [Precisione mista](it/compiler/weights/mixed-precision.md) | [Precisión mixta](es-VE/compiler/weights/mixed-precision.md) |
| Understand which matrix sharing is safe | [Matrix reuse](en/compiler/weights/matrix-reuse.md) | [Riuso delle matrici](it/compiler/weights/matrix-reuse.md) | [Reutilización de matrices](es-VE/compiler/weights/matrix-reuse.md) |
| Judge an accuracy, speed or energy claim | [Experimental results](en/measurements/results.md) | [Risultati sperimentali](it/measurements/results.md) | [Resultados experimentales](es-VE/measurements/results.md) |
| Use a binary or check ongoing work | [CLI](en/interfaces/cli-and-chat.md) · [Roadmap](en/roadmap/README.md) | [CLI](it/interfaces/cli-and-chat.md) · [Roadmap](it/roadmap/README.md) | [CLI](es-VE/interfaces/cli-and-chat.md) · [Hoja de ruta](es-VE/roadmap/README.md) |

## Implementation references

The localized chapters explain the reasoning. The [pipeline reference](design/compiler-pipeline.md), [weight formats](design/weight-transforms.md) and [runtime map](design/runtime.md) give the file layouts, switches and modules involved. For command syntax use the [CLI specification](spec.md). For numbers that appear in more than one chapter, use the [measurement record](measurements/evidence.md).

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
