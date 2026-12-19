# Metal prefill for C2Si on Apple M4

**Design document · Read-only review · 12 December 2026**

For the subsequent opt-in indexed QK and draft verification experiment, see the [M4 measurements](../measurements/qwen4-dflash2-m4.md). The inventory below describes the earlier revision.

## 1. Inventory and capability gaps

### 1.1 Recommendation

Build a **general, operation-level Metal backend for the existing lowered schedule**, with three execution modes.

- **Hybrid** offloads selected groups of operations while preserving the CPU driver and its state management.
- **Split** executes independent portions of the same workload concurrently on SME and Metal.
- **GPU** executes every supported computational stage on Metal, retaining host-side control of storage, routing orchestration and request management.

The first performance experiment should be the independent BF16 shared expert, followed by grouped routed experts using a new matrix kernel. Keep dense projections on SME initially. Implement GPU-resident DeltaNet and indexed attention only after the earlier experiments establish that Metal can deliver a competitive end-to-end result.

**The existing evidence does not establish that full GPU prefill will beat SME on this machine.** The most promising opportunity is concurrent execution of independent work, especially where the CPU currently spends time on NEON products or waiting for expert reads.

This document is based on source inspection, existing measurement artifacts and published hardware information. I did not modify files, build anything, execute a model or collect measurements.

Throughout the document:

- **Measured** means a result recorded in an existing artifact.
- **Derived** means calculated from recorded numbers or inspected geometry.
- **Proposed** means a new design, threshold or experiment.
- **Unverified** identifies an assumption that requires implementation or measurement.

For brevity, the following references identify existing local artifacts.

| Reference | File |
|---|---|
| R1 | `build/final-test/20261212-1022/report.md` |
| R2 | `build/final-test/20261212-1239/report.md` |
| S | `/Users/mac/Projects/Personal/active/modelc/data/builds/qwen4-mixed/staged-16p0/lowered/schedule.h` |
| F | `/Users/mac/Projects/Personal/active/modelc/data/builds/qwen4-mixed/staged-16p0/lowered/forward.h` |
| GM | `docs/measurements/ternary-kernels-metal-m4.json` |

S and F are the retained, pre-upgrade staged inputs. The final-test linker adds the QSA capability when constructing its executable.

### 1.2 Exactly why Qwen4 falls back to CPU

There are several independent barriers.

**First, the original dense Metal driver only supports a narrow composition.**

`src/lower/lower.c:346–377` accepts a single block kind containing RMS normalization, attention, residual write, normalization, FFN and residual write. It requires sum residuals, excludes Q/K normalization, restricts attention heads to 64 or 128 dimensions, requires the query width to equal the model width, and restricts weight encodings.

The original staged schedule already declares the following capabilities at S:232–239.

```c
#define MODEL_GPU 0
#define MODEL_GPU_LACKS "loop, block residual, embedding norm or logit cap"
#define MODEL_GPU_HYBRID 1
#define MODEL_GPU_HYBRID_RESIDUAL 0
#define MODEL_GPU_HYBRID_MESSAGE 0
#define MODEL_GPU_HYBRID_CONV 0
#define MODEL_GPU_HYBRID_EXPERT 1
#define MODEL_GPU_HYBRID_ATTENTION 1
```

The diagnostic is a combined category. In this composition the hyper-connections alone violate the sum-residual requirement. Multiple block kinds, MoE, DeltaNet and attention geometry independently prevent use of the dense driver.

**Second, indexed attention disables both paths during lowering and linking.**

| Location | Current behavior |
|---|---|
| `src/lower/general.c:1113–1114` | Indexed compositions emit `MODEL_GPU 0` and `MODEL_GPU_LACKS "sparse index attention uses CPU"`, bypassing normal hybrid discovery. |
| `src/emit/staged_link.c:206–228` | The QSA upgrade explicitly undefines `MODEL_GPU`, `MODEL_GPU_HYBRID` and `MODEL_GPU_LACKS`, then installs the CPU-only capability. |
| `src/emit/staged_link.c:421–425` | The upgrade happens before `runtime_build`. |
| `src/emit/link.c:122–140` | Both dense and hybrid Metal compilation require `!indexed`. Hybrid also requires `MODELC_METAL_HYBRID=1`. |
| `src/emit/link.c:257–271` | Without a Metal object, the linker selects the CPU-only executable. |
| `runtime/native.c:172–206` | Unsupported schedules disable the corresponding runtime code at preprocessing time. QSA explicitly forbids the existing full GPU driver. |
| `runtime/native.c:6417–6419,6449–6455` | Hybrid reports that the schedule has no hybrid path. GPU and split report the missing full GPU capability. |

The real-model harness uses `link-staged` with `--qsa-context 1048576` and `--qsa-weights` at `tools/final_test.sh:1182–1188`.

Consequently, **the expected final staged diagnostic is `sparse index attention uses CPU`**. This follows from the inspected linker path. I did not execute the final binary to capture its stderr.

There is an important distinction between compiled QSA capability and active sparse attention. `runtime/native.c:6076–6079` enables sparse selection only when `MODEL_QSA=1`. The default remains off. The build prohibition applies even when sufficiently short requests execute ordinary full attention.

**Third, enabling compilation alone would still leave hybrid effectively disabled.**

- `runtime/native.c:6381–6387` defaults `MODEL_HYBRID_OPS` to zero.
- `tools/final_test.sh:398–401` requests hybrid without specifying an operation mask.
- `runtime/native.c:6390–6392` caps GPU expert capacity below the SME threshold.
- `runtime/tech/moe.c:884–897` excludes projected mixed-width descriptors, SME-eligible groups and single-token groups.
- `runtime/tech/attention.c:1471,1544` excludes indexed attention from both hybrid attention paths, even when sparse selection is inactive.

Removing a single conditional will therefore neither provide full coverage nor constitute a useful performance experiment.

### 1.3 Actual staged geometry

The retained model description makes the required capabilities concrete.

| Property | Inspected value | Source |
|---|---:|---|
| Model width | 2,048 | S:1 |
| Expert hidden width | 512 | S:2 |
| Layers | 40 | S:8 |
| DeltaNet states | 30 | S:22 |
| Positional attention states | 10 | S:14–15 |
| Query / KV heads | 16 / 2 | S:3–4 |
| Attention head width | 256 | S:5 |
| Query / KV dimensions | 4,096 / 512 | S:6–7 |
| Hyper streams / rank | 4 / 256 | S:26–27 |
| Shared expert width | 512 | S:29 |
| Expert count / selected per token | 256 / 8 | S:245–246 |
| Largest expert slot | 1,687,552 bytes | S:248 |
| Expert file | 14,775,812,096 bytes | S:247 |
| PLE file | 9,234,180,576 bytes | S:34 |
| Rotation block | 128 | S:40–44 |
| Partial rotary pairs | 32 | S:46 |

These are inputs to the proposed generic design. None should appear as special cases in compiler code.

The generated execution order at F:38–47 and F:63–72 is approximately:

```text
PLE injection when present
Hyper read
    DeltaNet or attention
Hyper write
Hyper read
    Router
    Routed experts
    Shared expert
Hyper write
```

F:135–155 handles the expanded initial state, application sequence and final hyper merge.

One significant integration issue is visible here. The retained F:44–47 and F:69–72 call `moe_block` followed by `moe_add_shared`. The current generator additionally emits `moe_shared_arm` before `moe_block` at `src/lower/general.c:679–686`.

`src/emit/link.c:58–91` can inject generated Q4 kernels into retained drivers, but I found no equivalent injection of the newer shared-expert call.

**Design implication:** verify that legacy staged applications actually arm the shared branch before relying on its overlap. A freshly lowered tiny fixture can exercise behavior absent from the retained real-model driver.

### 1.4 Operation-by-operation inventory

| Operation | Existing Metal implementation | Missing capability |
|---|---|---|
| Grouped 2/3/4-bit expert GEMM | `runtime/metal_experts.metal:14–85` decodes packed affine weights, supports integer activation planes and FP32 correction, and processes one or two tokens per output thread. | Genuine multi-token matrix tiling, grouped dispatch across experts, separate gate/up and down widths, SME-sized groups, direct slot access and a complete device-side expert chain. |
| Dense 4-bit GEMM | `runtime/prefill.metal:32–122` already implements tiled `simdgroup_matrix` multiplication, packed dequantization, short-token tiles and double-buffered staging. | Reusable operation-level entry points, arbitrary projection sets and dimensions, general activation preparation, tails, and compatibility with the general driver. |
| BF16 GEMM | `runtime/metal_ops.metal:56–105` contains a paired FP32 projection and a reduction-order-preserving projection. | High-throughput tiled products, general scratch sizing, and integration into all BF16 call sites. |
| Hyper-connections | RMS and message-related primitives exist in `runtime/metal_ops.metal:24–54,107–174`. | The actual expanded-state normalization, down/injection products, scaled SiLU, up product, stream mixing and write semantics in `runtime/tech/hyper.c:17–55` and `hyper_driver.c:86–131`. |
| Shared expert | The common BF16 projector can technically service compatible calls. | An asynchronous gate/up/mixing-gate/down chain, with independent storage and ordered accumulation. CPU implementation at `runtime/tech/moe.c:966–1033`. |
| Router | `runtime/tech/moe.c:786–801` calls `bf16_multiply`, which has a Metal hook at `runtime/tech/bf16.c:290–299`. | Efficient router GEMM, protected top-k behavior, and preservation of the earliest possible expert I/O start. |
| PLE | General BF16 hardware primitives exist. | `runtime/tech/ngram_driver.c:207–255,261–323` performs ordered hashing, chunked reads, widening, BF16 NEON projections and stateful mixing. The Metal hook is bypassed. |
| DeltaNet | Generic depthwise convolution exists at `runtime/metal_ops.metal:175–201`. | Causal convolution semantics, Q/K normalization, gate preparation, recurrent scan, gated normalization and persistent tiled state. See `runtime/tech/deltanet_driver.c:78–158`. |
| Indexed attention | Dense FlashAttention-style kernel at `runtime/prefill.metal:283–361`. Hybrid full attention and ordered QK at `runtime/metal_ops.metal:202–245`. | 256-wide heads, packed Q plus gate, Q/K RMS, partial RoPE, indexed masks, grouped query attention, appropriate KV handling and bounded reductions. |
| Norms and elementwise | RMS, residual reads, controller mixing and softcap already exist in `runtime/metal_ops.metal:24–174`. | Hyper-specific semantics, DeltaNet gates, expert activation and fusion across produces/consumes. |
| Rotations and activation quantization | `runtime/prefill.metal:165–240` prepares rotated FP16 input. Expert shaders consume CPU-generated integer inputs. | GPU production of the exact activation representation, residual plane, group statistics, correction terms and distinct SME-compatible arithmetic where required. |

The existing expert implementation is useful as a correctness oracle. It is not yet a plausible replacement for the CPU's main prefill GEMMs.

#### Mixed widths and ternary experts

The real staged schedule contains descriptors such as `353`, `387` and scalar `1`, alongside ordinary Q4 entries at S:249–252. It explicitly advertises both projection-format versions at S:333–345.

`runtime/expert_format.h:6–45` defines the format as follows.

- Gate and up share a width.
- Down can have a different width.
- Width one identifies ternary storage.
- The runtime expands ternary matrices into two-bit compute codes.

`runtime/native.c:3503–3517` already performs the expansion in place after reading from SSD. `expert_matrix` at `runtime/native.c:2807–2815` obtains the actual matrix offsets and widths.

The GPU should consume these **existing compute layouts**. Supporting the compressed base-three disk encoding directly is unnecessary for the first implementation.

One profiling caveat matters here. `runtime/tech/moe.c:180–183` assigns the enclosing expert descriptor to both gate/up and down profiling scopes, while `runtime/native.c:1751–1754` indexes the statistics through a modulo-32 width field. A mixed descriptor's down width can consequently be attributed to its gate width. The measured aggregate expert time remains useful. Exact per-width decisions need corrected instrumentation.

#### BF16 integration is incomplete

`runtime/tech/hyper_driver.c:100–126` calls `bf16_neon` directly unless SME hyper is selected. Shared expert products do the same unless their SME flag is active at `runtime/tech/moe.c:994–1015`.

Moreover, `runtime/metal.m:239,251–260,480–505` allocates hybrid output staging around three model-width rows and checks that all inputs and outputs fit it.

A full hyper input alone is four model-width rows. **Derived:** at 1,024 tokens it occupies 32 MiB of FP32 data, while three corresponding model-width rows occupy 24 MiB. The existing generic BF16 hook cannot process that whole input through its current workspace.

### 1.5 Existing performance evidence

The old hybrid results provide two useful warnings.

| Workload | CPU | Hybrid | Other recorded data |
|---|---:|---:|---|
| Tiny Inkling, 1,037 tokens | 70.45 ms | 297.41 ms | 15.00 ms GPU device time |
| Real Inkling, fresh prompt | 89.47 tok/s | 77.63 tok/s | 96 Metal commands |

Source: `docs/roadmap/inkling.md:125–135`, `docs/roadmap/runtime.md:89–97`.

**Derived:** the tiny hybrid request spent approximately 282.41 ms outside the recorded device interval. That includes CPU work, staging, dispatch, synchronization and other runtime activity. The artifact does not isolate those components.

There is also evidence that Metal can win on large dense workloads. A resident Qwen2.5 experiment recorded 2,953 Metal versus 2,510 SME tok/s at 1,024 tokens, with energy of 4.9 versus 3.0 mJ/token respectively (`docs/measurements/evidence.md:16–22`).

The proposed backend should preserve that capability while addressing the much harder streamed, stateful case.

---

## 2. Hardware-based upper bound and optimal division of work

### 2.1 CPU baseline

The most relevant measured real-model figures are:

| Operation | R2 time | Useful throughput |
|---|---:|---:|
| Hyper BF16 | 3,231.9 ms | 419 GFLOP/s |
| Hyper BF16 with SME enabled | 1,066.7 ms | 1,269 GFLOP/s |
| Linear projections Q4 | 2,209.2 ms | 1,830 GFLOP/s |
| Attention QKV Q4 | 358.1 ms | 2,109 GFLOP/s |
| Attention output Q4 | 165.1 ms | 2,032 GFLOP/s |
| Routed gate/up and down, all listed widths | **3,606.3 ms derived** | 1,041–1,437 GFLOP/s by reported class |
| Shared expert BF16 | **1,007.3 ms derived** | 499–502 GFLOP/s |
| DeltaNet core and preparation | **906.4 ms derived** | — |
| Attention core | 757.8 ms | — |
| PLE BF16 products | 185.4 ms | 453 GFLOP/s |
| Router BF16 | 68.2 ms | 1,229 GFLOP/s |
| Expert SSD wait | 2,769.3 ms | — |
| PLE wait | 555.0 ms | — |

Sources: R2:485–535. Derived totals sum the listed rows.

R1:242–269 records somewhat different costs, particularly higher DeltaNet preparation and hyper mixing. This is consistent with the task's approximate profile, although the newer R2 profile gives a smaller directly attributable DeltaNet time. I would use R2 for initial prioritization and repeat the baseline against the current binary before making placement decisions.

The unprofiled comparison at R2:682–694 is decisive.

| Variant | Prefill | Throughput | Whole-run process energy |
|---|---:|---:|---:|
| Default SME | 17.70 s | 113 tok/s | 303 J |
| NEON | 18.72 s | 107 tok/s | 346 J |
| SME with hyper enabled | 15.71 s | 127 tok/s | 231 J |

The last variant diverged from the default at generated token 2. Its numerical qualification remains open.

The appropriate performance target is consequently both:

1. The current qualified default of 17.70 s.
2. The faster 15.71 s CPU candidate, conditional on its numerical qualification.

A GPU implementation that only beats the slower baseline may have little long-term value.

### 2.2 Available hardware evidence

Apple specifies a ten-core GPU and 120 GB/s unified memory bandwidth for the base M4 Mac mini. [Apple Mac mini technical specifications](https://support.apple.com/en-lamr/121555)

The repository measured 114.1 GB/s CPU read bandwidth at ten threads (R1:18–20).

The CPU compute ceilings are recorded at R1:22–34.

| Execution unit | Measured useful peak |
|---|---:|
| SME s16 | 2.346 TOP/s |
| SME s8 | 4.679 TOP/s |
| SME FP32 | 2.343 TFLOP/s |
| NEON USDOT | 2.736 TOP/s |
| NEON FP32 FMA | 0.689 TFLOP/s |

`tools/computepeak.c:1–21` counts each multiply-add as two useful operations, uses cached operands and excludes padding from useful work.

One important qualification concerns dense projections. `runtime/tech/deltanet_driver.c:13–33` uses `INPUT_OTHER`. Its value is 32 at `runtime/native.c:1146`, whereas `SME_INT16` defaults to 15 at `runtime/native.c:2111–2119`.

`runtime/native.c:2647–2656` also restricts SME dispatch to at most three matrices with compatible row counts.

Therefore, the published percentage of the s16 ceiling is a useful normalized comparison. It does not prove that every linear projection actually ran s16 SME. Some can take narrow SME or NEON depending on the grouping. The backend profiler should report the execution unit and operand type directly.

#### GPU compute

Apple's public specifications do not provide a directly usable M4 throughput guarantee for packed quantized GEMMs with `simdgroup_matrix`.

A published third-party benchmark on a ten-core M4 reports:

| Square GEMM | FP32 | FP16 |
|---|---:|---:|
| 1,024 | 1.626 TFLOP/s | 1.943 TFLOP/s |
| 2,048 | 2.846 TFLOP/s | 3.241 TFLOP/s |
| 4,096 | 3.086 TFLOP/s | 3.355 TFLOP/s |

Source: [NetraRuntime M4 Metal benchmark](https://github.com/NetraRuntime/sam3.c/blob/main/BENCHMARK.md).

These are external measurements, unverified locally. Their shapes, data formats, library implementation and timing boundaries differ from C2Si.

A separate third-party M4 microbenchmark reports 87.8 GB/s stream-copy bandwidth and 2.23 TFLOP/s FP32 register arithmetic. [Metal GPU benchmark](https://github.com/fangde/metal-gpu-bench)

**Unverified planning assumption:** use approximately 3.1–3.4 TFLOP/s as an optimistic empirical reference for large, well-tiled floating-point GEMMs. Do not assign the same throughput to integer dots, unpacking, sparse attention or recurrence. Do not assume that half precision doubles actual matrix throughput.

The Metal feature tables specify a 32 KiB threadgroup-memory limit for the relevant Apple GPU families. The runtime should also verify device and pipeline limits dynamically. [Apple Metal feature-set tables](https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf)

### 2.3 The most relevant GPU benchmark is already in the repository

`bench/ternmetal.m:10–14` measures one routed expert of the target geometry. It executes gate, up and down projections without the intervening SwiGLU or requantization.

GM:1–4 records an Apple M4, 2,048-wide input, 512-wide hidden state and a median of **181.083 µs wall time for a three-dispatch no-op command buffer**.

For one complete expert's three projections:

\[
F(M)=2M(2WH+HW)=6MWH
\]

With \(W=2048,\ H=512\):

\[
F(M)=6,291,456M
\]

Both equations and the resulting throughput figures below are **derived**.

| Kernel | Tokens per expert | Measured batched device time per expert | Derived useful throughput |
|---|---:|---:|---:|
| Q4 production | 16 | 440.885 µs | 228 GFLOP/s |
| Q4 production | 64 | 1,437.042 µs | 280 GFLOP/s |
| Q4 production | 256 | 5,452.432 µs | 295 GFLOP/s |
| Q4 wide, four-token | 16 | 319.549 µs | 315 GFLOP/s |
| Q4 wide, four-token | 64 | 1,191.361 µs | 338 GFLOP/s |
| Q3 production | 64 | 1,752.238 µs | 230 GFLOP/s |
| Two-bit ternary compute layout | 64 | 1,460.771 µs | 276 GFLOP/s |

Sources: GM:323–326,344–345,352–353,366–367.

These measurements exclude several costs of a real offload and already use batched command submission for throughput.

**Conclusion:** the shipped scalar/paired expert shader cannot credibly replace the CPU expert path at its current throughput. Even a wider scalar implementation remains substantially behind the measured CPU classes. A new tiled matrix implementation is necessary.

### 2.4 Roofline analysis

For each candidate, estimate:

\[
P_{\mathrm{effective}}\le
\min(P_{\mathrm{compute}},B_{\mathrm{available}}I)
\]

where \(I\) is useful operations per byte transferred from DRAM.

For concurrent execution:

\[
B_{\mathrm{CPU}}+B_{\mathrm{GPU}}+B_{\mathrm{IO}}+
B_{\mathrm{other}}\le B_{\mathrm{sustainable}}
\]

The 120 GB/s hardware specification is an optimistic aggregate limit. The actual sustainable mixed-traffic bandwidth is unverified. The CPU's 114.1 GB/s read result and the external GPU stream-copy result cannot be added.

#### Routed experts

For a Q4 expert, GM:4 reports 1,677,312 packed bytes before slot alignment.

Using weight traffic alone gives the following **derived optimistic bounds**.

| Tokens per expert | Useful operations | Intensity from weights alone | 120 GB/s bandwidth ceiling |
|---:|---:|---:|---:|
| 1 | 6.29 M | 3.75 op/B | 0.45 TOP/s |
| 4 | 25.17 M | 15.0 op/B | 1.80 TOP/s |
| 16 | 100.66 M | 60.0 op/B | 7.20 TOP/s |
| 32 | 201.33 M | 120.0 op/B | 14.40 TOP/s |
| 64 | 402.65 M | 240.1 op/B | 28.81 TOP/s |

Those ceilings deliberately omit activation traffic, re-reading weights across tiles, intermediates, synchronization and SSD costs.

For example, consider an illustrative unfused implementation with FP32 input, gate/up intermediates, another hidden intermediate and FP32 output.

**Derived example:** approximate traffic per expert is

\[
D \approx D_\mathrm{weights}+4M(2W+6H).
\]

At \(M=32\), Q4 traffic becomes approximately 2.59 MB and intensity approximately 77.6 op/B. At the full theoretical DRAM bandwidth this gives approximately 9.3 TOP/s. The actual limiting factor is more likely arithmetic, dequantization, occupancy or scheduling.

The default MoE block size is 1,024 at `runtime/native.c:1150–1158`.

**Derived:** with eight expert choices across 256 experts, a full block has an average of 32 assignments per expert if all experts are included in the denominator:

\[
1024 \times 8 / 256=32.
\]

Actual route skew is unverified. This average makes smaller matrix tiles important.

The most promising GPU workload is a collection of medium and large experts submitted together. Single extremely small groups have insufficient work to amortize the GPU path.

#### Dense projections

R2 records 1.83–2.11 TFLOP/s equivalent useful throughput.

**Derived:** to match those kernels, a GPU implementation would need approximately 55–68% of the external 3.1–3.4 TFLOP/s large-GEMM reference, inclusive of unpacking and activation preparation.

The existing dense Metal design already exploits matrix instructions. There is a plausible opportunity, particularly for large token dimensions, but the margin is modest.

**Initial placement:** SME. Move projections only when a measured Metal implementation wins at the actual shape or when keeping the surrounding operations on the GPU eliminates sufficient memory traffic.

#### BF16 products

Hyper changes from 419 to 1,269 GFLOP/s with SME. The shared expert currently records around 500 GFLOP/s.

The BF16 products have substantially more headroom than optimized dense Q4. Exact BF16-to-FP32 widening also removes packed bit extraction.

However, hyper produces and consumes very large intermediate arrays.

**Derived:** a 1,024-token, four-stream, 2,048-wide FP32 hyper tensor is 32 MiB. Repeatedly copying it in and out of a staging arena can erase the arithmetic advantage.

The shared expert is preferable as the first experiment because its input is already available when routing starts and its final output is needed only after routed experts complete.

#### DeltaNet

The CPU implementation supports a direct recurrent step and a chunked WY formulation (`runtime/tech/deltanet.c:3–15`).

**Derived from F:7:** one full recurrent state contains

\[
32 \times 128 \times 128 \times 4=2\ \mathrm{MiB}.
\]

A naive FP32 implementation reading and writing the complete state for each of 2,000 prompt tokens across 30 recurrent layers would generate approximately **234.4 GiB** of state traffic.

At 120 GB/s, that traffic alone implies a **derived lower bound of approximately 2.10 seconds**, assuming it reaches DRAM.

The observed CPU scan is much faster because its working set benefits from cache locality and tiling. The GPU must similarly retain state locally over multiple tokens.

A naive kernel per token would be a poor design. The direct recurrent implementation should be tested for correctness first, then optimized using persistent tiled state or chunked matrix products.

#### Attention and elementwise operations

For full causal attention over 2,000 tokens, using 16 query heads, head width 256 and ten attention layers:

\[
4 \times 16 \times 256 \times
\frac{2000(2001)}{2}\times10
\approx328\ \mathrm{GFLOP}.
\]

This is a **derived approximation** covering QK and weighted-value products only.

It excludes projections, masks, softmax, index computation, RoPE and normalization.

The measured 757.8 ms attention-core time therefore corresponds to approximately 433 GFLOP/s of equivalent matrix work, derived. There is potential headroom, but mask density and KV format determine whether the GPU benefits.

Norms, rotations, reductions and activation quantization have relatively low arithmetic intensity. Their benefit comes from fusion and avoiding intermediate memory traffic. Standalone GPU launches for these operations should generally be avoided.

### 2.5 Proposed useful-throughput targets

These are **unverified engineering targets**, chosen to establish competitive acceptance thresholds. They are not predicted benchmark results.

| Operation | GPU target | Initial choice |
|---|---:|---|
| Large dense Q4 | 2.1–2.6 TOP/s | SME until demonstrated faster |
| Routed Q2/Q3/Q4, medium groups | 1.1–1.8 TOP/s | Experiment with concurrent split |
| Routed experts, very small groups | No credible standalone win from present evidence | NEON or grouped CPU |
| Hyper BF16 | 1.3–2.2 TFLOP/s | Compare against SME hyper |
| Shared expert BF16 | 1.0–2.0 TFLOP/s | First GPU experiment |
| Router BF16 | Must beat 1.23 TFLOP/s plus any routing delay | CPU |
| PLE products | Must improve total PLE time despite small chunks | CPU initially |
| Attention | Beat the corresponding CPU attention-core wall time | Later experiment |
| DeltaNet | Beat the complete scan plus preparation path | Later experiment |
| Norms, rotations, activation | Reduce entire producer-consumer time | Fuse with adjacent work |

I would not budget a GPU advantage over SME s8 on compute-intensive integer kernels. No inspected measurement establishes such an advantage.

### 2.6 Optimal CPU/GPU split

For divisible independent work with effective concurrent CPU and GPU throughputs \(C\) and \(G\), the ideal fraction sent to the GPU is:

\[
f_\mathrm{GPU}=\frac{G}{C+G}.
\]

This is a **derived idealization** that ignores synchronization and bandwidth interference.

The routed expert workload for 2,000 tokens is approximately:

\[
6 \times 2048 \times 512 \times 8 \times 2000 \times 40
=4.027\ \mathrm{TOP}.
\]

Using the R2 aggregate expert time, the **derived effective CPU throughput** is approximately 1.12 TOP/s.

| Assumed GPU throughput | Derived ideal GPU share | Derived combined expert time |
|---:|---:|---:|
| 0.30 TOP/s | 21% | 2.84 s |
| 0.75 TOP/s | 40% | 2.15 s |
| 1.20 TOP/s | 52% | 1.74 s |
| 1.80 TOP/s | 62% | 1.38 s |

These values assume the CPU retains its original throughput and that the GPU incurs no overhead. They are upper-bound scenarios, not achievable-throughput claims.

A more realistic runtime model is:

\[
T \approx T_\mathrm{serial}+
\max(T_\mathrm{CPU},T_\mathrm{GPU},T_\mathrm{bandwidth},T_\mathrm{I/O})
+T_\mathrm{join}+T_\mathrm{unhidden}.
\]

The terms must be evaluated per dependency window. Adding already-overlapped SSD and compute times would double-count work.

**Proposed initial policy:**

1. Place the shared expert on GPU and leave routed experts on CPU.
2. If beneficial, test GPU fractions of 25%, 50% and 75% of eligible routed work.
3. Assign whole experts using estimated useful operations and token counts.
4. Keep routing, PLE and dense projections on CPU during these experiments.
5. Reject configurations that reduce expert residency enough to increase total request time.

The optimum cannot be established from the available measurements. A fixed percentage of layers or tokens is particularly unlikely to be optimal across models.

### 2.7 End-to-end speed limits

Using R2's profiled 17.591 seconds, the following are **derived Amdahl-style scenarios**. All assume other costs stay fixed.

| Hypothetical improvement | Derived prefill | Derived speedup |
|---|---:|---:|
| Completely hide the shared expert products | 16.58 s | 1.06× |
| Double routed expert throughput | 15.79 s | 1.11× |
| Double dense projection throughput | 16.22 s | 1.08× |
| Eliminate expert SSD wait | 14.82 s | 1.19× |
| Double expert throughput and hide shared products | 14.78 s | 1.19× |
| Eliminate all routed expert compute | 13.98 s | 1.26× |

The last scenario is a mathematical limit for that isolated change.

The measured CPU hyper optimization alone achieved approximately a 10% total improvement. A substantial GPU project must therefore address several classes together or achieve useful concurrency.

---

## 3. Architecture

### 3.1 Preserve the general compiler

Introduce a versioned **Metal capability and execution description** alongside the existing lowering products.

The compiler already generates a per-operation driver and prefetch plan at `src/lower/general.c:577–690,1107–1118`. Reuse these abstractions.

The proposed description should contain:

```c
struct metal_op_desc {
    uint32_t op_id;
    uint32_t application;
    uint32_t kind;
    uint32_t input_layout;
    uint32_t output_layout;
    uint32_t precision_modes;
    uint32_t state_id;
    uint32_t capability_flags;
    uint32_t dependency_first;
    uint32_t dependency_count;
    uint64_t scratch_upper_bound;
};
```

This is illustrative ABI design.

Additional records describe matrix geometry, packed layout, rotation, activation, attention features, state representation and input/output lifetimes.

The capability registry should answer questions such as:

- Is this affine weight representation supported?
- Can the requested input shape be tiled safely?
- Does the operation require persistent state?
- Is that state CPU-owned, GPU-owned or shared?
- Can consecutive operations consume the same buffer?
- Which arithmetic variants are available?
- Is an independent branch available for concurrent execution?

There must be no model-name decision and no checkpoint-specific recognition.

#### Compiler responsibilities

1. Walk the lowered composition in stable application order.
2. Derive operation descriptors and legal backend sets.
3. Preserve existing plan indices and state ownership.
4. Identify independent branches and fusible chains.
5. Calculate checked workspace bounds.
6. Emit the required kernel variants in stable sorted order.
7. Emit the capability description and metadata required by the runtime.

#### Runtime responsibilities

1. Check device, archive, pipeline and memory availability.
2. Select among legally compiled variants.
3. Apply environment overrides.
4. Choose token tiles and expert placement from actual routes.
5. Manage SSD readiness, shared-memory lifetimes and synchronization.
6. Preserve CPU fallback and state consistency.
7. Report actual executed work.

Compiler determinism requires that host load, current free memory, live timing and route history never influence lowering.

Optional measured tuning should enter through a versioned target profile supplied explicitly to the compiler, consistent with the existing target/profile distinction documented at `docs/en/hardware/execution-units.md:18–20`.

### 3.2 Separate full-driver capability from partial eligibility

Keep `MODEL_GPU` as the legacy full-driver capability until the new backend can provide an equivalent complete execution path.

Add separate proposed metadata:

```c
#define MODEL_METAL_PLAN_VERSION 1
#define MODEL_METAL_HAS_OPS 1
#define MODEL_METAL_HAS_FULL_DRIVER 0
#define MODEL_METAL_HAS_EXPERT_SPLIT 1
```

The exact names are provisional.

Changes required:

- Replace the indexed all-or-nothing decision in `src/lower/general.c:1113–1114` with per-operation analysis.
- Preserve the full legacy driver prohibition for incompatible QSA compositions.
- Permit Metal compilation for independent operations in indexed schedules.
- Recompute the capability description during the staged QSA upgrade.
- Replace link-time `strstr` decisions in `src/emit/link.c:126–135` with a canonical evaluated capability record.

That last change matters because the retained schedule and the QSA addendum contain successive definitions and undefinitions. Searching raw text for a previous enabled definition is unsafe.

The staged upgrade must also preserve the existing integrity checks at `src/emit/staged_link.c:285–290,421–449`.

### 3.3 Execution mode semantics

| Request | Proposed behavior |
|---|---|
| `MODEL_PREFILL=cpu` | Preserve CPU behavior and permitted SME kernels. |
| `MODEL_PREFILL=neon` | Preserve NEON comparison path. |
| `MODEL_PREFILL=hybrid` | Execute a selected set of eligible GPU operation groups, with CPU-owned scheduling. |
| `MODEL_PREFILL=split` | Enable concurrent work distribution. Use existing dense token splitting where legal and whole-expert partitioning for eligible MoE schedules. |
| `MODEL_PREFILL=gpu` | Require the complete proposed GPU compute path. Report explicit incomplete coverage until it exists. |
| `MODEL_PREFILL=auto` | Preserve current qualified policy until measurements justify additional choices. |

The current `MODEL_HYBRID_OPS` mask at `runtime/native.c:208–212` is already using its eight available bits. Introduce a versioned wider selection mechanism, preferably symbolic operation names with a stable numeric representation internally.

Example proposed experimental controls:

```text
MODEL_METAL_OPS=shared
MODEL_METAL_OPS=experts,shared
MODEL_METAL_OPS=hyper,dense
MODEL_METAL_EXPERT_SHARE=0.50
MODEL_METAL_MIN_ROWS=32
MODEL_METAL_MATH=ordered
MODEL_METAL_MATH=matrix
MODEL_METAL_ASYNC=1
MODEL_METAL_DISABLE=1
```

Preserve `MODEL_HYBRID_OPS` for compatibility with existing fixtures.

`matrix` arithmetic and every other potentially numerical change must require explicit opt-in. The initial automatic policy remains unchanged.

### 3.4 Unified-memory buffer design

The current dense driver already uses no-copy weight buffers at `runtime/metal.m:193–207`. Hybrid similarly wraps the embedded operand payload at `runtime/metal.m:278–283`.

The expert implementation instead copies packed weights and activations at `runtime/metal_experts.m:83–98`, then copies results back at lines 117–120.

Replace the latter design.

| Resource | Proposed representation | Ownership |
|---|---|---|
| Immutable embedded core weights | Shared no-copy Metal buffer or validated large segments | Existing runtime |
| Mapped expert prefix | Shared no-copy views over live mapped regions | Expert tier |
| SSD-filled expert slots | Shared no-copy arena segments | Expert tier with GPU leases |
| Route indices and descriptors | Small shared buffers, double-buffered | Runtime scheduler |
| CPU/GPU activation boundaries | Shared persistent buffers | Execution plan |
| GPU-only intermediate products | Private scratch, reused by lifetime | Metal backend |
| Stateful DeltaNet and QSA buffers | Shared canonical state or explicitly owned private state | State manager |
| KV cache | Existing representation and storage when supported | Existing cache manager |
| PLE table | Existing streamed sidecar | CPU storage pipeline |

Apple requires a page-aligned no-copy allocation contained within one VM region, with a matching page-aligned region length. [Apple `makeBuffer(bytesNoCopy:...)` documentation](https://developer.apple.com/documentation/metal/mtldevice/makebuffer%28bytesnocopy%3Alength%3Aoptions%3Adeallocator%3A%29)

The implementation should validate:

- Base and length alignment using the actual VM page size.
- Single-region coverage.
- Device `maxBufferLength`.
- Segment and matrix offset overflow.
- Required shader-access alignment.
- Lifetime through completion of every referencing command.

The GPU should receive buffer indices and checked byte offsets. It should never receive arbitrary encoded host addresses from the CPU's `struct weight`.

Large arenas may need multiple Metal buffers. Split at page-aligned boundaries and keep each expert's required matrix range addressable. When this is impossible, use a small bounded staging fallback or the CPU.

**Unverified:** whether wrapping a large anonymous arena or the mapped prefix causes unacceptable residency, page wiring or driver overhead on this specific macOS installation. This requires a dedicated measurement before enabling it for the full expert budget.

### 3.5 Direct expert-slot access and SSD synchronization

The existing expert tier already supplies the required storage pipeline.

- Slot geometry and ownership: `runtime/native.c:2915–2952`.
- Compact slot allocation: `runtime/native.c:3179–3184,3360–3392`.
- Asynchronous reads: `runtime/native.c:3451–3504`.
- Ternary expansion: `runtime/native.c:3505–3518`.
- Release/acquire readiness: `runtime/native.c:3532–3544`.
- Assignment and batch acquisition: `runtime/native.c:3726–3806`.

Extend each visible slot with a generation and usage lease.

```text
FREE
  → READING
  → EXPANDING, when required
  → READY
  → CPU_IN_USE / GPU_IN_USE
  → READY
  → EVICTABLE
```

Multiple readers may coexist. No writer may reuse or shrink a leased region.

Proposed sequence:

1. `issue_experts` starts missing reads as today.
2. The runtime constructs route and matrix descriptors without touching incomplete bytes.
3. Ready experts are placed into a GPU submission batch.
4. Acquire the slot's ready word and verify its owner and generation.
5. Obtain a GPU read lease.
6. Encode the expert projections against the existing buffer and offset.
7. Commit after all CPU writes and expansions for those inputs have completed.
8. Release the lease only after command completion.
9. Permit reuse, eviction or page release.

Apple's Metal memory model requires CPU-produced data to be ready before command submission and appropriate synchronization before subsequent conflicting access. [Apple Metal resource synchronization](https://developer.apple.com/library/archive/documentation/Miscellaneous/Conceptual/MetalProgrammingGuide/Mem-Obj/Mem-Obj.html)

The present `expert_fit()` assumes it runs when kernels no longer own the slots (`runtime/native.c:3637–3679`). Asynchronous Metal invalidates that assumption.

The first implementation should drain GPU operations before a tier resize or mapped-prefix shrink. Later versions can defer shrinking individual leased segments.

A completion callback should publish a completion record. The existing scheduler thread should perform ownership transitions, eviction and accounting. This avoids introducing a second concurrent mutation path through the expert cache.

### 3.6 Command-buffer batching

The most damaging pattern today is:

```text
copy → encode → commit → wait → copy
```

`runtime/metal.m:319–332` calls `waitUntilCompleted` for every hybrid command.

`runtime/tech/moe.c:621–631` invokes an expert projection twice per slice, separated by CPU activation and quantization.

The existing tiny test even asserts two commands per expert batch at `tests/check_hybrid.py:38–40`.

This should be replaced by an encoder-oriented API modeled on `runtime/metal_loop.m:39–92`, which already chains multiple kernels inside a caller-owned encoder.

Proposed API structure:

```c
metal_pass_begin(...)
metal_encode_projection(...)
metal_encode_expert_group(...)
metal_encode_activation(...)
metal_encode_attention(...)
metal_pass_submit(...)
metal_pass_join(...)
```

The new normal operation should be:

```text
One command buffer
    gather selected activations
    grouped gate and up products
    activation, rotation and down preparation
    grouped down products
    write separate contribution rows
```

The scheduler joins only at the first consumer requiring those results.

For dense and hyper operations, multiple consecutive stages should share the same command buffer whenever the CPU does not need an intermediate result.

**Proposed batching limits:**

- Two in-flight batches initially.
- At most one submission per ready expert wave, allowing multiple dispatches inside it.
- A configurable maximum number of experts and routed rows per batch.
- No waiting for a full batch when an incomplete batch would expose CPU idle time.
- No command per token, head, affine group or individual matrix.

The exact maximum must be selected by measurement.

GM:3 illustrates the stakes. **Derived:** if each command incurred the measured 181 µs no-op wall cost, 10,000 serial command submissions would consume approximately 1.81 seconds. This is illustrative; real submission costs depend on batching, queue depth and workload.

### 3.7 CPU/GPU concurrency

#### First opportunity — shared expert

The shared expert and routed experts read the same input but produce independent contributions.

```text
CPU                      GPU                     SSD
──────────────────────────────────────────────────────────
Prepare shared input
Submit shared branch ──→ gate/up/mix
Route tokens             SiLU × up
Issue expert reads ────────────────────────────→ read slots
Run ready experts        down projection        read slots
Run newly ready experts  result available
Join shared result
Add routed contributions in order
Add shared contribution
Continue hyper write
```

The runtime already contains an armed shared-job abstraction at `runtime/tech/moe.c:321–355,966–1033`.

Extend it with a GPU-submitted state and independent output storage.

For the legacy staged driver, generate an attested, composition-derived execution wrapper or updated driver during linking. Verify its application indices, state indices, matrix descriptors and plan offsets before use. Preserve the original CPU driver if compatibility cannot be established.

#### Second opportunity — whole-expert splitting

`runtime/tech/moe.c:715–748,845–853` constructs stable routed-token lists in expert-ID order.

Reuse these lists and create a deterministic assignment for each expert.

```text
cost[e] = tokens[e] × useful_matrix_work[e]
          + estimated_unpack_cost[e]
          + estimated_activation_cost[e]
```

Initial assignment should depend on shape, route counts, precision and explicit split settings. Use a stable tie-breaking rule.

**Preserve one expert on one compute backend for its complete gate/up/down chain.** This avoids a synchronization boundary between projections.

Use separate output ranges for CPU and GPU tasks. Accumulate into the final residual in ascending expert-ID order, matching `runtime/tech/moe.c:358–387,188–190`.

Floating-point atomic addition into a shared token output is inappropriate because execution order would become scheduling-dependent.

SSD readiness may alter the order of work submission. It should not alter an arithmetic backend assignment in deterministic experimental mode.

#### Layer and token splitting

The existing dense split driver runs a GPU prefix and CPU suffix concurrently, coordinating through layer-specific KV readiness (`runtime/native.c:4773–4800`, `runtime/metal.m:698–735`).

Keep that path for compatible dense architectures.

For recurrent models, a CPU suffix also depends on the GPU prefix's DeltaNet state, convolution history, PLE context and optionally indexer state. These dependencies make general token splitting much more complex.

The first general split implementation should therefore use independent experts and branches within a layer.

Executing consecutive dependent layers simultaneously is unsafe unless the scheduler proves that all required state and tensor dependencies have been satisfied.

### 3.8 Memory charging

Metal allocations must participate in the existing memory budget.

`runtime/native.c:497–513` implements page-rounded memory charging. `expert_fit` dynamically adapts the tier to remaining memory.

Define:

\[
M_\mathrm{GPU,new} =
M_\mathrm{private}
+M_\mathrm{shared,new}
+M_\mathrm{descriptors}
+M_\mathrm{state,extra}
+M_\mathrm{fallback}
\]

No-copy views of already charged live weights or slots must not be charged as duplicate weight payloads. Any observed additional physical residency or driver allocation needs separate accounting.

Avoid unbounded routed-output buffers.

**Derived from S and the default block size:**

| Buffer | Approximate size |
|---|---:|
| One FP32 model-width block | 8 MiB |
| One expanded hyper block | 32 MiB |
| Routed output for all 8,192 assignments | 64 MiB |
| Gate and up FP32 rows for all assignments | 32 MiB |
| One FP32 DeltaNet state | 2 MiB |
| All 30 FP32 DeltaNet states | 60 MiB, excluding convolution rings |

A batch of 1,024 routed rows would require approximately 8 MiB for FP32 down contributions and 4 MiB for separate gate/up results, derived. Intermediate reuse and fusion can reduce this.

At a largest slot size of 1,687,552 bytes:

- **Derived:** 64 MiB of additional scratch competes with approximately 40 largest slots.
- **Derived:** 128 MiB competes with approximately 80.

The actual compact-slot loss must be calculated through `slot_at()` and `expert_slots_fit()`.

Proposed allocation order:

1. Reserve core, request state and KV requirements.
2. Preserve the minimum expert-slot floor.
3. Calculate Metal workspace from live tensor intervals.
4. Fit the largest permissible submission batch.
5. Charge its persistent allocation.
6. Recalculate active slots before issuing reads.
7. Fall back or shrink the batch when the budget is insufficient.
8. Release prefill-only GPU workspace before granting additional decode residency.

`runtime/native.c:6388–6413` already has a conservative hybrid budget and expert headroom calculation. Generalize it to the complete resource plan.

The current KV-spill restrictions at `runtime/native.c:6205–6216` should remain in force until a separate compatible implementation exists.

---

## 4. M4 kernel plan and numerical behavior

### 4.1 Retain and modernize the existing dense kernels

The dense implementation is already a useful foundation.

`runtime/prefill.metal:61–110` uses four SIMD groups, 8×8 matrix fragments, half inputs and FP32 accumulation.

Lines 112–122 instantiate existing variants:

- 64×64
- 64×32
- 64×16
- 32×32
- 32×16

These dimensions describe output rows × tokens.

The existing staging variants use a 64-column step or a 32-column step with optional double buffering.

Extract the common packed-weight decoder, matrix staging, fragment accumulation and output handling into reusable Metal includes. Preserve separate wrappers for dense and grouped dispatch.

The existing dense shader assumes shape and padding properties provided by its own driver. The general version must add checked tail handling, independent strides and explicit input/output extents.

Do not expose padded token results to later stages.

### 4.2 Proposed matrix tiles

| Output rows × tokens | K step | Staging | Derived threadgroup bytes | Intended use |
|---|---:|---|---:|---|
| 64×64 | 32 | Double | 16 KiB | Large dense and BF16 products |
| 64×32 | 32 | Double | 12 KiB | Medium expert groups |
| 64×16 | 32 | Double | 10 KiB | Smaller expert groups |
| 32×32 | 32 | Double | 8 KiB | Lower register pressure |
| 32×16 | 32 | Single | 3 KiB | Small or irregular tails |
| 64×64 | 64 | Single, padded to 72 | 18 KiB | Existing dense alternative |

The staging sizes are derived from half-precision tiles of both operands. They exclude additional scratch, reductions and register usage.

The FP32-input BF16 implementation needs a separate calculation. For example, a 32×32 output tile with a 32-column K step and FP32 staging requires 8 KiB per stage, derived.

Begin with 128 threads per threadgroup, matching the existing four-SIMD-group arrangement. Validate `threadExecutionWidth`, maximum threads, static memory usage and pipeline-specific resource limits.

Larger tiles increase weight reuse but can reduce occupancy through register pressure. Select them from a measured shape table, not a universal rule.

### 4.3 Packed 2/3/4-bit weight dequantization

The current format consists of four-row tiles, FP16 row units, and groups of 64 columns containing scale codes, signed half-step zeros and interleaved payloads (`runtime/prefill.metal:3–4`, `runtime/metal_experts.metal:5–25`).

For row unit \(u\), scale code \(s\), signed zero code \(z\) and decoded weight code \(c\):

\[
w=(c-z/2)su.
\]

Use compile-time bit-width specialization.

- **Q4:** extract low and high nibbles.
- **Q2:** extract four two-bit positions per byte.
- **Q3:** extract the lower two bits and combine the separated high bitplane.
- **Ternary:** consume the already expanded two-bit compute representation.
- **Mixed experts:** select independent gate/up and down specialization from `expert_matrix`.

Cooperatively read packed words, decode once into threadgroup memory and reuse across token fragments.

Do not materialize a complete FP16 weight copy in unified DRAM.

Preserve the explicit tiny-FP16-unit widening used by `runtime/metal_experts.metal:5–12` in the exact path. A native half conversion can change behavior for tiny values.

Maintain separate capability predicates for affine and table encodings. The latter are excluded by the current dense capability rule at `src/lower/lower.c:370–375`.

### 4.4 Two distinct mathematical paths

#### Ordered path

This is the correctness and low-risk modernization path.

Retain the arithmetic of the current expert shader at `runtime/metal_experts.metal:33–65`.

For each group, preserve:

- Integer dot products.
- Optional residual activation plane.
- Scale and sum statistics.
- Centered correction.
- Ordered FP32 FMA epilogue.

Further optimization can include vectorized loads, cooperative unpacking and additional token reuse. Preserve the integer accumulation and final group ordering.

`tests/test_metal_ops.m:95–183` already verifies exact agreement of the existing single and paired kernels with an integer-dot/FP32 oracle.

That result applies to their supported arithmetic. It does not establish equivalence with the SME implementation.

The CPU SME path prepares different activation spans and operand representations at `runtime/native.c:2081–2087,2229–2255`.

#### Matrix path

This is the performance candidate.

```text
Packed weights
    → decode into FP16 tiles
    → FP16 matrix operands
    → simdgroup_matrix
    → FP32 accumulators
    → FP32 epilogue
```

This path removes the groupwise integer activation approximation if it consumes rotated FP16 activations.

It can differ from both CPU NEON and SME because of:

- Weight rounding to half.
- Activation rounding.
- Different activation quantization.
- Different accumulation order.
- Fused multiply-add semantics.
- Subnormal and transcendental behavior.

It must remain behind an explicit numerical flag.

A third, later experiment could consume integer activation codes through matrix fragments where the implementation preserves exact intermediate integer values and applies group correction separately. Its speed and equivalence are unverified. Do not assume Apple GPU integer matrix throughput from NEON or SME capabilities.

### 4.5 Grouped expert GEMM

Use an array of descriptors constructed once per ready wave.

```c
struct expert_gpu_job {
    uint32_t first_route;
    uint32_t route_count;
    uint32_t weight_segment;
    uint32_t gate_bits;
    uint32_t down_bits;
    uint64_t gate_offset;
    uint64_t up_offset;
    uint64_t down_offset;
    uint64_t output_offset;
};
```

Bucket jobs by compatible compute format, dimensions and tile choice.

Dispatch a flattened list of output tiles. Each tile identifies its expert, output row range and routed-token range.

This avoids padding all experts to the largest group and avoids launching a command buffer per expert.

Proposed starting dispatch policy:

| Tokens assigned to an expert | Candidate |
|---:|---|
| 1–3 | CPU |
| 4–15 | CPU or measured narrow GPU tile |
| 16–31 | 32×16 or 64×16 |
| 32–63 | 64×32 or 32×32 |
| 64 and above | 64×64 with tail tile |

These are proposed exploration bins. The final thresholds must come from measured workload distributions and concurrent timings.

#### Fused epilogue

The current GPU chain returns gate and up to CPU for `moe_activate` and `quant_prepare` at `runtime/tech/moe.c:625–631`.

Replace that with:

1. Complete both gate and up projections.
2. Apply the required SiLU or capped activation.
3. Apply the down-input rotation.
4. Produce either FP16 down activations or ordered integer planes.
5. Execute down projection.
6. Write the contribution into its independent output range.

The 128-wide rotation blocks can span multiple output tiles. A threadgroup-local fusion is safe only when the complete rotation block is available.

The first implementation should therefore use an intermediate activation kernel in the same command buffer. Introduce tighter fusion later where tile ownership proves it safe.

### 4.6 BF16, shared expert and hyper-connections

The baseline BF16 shader widens BF16 weights using a left shift into FP32 bit patterns (`runtime/metal_ops.metal:69,92–99`).

Use three variants.

| Variant | Input and accumulation | Numerical policy |
|---|---|---|
| Ordered | Exact BF16 widening, FP32 inputs, existing CPU reduction order | Candidate for bit-exact qualification |
| FP32 matrix | Exact widening, FP32 fragments and accumulation | Opt-in because reduction order changes |
| Reduced-precision matrix | FP16 or supported BF16 fragments, FP32 accumulation | Opt-in with numerical qualification |

Native BF16 matrix availability and performance for the selected MSL/compiler target must be established through offline compilation and parity tests. The design must retain a widening fallback.

Do not convert BF16 weights indiscriminately to FP16. BF16 can represent a much larger exponent range. A reduced-precision path must check range, overflow, tiny values and representative outliers.

#### Shared expert

Encode the gate, up and optional mixing gate against the same input. Follow with SiLU multiplication and down projection.

The mixing gate has one output row. Use a small reduction kernel instead of paying for a full matrix tile.

The final shared contribution should preserve the sigmoid weighting and addition order at `runtime/tech/moe.c:1020–1032`.

#### Hyper

Implement a complete hyper-read chain:

```text
Expanded carry H
    → per-stream RMS
    → down and injection projections
    → scaled SiLU
    → up projection
    → sigmoid-based stream mix
    → output and injection coefficients
```

Preserve the optional missing injection projection for final merge. Preserve the `first` row selection used at F:154–155.

The initial write stage can remain CPU-owned. A later GPU hyper write should keep the required state visible to existing consumers, including the callback semantics at `runtime/tech/hyper.c:45–63`.

The principal optimization is eliminating redundant materialization of normalized carry and expanded mixed products. Explore a fused up/mix epilogue after the tiled BF16 implementation is correct.

### 4.7 DeltaNet

`runtime/tech/deltanet.h:3–16` defines a tiled state layout indexed by value-head, value-column tile, key dimension and 32-column inner tile.

Preserve this layout for direct interoperability.

#### Phase A — direct recurrent reference

- Assign independent value-head and value-column tiles to GPU workgroups.
- Process time in ascending order.
- Keep a tile of state resident across multiple token steps.
- Compute the two state projections and update from the same previous state.
- Commit the final state exactly once per completed interval.

The recurrence implemented at `runtime/tech/deltanet.c:3–7,74–127` is:

\[
\delta_t=\beta_t(v_t-e^{g_t}S_{t-1}^{T}k_t)
\]

\[
S_t=e^{g_t}S_{t-1}+k_t\delta_t^T
\]

\[
o_t=e^{g_t}S_{t-1}^{T}q_t+(k_t^Tq_t)\delta_t.
\]

Use FP32 for state, decay, reductions and updates initially.

For \(d_k=128\), a 32-column FP32 state tile occupies 16 KiB, derived. A smaller 16-column tile requires 8 KiB. Evaluate register pressure and local-memory traffic before selecting one.

#### Phase B — chunked scan

Port the WY formulation described at `runtime/tech/deltanet.c:9–15,195–241,274–312`.

Proposed chunk candidates are 16, 32 and 64 tokens.

Use:

- Matrix products for local Gram matrices.
- FP32 cumulative gates and decay.
- A stable triangular solve.
- FP32 persistent state.
- Masked padding that leaves the state unchanged.

The runtime currently selects direct scans by default on QSA-capable builds at `runtime/native.c:6191–6192`. A chunked GPU variant will change arithmetic order and must be independently qualified.

#### Convolution and preparation

Preserve the exact causal history described at `runtime/tech/deltanet.c:24–69`.

Compute against a snapshot of prior ring contents and the current block. Update the ring once after its readers finish. Do not let parallel token writes destroy earlier taps.

Fuse channel convolution with SiLU where possible, then combine Q/K normalization and gate preparation into subsequent device stages.

Do not copy the full recurrent state between CPU and GPU for each block. Prefer shared persistent state with a clear ownership transition.

### 4.8 QSA and indexed attention

Implement this in increasing order of risk.

**Stage 1 — GPU consumer of CPU-prepared attention.**

Keep CPU code responsible for:

- Packed query/gate separation.
- Q/K normalization.
- Partial rotary embedding.
- Indexer state and selection.
- KV storage and cache format.
- Final output gate initially.

Relevant implementations are `runtime/tech/attention.c:1235–1267,1288–1300,1435–1469` and `runtime/tech/qsa_driver.c:80–140`.

Add a Metal attention kernel supporting a 256-wide head, grouped query sharing, causal clipping and an optional selection mask.

The existing hybrid path rejects widths above 128 at `runtime/metal.m:528–532,574–578`.

Use 16-key tiles for an initial implementation. **Derived:** one FP16 K/V tile with a 256-wide head consumes 16 KiB. An eight-query FP32 tile adds 8 KiB, leaving approximately 8 KiB within the nominal 32 KiB threadgroup budget for other local storage. Actual compiler resource use must be verified.

Preserve online FP32 softmax and process selected positions in physical order.

**Stage 2 — sparse block skipping.**

`runtime/tech/qsa.h:25–28,41–87` defines important selection semantics:

- Earlier groups win score ties.
- Only completed groups participate in ranking.
- The incomplete final group remains visible.
- The mask is expressed in physical position order.

The GPU should skip entirely empty tiles and mask partial tiles before softmax normalization. The attention kernel must never read future tokens.

Keep bounded partial reduction geometry compatible with `runtime/tech/attention.c:46–53,1442–1448`.

**Stage 3 — GPU indexer, if justified.**

The source configuration at `/Users/mac/Projects/Personal/active/modelc/data/models/qwen4-35b-a3b/config.json:21–25` specifies an index budget of 2,048 and compression ratio four. These fields are mapped by `src/frontend/recipes.c:97–99` and `src/frontend/compose.c:205`.

**Derived:** a 2,000-token prompt does not exercise sparse group rejection for this configuration, even with indexing enabled. The first interval beyond the completed-group limit occurs when a 513th group becomes complete.

A 4,096-token indexed test is therefore essential. Include explicit `MODEL_QSA=1` arms because the default test configuration does not enable sparse selection.

Move indexer computation to GPU only after proving deterministic group selection and identical state transitions. Near-boundary index scores can change the context seen by the model.

### 4.9 Rotations, quantization and norms

For ordered activation preparation, port the behavior of `runtime/native.c:1174–1215`.

Preserve:

- Hadamard butterfly order.
- Sign application and normalization.
- Quantization group size.
- Peak reduction and rounding-to-nearest-even.
- Activation sum.
- Optional residual plane.
- Unrepresented residual sum.
- Centered correction.

For the SME arithmetic mode, separately preserve its span selection and scaling if an exact replica is developed.

The existing dense GPU rotation at `runtime/prefill.metal:165–178` is a useful implementation base, but its final FP16 representation differs from the CPU integer paths.

Avoid global fast-math changes. The current linker compiles hybrid Metal with `-fno-fast-math -ffp-contract=off`, while dense Metal uses different options (`src/emit/link.c:146–158`).

Maintain strict and experimental variants as separate compilation units or equivalently isolated shader functions.

### 4.10 Numerical qualification

Classify every optimization before enabling it.

| Change | Default policy |
|---|---|
| Buffer reuse, no-copy slots, command batching | May become default after bitwise verification, with kill switch |
| Exact integer unpacking and ordered epilogue | May become default after bitwise verification |
| Different accumulation tree | Off |
| FP16 activation conversion | Off |
| BF16-to-FP16 conversion | Off |
| Split-K reduction | Off |
| Different DeltaNet scan formulation | Off |
| Changed transcendental implementation | Off |
| Changed router or index ranking | Off pending stronger qualification |

The existing `numerics` step measures last-position logits over five domains and 512/2,000-token prompts (`tools/final_test.sh:647–654,685–724`).

It calculates maximum absolute logit difference, KL divergence, top-1 agreement, rank and margin. Its current relative thresholds are 0.5× and 2× NEON KL.

Add three explicit acceptance levels.

**Exact**

- Compare the raw FP32 logit arrays byte for byte.
- Require identical route IDs, masks and state bytes where the operation claims exactness.
- Require identical generated tokens.
- Require repeated execution to reproduce the same results.

A zero calculated KL alone is insufficient proof of bit identity.

**Numerically equivalent candidate**

- Report every domain and prompt independently.
- Compare KL and maximum differences against NEON and SME variants.
- Inspect every top-1 change against its original logit margin.
- Reject unexpected NaN or infinity changes.
- Require deterministic repeatability.

The current `logit_gap` filters nonfinite pairs at `tools/final_test.sh:688–689`. Add an explicit nonfinite comparison before this filtering.

**Production candidate**

- Pass the existing model quality gate in addition to prefill numerics.
- Check generated-token identity and record the first divergence.
- Validate subsequent CPU decode from GPU-produced state.
- Require explicit user qualification before promoting changed arithmetic.

A changed token near a tie is evidence requiring investigation. It does not alone identify an implementation bug or prove quality equivalence.

---

## 5. Work breakdown and acceptance tests

Each numbered item is intended as a separately committable and independently testable change. No commits are proposed as part of this read-only review.

Classification:

- **G — Groundwork:** general infrastructure or low-risk modernization.
- **E — Enabling:** a general capability required by the Qwen4 composition.
- **X — Experimental:** performance or numerical behavior requiring explicit opt-in.

### Phase I — Establish a trustworthy Metal baseline

| Step | Scope | Change | Acceptance |
|---|---|---|---|
| 1 | G | Add per-operation Metal metrics and fallback reasons. | Mocked runtime tests distinguish requested, available and executed backends. Zero GPU work cannot qualify as a GPU result. |
| 2 | G | Extend `final_test.sh` variant handling to include Metal in kernels, numerics and check. | Extend `--selftest` to cover successful dispatch, missing GPU, partial fallback, failed pipeline and numerical divergence. |
| 3 | G | Modernize offline archive generation and strict pipeline loading. | Every exported required kernel loads from an offline archive. Deliberately missing entries produce a controlled failure without online compilation. |
| 4 | G | Extract reusable packed-weight and matrix helpers from `prefill.metal`. | Existing tiny dense GPU and split tests remain valid. Compare old/new outputs across tile variants and tails. |
| 5 | G | Add Metal parity fixtures for dense GEMMs, BF16, activation preparation and mixed descriptors. | Exact variants match their CPU oracle. Numerical variants report bounded errors and remain opt-in. |

Existing entry points:

- `Makefile:128–140`
- `tests/test_metal_ops.m:23–54,95–183,186–256`
- `tests/link.sh:1–35`
- `tests/features.sh:2–7`
- `tests/check_hybrid.py:27–48,63–91`

#### Offline pipeline requirement

`runtime/metal_archive.sh:16–25` already extracts compute symbols, uses `metal-tt` and combines the AIR and native libraries.

`docs/roadmap/runtime.md:67–72` records successful M4 use with `MODELC_METAL_ARCH=applegpu_g16g` after online pipeline creation failed with XPC 141.

Keep this path.

The production pipeline creation at `runtime/metal.m:111–116` passes `MTLPipelineOptionNone`. The parity test at `tests/test_metal_ops.m:27` specifically uses `MTLPipelineOptionFailOnBinaryArchiveMiss`.

Adopt the strict option for archive-required execution, and reject a missing archive explicitly before pipeline creation. `runtime/metal_pipeline.h:35–42` currently falls through to ordinary pipeline creation when no archive is present.

Apple documents the strict archive-miss behavior through [MTLPipelineOptionFailOnBinaryArchiveMiss](https://developer.apple.com/documentation/metal/mtlpipelineoption/failonbinaryarchivemiss).

Add a stable variant manifest keyed by kernel identity, math mode and target architecture. Avoid runtime source compilation or unarchived specializations.

**Go/no-go A:** archive coverage, error reporting and tiny parity must be reliable before starting performance experiments.

### Phase II — General execution infrastructure

| Step | Scope | Change | Acceptance |
|---|---|---|---|
| 6 | G | Emit a versioned capability description and distinguish full from partial coverage. | Lower the same fixtures twice. Generated descriptions and capability sets are identical. Unsupported operations retain CPU capability. |
| 7 | E | Preserve partial Metal support during indexed lowering and staged upgrade. | Extend `tests/check_qsa_upgrade.py` to check enabled and disabled hybrid builds, unchanged original artifacts, CPU QSA correctness and actual independent Metal dispatch. |
| 8 | G | Introduce encoder-oriented operation APIs and reusable command contexts. | Tiny Inkling combined execution preserves existing score tolerance, reduces commands and no longer assumes two commands per expert. |
| 9 | G | Add checked no-copy buffer views and a page-rounded workspace planner. | Test alignment rejection, segment limits, allocation failure, one-byte budget boundaries, pressure and fallback. |
| 10 | E | Add legacy-compatible independent shared-branch scheduling. | Freshly lowered and retained-style tiny drivers execute the same operation order and produce identical CPU results. |

### Phase III — First real performance opportunity

| Step | Scope | Change | Acceptance |
|---|---|---|---|
| 11 | G/X | Implement tiled BF16-to-FP32 GEMM alongside the ordered shader. | Compare partial panels, very short output dimensions, odd token counts and multiple projection sets against the CPU implementation. |
| 12 | E/X | Encode the complete shared expert as one asynchronous GPU operation group. | Tiny gated and ungated MoE fixtures verify shared output, ordered accumulation, early completion, late completion and GPU failure recovery. |
| 13 | E/X | Implement complete hyper-read offload and its BF16 products. | Extend `test_hyper_native` with GPU comparisons for stream normalization, injection, final merge and multiple prompt blocks. |

**Go/no-go B — user-run real-model measurement.**

Compare:

- Default SME.
- SME hyper.
- SME shared expert.
- SME hyper plus SME shared expert.
- GPU shared expert with CPU routed experts.
- GPU shared expert plus SME hyper.
- GPU hyper separately.

Use the same memory budget, input tokens and cache configuration.

**Proposed acceptance:** require at least a 3% repeatable end-to-end prefill improvement over the best numerically acceptable CPU comparison, or a separately demonstrated energy advantage without latency regression.

This 3% threshold is a proposed engineering decision, not a measured noise limit.

If the shared expert loses despite its independent execution, investigate queue overhead, scratch residency, CPU interference and actual overlap before investing heavily in additional small offloads.

### Phase IV — Routed experts and CPU/GPU split

| Step | Scope | Change | Acceptance |
|---|---|---|---|
| 14 | G | Add expert-slot leases and completion-aware eviction. | Extend expert I/O tests with delayed completion, slot reuse, pressure, cancellation and repeated generation changes. |
| 15 | E | Bind mapped experts and completed SSD slots without packed-weight copies. | Compare buffers and results across resident prefix, compact slots, fixed slots and in-place ternary expansion. Verify zero staging bytes for eligible weights. |
| 16 | E | Accept independent gate/up and down widths in ordered GPU projection. | Test all supported affine combinations plus ternary in either projection. Confirm packed offsets against `expert_matrix`. |
| 17 | X | Implement grouped tiled GEMM and descriptor-based multi-expert dispatch. | Test varied route counts, empty experts, tails, bounds and mixed widths against an independent CPU reference. |
| 18 | X | Implement device-side activation, rotation and down-input preparation. | Validate ordinary and capped SwiGLU, rotation blocks, residual planes and final contribution rows independently. |
| 19 | X | Add deterministic whole-expert CPU/GPU partition and ordered reduction. | Force 0%, partial and complete eligible GPU assignment. Inject different SSD completion orders and verify repeatable output and correct slot lifetimes. |

The existing expert-related tests available for extension include the targets listed at `Makefile:226–234` and the integer-dot oracle in `tests/test_metal_ops.m:95–183`.

**Go/no-go C — user-run real-model measurement.**

Use an explicit share sweep and report:

- Eligible and executed GPU expert groups.
- Routed rows and useful operation share.
- Effective CPU and GPU throughput.
- Time waiting for GPU completion.
- CPU/GPU overlap.
- SSD bytes, exposed read wait and cache misses.
- Peak workspace and active slots.
- Whole-request energy and temperature behavior.
- Logit differences and generated-token identity.

**Proposed continuation criterion:** at least a 5% repeatable prefill improvement against the best qualified CPU configuration, with acceptable quality and no unexplained increase in SSD traffic.

If GPU experts provide lower individual throughput but improve total latency through concurrency, retain the split path. If grouped matrix kernels fail to improve complete requests, stop expanding expert offload and preserve the CPU implementation.

### Phase V — Dense projection modernization

| Step | Scope | Change | Acceptance |
|---|---|---|---|
| 20 | G | Expose existing dense matrix kernels to arbitrary projection descriptors. | Tiny Qwen2/Qwen3 tests cover differing input/output widths, multiple projections and all retained dense variants. |
| 21 | X | Compare staging, subgroup tiles and bounded split-K. | Verify tails and short prompts. Exact staging variants preserve output bytes. Changed summation order remains explicitly gated. |
| 22 | E/X | Integrate dense projections into general attention and DeltaNet preparation. | Tiny general compositions verify packed query/gate output, shared input preparation and CPU continuation after Metal products. |

**Go/no-go D:** measure the actual linear projection and attention shapes against SME. Retain Metal only where total producer-to-consumer latency improves or where GPU-resident composition makes the complete stage faster.

### Phase VI — Stateful GPU computation

| Step | Scope | Change | Acceptance |
|---|---|---|---|
| 23 | E | Implement causal DeltaNet convolution and preparation. | Compare ring contents across prompt boundaries, short blocks and reset against `runtime/tech/deltanet.c`. |
| 24 | E/X | Implement direct tiled FP32 recurrence. | Extend `test_deltanet_native` to compare output, final state and subsequent CPU decode against the existing direct reference. |
| 25 | X | Implement chunked DeltaNet matrix scan. | Compare direct, CPU chunked and GPU chunked execution at chunk boundaries, partial chunks and long repeated sequences. |
| 26 | E | Add 256-wide GQA attention with CPU-owned KV. | Test packed gates, partial rotary dimensions, Q/K norms, varying heads and attention tails. |
| 27 | E/X | Add indexed CPU-mask consumption and sparse tile skipping. | Extend `tests/test_qsa_native.c:280–335` with GPU mask consumption, complete/incomplete groups, ties and state reset. |
| 28 | X | Evaluate GPU indexer and PLE products independently. | Require exact group selection or separately qualified numerical behavior. Preserve hash order, PLE ring state and CPU decode continuation. |

**Go/no-go E:** measure DeltaNet and attention independently. A real 2,000-token result is insufficient to qualify sparse attention. Include a prompt exceeding the actual index budget with QSA enabled.

The PLE product path should remain low priority. `runtime/tech/ngram_sidecar.h:17` limits published chunks to 16 tokens, and the real profile attributes only 185.4 ms to its BF16 products. Its exposed table reads currently cost more.

### Phase VII — Complete execution and automatic selection

| Step | Scope | Change | Acceptance |
|---|---|---|---|
| 29 | G/E | Combine supported consecutive device operations into larger execution segments. | Verify state ownership transitions, buffer lifetime reuse and fault handling across every segment boundary. |
| 30 | E | Enable full general GPU mode only for complete supported plans. | Tiny dense, MoE and recurrent fixtures prove actual declared coverage. Missing capabilities produce truthful diagnostics. |
| 31 | G | Add measured, target-profile-based automatic selection. | Verify deterministic lowering, fallback under pressure, explicit overrides and no regression of previous automatic CPU decisions. |
| 32 | G | Update documentation, capability reporting and experiment records. | Document numerical modes, measured crossover points, supported layouts, memory costs and remaining unsupported combinations. |

### 5.1 Required harness improvements

The present harness already has a useful foundation, but it does not yet qualify Metal comprehensively.

| Current behavior | Required change |
|---|---|
| `PREFILL_ARMS` includes GPU, split and hybrid at `tools/final_test.sh:398–401`. | Add operation-specific Metal variants, explicit masks and mixed CPU/GPU combinations. |
| `kernels` rejects GPU/split by stderr and hybrid by command count at lines 605–612. | Require positive executed-work counters and the requested coverage for every backend. |
| The profiler compares CPU and `FLAG_ARMS` at lines 442–458. | Add Metal variants to the profiled arm registry. |
| `numerics` constructs CPU-only flag variants at lines 717–724. | Use the same backend registry and reject silent fallback. |
| `check` uses `FLAG_ARMS` at lines 780–791. | Add every candidate's generated-token comparison. |
| `energy` covers CPU modes at lines 854–863. | Include GPU candidates with the same prompt and output workloads. |
| Existing metrics include aggregate hybrid command count and GPU time at `runtime/native.c:5835`. | Add per-operation coverage, staging, waiting, memory and concurrency metrics. |

Proposed per-request instrumentation:

```text
metal_requested_backend
metal_executed_backend
metal_fallback_reason
metal_commands
metal_dispatches
metal_device_ms
metal_encode_ms
metal_cpu_wait_ms
metal_overlap_ms
metal_weight_stage_bytes
metal_activation_stage_bytes
metal_scratch_peak_bytes
metal_slots_displaced
metal_expert_rows
metal_expert_useful_ops
metal_expert_width_histogram
metal_op_coverage
```

Distinguish command-buffer elapsed time, GPU execution intervals and CPU waits. Summed device timestamps from overlapping buffers do not directly equal wall time.

Retain CPU profiling scopes separately. The current profiling initialization occurs after the full GPU early-return paths at `runtime/native.c:4817–4839`, so instrumentation must move high enough to observe those requests too.

### 5.2 Future real-model qualification protocol

The following commands describe the future user-run experiments after the corresponding implementation steps. They were not executed.

First validate offline pipelines and tiny models.

```sh
MODELC_METAL_ARCH=applegpu_g16g make metal-test
```

Then validate the harness.

```sh
tools/final_test.sh --selftest
```

For the first linked real-model candidate:

```sh
MODELC_METAL_ARCH=applegpu_g16g \
MODELC_METAL_HYBRID=1 \
tools/final_test.sh --steps link,check,numerics,kernels
```

For subsequent comparisons using the same linked binary:

```sh
tools/final_test.sh --steps check,numerics,kernels
```

For the extended qualification campaign after adding GPU energy arms:

```sh
tools/final_test.sh --steps kernels,numerics,check,energy
```

Record at minimum:

- 64, 512 and 2,000 token kernel profiles.
- 512, 2,000 and 4,096 token unprofiled backend comparisons.
- Explicit QSA off/on comparison at 4,096.
- Existing five-domain numerical suite.
- A first-divergence report for generated tokens.
- Both cold and repeated-request behavior.
- Matched memory and slot budgets.
- Thermal status and energy counter validity.
- Decode performance following GPU prefill.

Use balanced execution ordering. Repeat finalists sufficiently to resolve differences from run-to-run variation. Avoid running every possible experimental combination on the real model before eliminating weak candidates with tiny and synthetic tests.

---

## 6. Ranked risks and open questions

### 1. GPU arithmetic may remain slower than SME — Critical

The repository's own expert benchmark establishes a large gap between the current Metal implementation and CPU prefill.

The CPU is already near a strong useful-throughput ceiling on several dense projections. The newer SME hyper variant further reduces the total opportunity.

**Mitigation:** make grouped matrix throughput and end-to-end overlap explicit decision gates. Keep CPU-first automatic execution until there is evidence for changing it.

### 2. Command submission and synchronization can consume all gains — Critical

The measured tiny hybrid request took 297.41 ms for 15.00 ms of GPU execution. GM:3 separately reports approximately 181 µs for a no-op command buffer wall interval.

A design that repeatedly copies intermediate tensors and waits for individual projections is unlikely to be competitive.

**Mitigation:** asynchronous segment encoding, grouped expert dispatch, persistent buffers and explicit measurements of host waiting and staging.

### 3. Expert residency can decrease enough to negate compute savings — Critical

The model's expert sidecar alone is approximately 14.78 GB, derived from S:247. The PLE sidecar adds roughly 9.23 GB of streamed data, derived from S:34. The standard test uses an 8 GiB runtime memory budget.

Leveraging unified memory does not create additional physical capacity.

The existing SSD study records a saturation region around 3.4–3.5 GB/s for its uncached expert workload (`docs/measurements/evidence.md:257`). These are historical measurements for a particular file and access pattern.

**Derived illustration:** an additional 3.5 GB of exposed expert reads could consume roughly one second at 3.5 GB/s. The actual cost depends on overlap, read size, cache state and the current file layout.

**Mitigation:** account for every persistent allocation, bound submission batches and report lost resident capacity alongside timing.

### 4. Numerical changes can alter routing and recurrent state — Critical

The existing SME hyper experiment demonstrated that a faster implementation can diverge from the default at generated token 2 despite passing the shorter token check.

A small error in an MoE router can change the selected experts. A small DeltaNet deviation can propagate through a long recurrent sequence. A changed QSA ranking can expose different context.

**Mitigation:** protected arithmetic modes, intermediate checks, route and mask comparisons, multi-block state tests, last-position logits and subsequent decode verification.

### 5. Slot lifetime and state corruption during asynchronous execution — Critical

The current runtime assumes synchronous completion before slot reuse and page release. A missing GPU lease can cause the shader to read a newly assigned expert or unmapped prefix.

A failed GPU command that partially writes persistent state presents a similar risk.

**Mitigation:** generation-aware leases, completion queues, deferred eviction and explicit commit points for stateful operations.

Initially, stateful GPU operations should write into separate charged output state. Commit only after success. If state is mutated in place and execution fails, invalidate the request state and replay from a known valid prefix, or fail the request explicitly when replay is unavailable.

Do not rerun an operation against partially updated state.

### 6. CPU/GPU bandwidth and thermal interaction — High

The GPU and CPU operate within the same memory and power envelope. Their isolated throughput measurements do not establish combined throughput.

GPU activity may reduce SME frequency, increase SSD wait exposure, reduce sustainable memory bandwidth or increase thermal throttling.

The existing harness observes CPU speed limits at `tools/final_test.sh:144–164`. That does not establish GPU frequency stability.

**Mitigation:** compare standalone CPU, standalone GPU and concurrent operation at matched work. Record long-run behavior and thermal state separately from short, cold results.

### 7. Energy could regress even when prefill improves — High

The specific energy comparison needs clarification.

R2:686–691 reports:

| Variant | Whole-run process energy |
|---|---:|
| NEON | 346 J |
| Default SME | 303 J |
| SME with hyper enabled | 231 J |

**Derived:**

- Default SME consumes approximately **12.4% less** energy than NEON in this report.
- SME hyper consumes approximately **23.8% less** energy than default SME.
- SME hyper consumes approximately **33.2% less** energy than NEON.

The 24% figure recorded at `docs/roadmap/runtime.md:287` refers to the hyper optimization against the default. I could not verify a 24% default-SME-versus-NEON reduction in the two supplied reports.

These figures are process energy over the whole run, including generated tokens. They are not isolated prefill energy measurements.

`tools/energy.c:7–15,59–85,182–191` distinguishes process energy from system-wide CPU, GPU and DRAM counters, and warns about frozen PMGR counters.

For future GPU measurements, report separately:

1. Process joules.
2. System GPU joules.
3. Valid system CPU and DRAM joules.
4. Complete system energy only when all required counters advance.
5. Prefill-specific energy per prompt token.
6. Whole-request energy including identical decode work.

Do not sum process and system figures without establishing their accounting boundaries.

The older dense Metal experiment also shows why energy needs its own decision criterion. At 1,024 tokens Metal delivered higher throughput while consuming 4.9 versus 3.0 mJ/token for SME (`docs/measurements/evidence.md:20–22`).

**Derived:** approximately 63% higher energy per token in that particular experiment.

For `MODEL_PREFER=eco`, retain CPU unless an energy-qualified GPU configuration wins. A faster GPU configuration may still qualify separately for `speed`.

### 8. Retained staged drivers may miss current runtime improvements — High

The staged driver lacks the current generator's explicit shared-expert arming call. Other performance-sensitive changes might also depend on regenerated code.

**Mitigation:** fingerprint the schedule/driver ABI, validate available hooks, and explicitly test the real staged upgrade path. Do not infer the real model's behavior from freshly lowered fixtures alone.

### 9. Offline archive coverage and host compatibility — High

XPC 141 makes reliance on online compilation unsafe for this environment.

A new kernel name, specialization or math mode missing from the archive could silently trigger a different compilation path.

**Mitigation:** strict archive loading, required-symbol validation, pipeline failure tests, and explicit CPU fallback. Persist the target architecture, compiler/SDK identity and kernel-manifest version with qualification results.

### 10. Sparse attention may offer negligible benefit on the primary benchmark — Medium

The 2,000-token prompt is below the inspected sparse selection budget. Optimizing sparse selection alone cannot demonstrate the desired improvement on that prompt.

At longer contexts, KV format, mask density and cache residency become dominant unknowns.

**Mitigation:** treat ordinary attention and sparse indexed attention as separate capabilities with distinct benchmarks.

### 11. Remaining unknowns

The following could not be established through reading:

- Sustained M4 `simdgroup_matrix` throughput for C2Si's actual Q2/Q3/Q4 tile layouts.
- Actual GPU BF16 matrix capability and performance through the selected offline compiler.
- Distribution of routed-token counts for each expert and matrix width at the relevant prompt lengths.
- Concurrent SME/GPU performance under the active SSD workload.
- Additional Metal-driver residency caused by wrapping large expert arenas.
- Precise warm and cold pipeline startup costs.
- The amount of shared-expert computation that can overlap routed work in the retained executable.
- Whether hyper intermediate fusion is sufficient to overcome unified-memory traffic.
- Stable quality and energy behavior of the new CPU shared-expert SME option.
- Actual end-to-end GPU prefill speed, numerical equivalence and energy.

These are measurement questions. None should become hardcoded assumptions in lowering.

### Final design decision

Proceed with the general Metal backend in the following priority order:

1. **Capability separation, offline archives, instrumentation and trustworthy testing.**
2. **Asynchronous shared-expert BF16 offload.**
3. **Direct slot access and grouped mixed-width expert matrix kernels.**
4. **Concurrent SME/GPU expert execution.**
5. **Dense and hyper optimization where measured beneficial.**
6. **DeltaNet and indexed attention for larger GPU-resident execution segments.**
7. **Full GPU qualification and automatic placement only after the preceding evidence exists.**

The main opportunity on the base M4 is to exploit GPU compute while SME and SSD resources remain productive. The most important design property is the ability to decline an unprofitable offload without losing the performance, numerical guarantees or generality of the existing CPU runtime.


Codex session ID: 01a26a6f-3e6c-7fa2-af35-5e53760428a5
Resume in Codex: codex resume 01a26a6f-3e6c-7fa2-af35-5e53760428a5

<a id="go-no-go-b-verdict"></a>

## 7. Addendum, 13 December 2026: Go/no-go B verdict

**Verdict: no-go for Qwen4 prefill.** No GPU arm reaches the proposed 3% repeatable improvement over the best numerically acceptable CPU configuration, and the one arm that saves energy does so at a latency cost that the acceptance rule forbids.

### Evidence

Two real-model runs on the base M4 at commit `aab1746`, both with an 8 GiB budget, the profile off, ABBA order and 32 generated tokens. They are in the git-ignored `build/final-test/`:

- `20261212-2255/report.md`: CPU only (the Metal arms were unavailable). Default S: 4.80 / 13.37 / 29.45 s at 512 / 2,000 / 4,096 tokens.
- `20261213-0059/report.md`: the same plus the Go/no-go B arms. All arms below come from this run; S is its default CPU arm.

The comparison is the default S (SME hyper and SME shared expert, the best numerically acceptable CPU configuration, routed experts on CPU) against the three arms, all with `MODEL_PREFILL=hybrid`, `MODEL_HYBRID_OPS=0` and routed experts on CPU: GS (GPU shared expert, NEON hyper), GSH (GPU shared expert, SME hyper) and GH (GPU hyper, SME shared expert).

| Arm | Prefill 512 tokens | 2,000 tokens | 4,096 tokens | Process energy 512 / 2,000 / 4,096 |
|---|---|---|---|---|
| S (CPU default) | 4.33 s | 14.13 s (±0.88) | 28.23 s | 55 / 166 / 359 J |
| GS | 5.85 s (+35.1%) | 16.68 s (+18.0%) | 34.76 s (+23.1%) | 82 / 241 / 506 J |
| GSH | 5.47 s (+26.3%) | 14.17 s (+0.3%) | 28.95 s (+2.6%) | 60 / 171 / 361 J |
| GH | 5.93 s (+37.0%) | 16.36 s (+15.8%) | 31.63 s (+12.0%) | 55 / 158 / 337 J |

No run was flagged noisy (0 of 2 in every row). The S value at 2,000 tokens is the noisiest cell (±0.88 s); the CPU-only run measured 13.37 s (±0.15 s) for the same arm, against which GSH would be 6.0% slower. Energy is the process's joules over the whole run, prefill plus the first tokens; the system totals were not available (`n/d`), so the energy figures alone do not prove a GPU saving.

Coverage and numerics, both positive:

- Every GPU arm completed Metal work: at 64 tokens GS and GSH ran 200 dispatches in 40 commands, GH 485 in 81, and none was excluded for CPU fallback or partial coverage.
- Logits after 512- and 2,000-token prompts over five domains, against the default: top-1 equal 10/10 for all three arms; mean KL 4.20e-3 (GS), 4.61e-3 (GSH) and 5.24e-3 nat (GH), that is 0.7, 0.8 and 0.9 times the NEON prefill's 5.74e-3, the scale of an equivalent arithmetic path. The first 32 generated tokens differ from the default's somewhere in every arm and length (for example from token 6 at 512 tokens in all three), which the harness reports as information, not as an error.

### Reading against the acceptance rule

- **GS** loses 18% to 35% of latency and 41% to 49% of energy. It differs from GSH only in the hyper product (NEON instead of SME), and the SME hyper recovers most of the gap, so the GPU shared expert alone is not what makes GS slow; GSH shows what it is worth.
- **GSH** is the best arm and still does not win: +26.3% at 512 tokens, +0.3% at 2,000 (a tie inside the noise of S) and +2.6% at 4,096 tokens, with 0.6% to 9.1% more energy. A repeatable 3% improvement needs the opposite sign.
- **GH** saves process energy at the longer prompts (-4.8% at 2,000 and -6.1% at 4,096 tokens, equal at 512) but costs 12.0% to 37.0% of latency. The rule allows an energy advantage only without latency regression, so it does not qualify.

### Consequences

- Phases IV to VII of this design (routed experts and the CPU/GPU split, dense projections, stateful GPU computation, automatic selection) stay unstarted for Qwen4. The measured evidence is that the independent offloads, the best case for overlap, do not beat SME on this machine, which is risk 1 of section 6 in its unfavourable form.
- The generic infrastructure of phases I to III stays in the tree and off by default: `MODEL_PREFILL`, `MODEL_HYBRID_OPS`, `MODEL_METAL_SHARED`, `MODEL_METAL_HYPER` and `MODEL_METAL_BF16_TILED`, with their tests and the final-test arms. It is expected to matter for dense models, where large dense projections make up more of the prefill than they do in this MoE model; that has not been measured.
- Not established: why the GPU shared expert does not pay for itself at 512 tokens (queue overhead, scratch residency, CPU interference or missing overlap were not profiled), and how the arms behave at other memory budgets. The design's own caution applies: investigate those before spending more on small offloads.
