# Checkpoint to Silicon (C2Si) roadmap

**English** · [Italiano](../../it/roadmap/README.md) · [Español VE](../../es-VE/roadmap/README.md)

[CMP-CERTIFY](../../roadmap/compiler.md#cmp-certify) · Certifying a compiled model

[Browse by status](../../roadmap/status.md) · [Measurement results](../measurements/results.md) · [Original review IDs and P0–P3 mapping](../../roadmap/README.md#architectural-review)

C2Si compiled the Qwen4-35B-A3B text executable in stages and verified one reply in the terminal chat. Short native benchmarks cover 64- and 256-token prompts. The independent gate against the BF16 teacher is pending. [35B functional check](../../measurements/qwen4-standalone.json) · [Native measurements](../../measurements/qwen4-native-3g.json)

Measuring Qwen3-30B-A3B again would require restoring its checkpoint and rebuilding its executable.

The linked records give the priority, dependencies, acceptance criteria and supporting measurements. `Tiny` is fixture evidence. `Real` tracks the checkpoint at its intended scale. `Implemented` indicates that the code exists, while `Complete` closes the scope named in that record. `Deferred` records scheduled for later keep their own acceptance criteria. Build times and throughput estimates serve as comparison points.

The status view groups measurement-ready work under **Awaiting measurements**. Each record links the code and names the comparison that can qualify it.

## Next P0 work on mixed precision

The first four records implement and qualify the formats on small fixtures. The fifth builds one Qwen4 candidate for comparison with the retained Q4 executable.

[CMP-PROJECTION-PRECISION](../../roadmap/compiler.md#cmp-projection-precision) → [CMP-TERNARY-FIT](../../roadmap/compiler.md#cmp-ternary-fit) → [CMP-TERNARY-KERNELS](../../roadmap/compiler.md#cmp-ternary-kernels) → [RUN-COMPACT-EXPERTS](../../roadmap/runtime.md#run-compact-experts) → [MODEL-QWEN4-MIXED](../../roadmap/models.md#model-qwen4-mixed)

## How the architectural review changes the order of work

The first experiment uses a single linked checkpoint. Separate fresh prefill from greedy decode, preserve the payload and test the same inputs at 6 and 8 GiB of runtime memory. The compiler’s 4 GiB cap describes a different process. An early external baseline gives context; the independent five-domain gate still determines release quality.

- **P0 · Attribute gains** · [MODEL-ABLATION · Fixed-payload comparisons](../../roadmap/models.md#model-ablation)
- **P1 · Allocate numeric precision** · [CMP-DOMAIN-ALLOC · Allocate bits by domain](../../roadmap/compiler.md#cmp-domain-alloc) · [CMP-COST-MODEL · Measure format cost](../../roadmap/compiler.md#cmp-cost-model) · [CMP-PARETO · Compare candidate trade-offs](../../roadmap/compiler.md#cmp-pareto)
- **P1 · Reduce decode stalls** · [RUN-EXPERT-LOCALITY · Trace routing transitions](../../roadmap/runtime.md#run-expert-locality) · [RUN-PERSISTENT-SCHED · Test persistent workers](../../roadmap/runtime.md#run-persistent-sched)
- [RUN-PREFETCH-BUDGET · Expert prefetch depth outside the tuned memory range](../../roadmap/runtime.md#run-prefetch-budget)
- [RUN-EXPERT-SCHEDULER · Price the time saved by each expert read](../../roadmap/runtime.md#run-expert-scheduler)
- **P2 · Change generated computation** · [CMP-KERNEL-IR · Specialize hot kernel shapes](../../roadmap/compiler.md#cmp-kernel-ir) · [CMP-PASS-PIPELINE · Verify reusable fusions](../../roadmap/compiler.md#cmp-pass-pipeline) · [CMP-MEMORY-PLAN · Reuse temporary buffers](../../roadmap/compiler.md#cmp-memory-plan)
- **P2 · Select a schedule under pressure** · [RUN-ADAPTIVE-PLAN · Select precompiled schedules](../../roadmap/runtime.md#run-adaptive-plan)

The compiler specializes the forward driver, constants and layout; compressed matrices remain in the executable and expert sidecar. The historical dense 296 MB versus 397 MB comparison combines format, kernels and configuration. It cannot isolate the effect of code generation. For equal-quality requests, divide compile time by the measured time saved per request to estimate how many requests amortize the build. A positive saving is required. [Qwen2.5 / Ollama](../measurements/results.md)

Keep the corpus split and token IDs fixed for each comparison. Thin evidence on a small fixture can justify a prototype. Promotion requires held-out quality and end-to-end timing at the stated memory budget. After these tests, qualify long context from page selection to trace to SSD, followed by additional Qwen compositions.

## Inkling 2 Mini

- [4 GiB build](../../roadmap/inkling.md#ink-build) · [Native gate](../../roadmap/inkling.md#ink-gate) · [Router refit](../../roadmap/inkling.md#ink-refit)
- [Decode kernels and synchronization](../../roadmap/inkling.md#ink-decode) · [Expert prefetch and slots](../../roadmap/inkling.md#ink-prefetch)
- [DSpark weights](../../roadmap/inkling.md#ink-mtp-data) · [DSpark validation](../../roadmap/inkling.md#ink-mtp)
- [Loop passes versus expert widths](../../roadmap/inkling.md#ink-loop) · [English/Italian readout](../../roadmap/inkling.md#ink-vocab)
- [Fresh prefill, prefix reuse and hybrid Metal](../../roadmap/inkling.md#ink-prefill)

## Follow-ups for expert streaming and compilation

- Admission and retention · [RUN-IO-DEADLINE](../../roadmap/runtime.md#run-io-deadline) · [RUN-LOOP-RETENTION](../../roadmap/runtime.md#run-loop-retention)
- Bit allocation and error interactions · [CMP-ROBUST-ALLOC](../../roadmap/compiler.md#cmp-robust-alloc) · [CMP-ERROR-PROPAGATION](../../roadmap/compiler.md#cmp-error-propagation)
- Build reuse and measured costs · [CMP-INCREMENTAL-SEARCH](../../roadmap/compiler.md#cmp-incremental-search) · [CMP-CLOSED-LOOP](../../roadmap/compiler.md#cmp-closed-loop)
- Drafting and sustained operation · [CMP-DRAFT](../../roadmap/compiler.md#cmp-draft) · [RUN-IO-ENERGY](../../roadmap/runtime.md#run-io-energy) · [MODEL-SUSTAINED](../../roadmap/models.md#model-sustained)

## Compiler and validation

- [Build cost](../../roadmap/compiler.md#cmp-cost) · [Compiler memory](../../roadmap/compiler.md#cmp-memory)
- [Sampled versus full gate](../../roadmap/compiler.md#cmp-sample) · [Cold reference](../../roadmap/compiler.md#cmp-reference)
- [KV, SME and draft tuning](../../roadmap/compiler.md#cmp-tune) · [Caches and retained artifacts](../../roadmap/compiler.md#cmp-cache)
- [MoE sensitivity and loop calibration](../../roadmap/compiler.md#cmp-sens) · [Compiler kernels and tiled factorization](../../roadmap/compiler.md#cmp-audit)

## Reliability and hardware

- [SME ring attention](../../roadmap/runtime.md#run-ring) · [Total runtime memory](../../roadmap/runtime.md#run-memory)
- [Fixtures and reference tests](../../roadmap/runtime.md#run-tests) · [Quiet serving](../../roadmap/runtime.md#run-log) · [Tool compatibility](../../roadmap/runtime.md#run-tools)
- [Offline Metal pipelines](../../roadmap/runtime.md#run-metal) · [Remaining SME work](../../roadmap/runtime.md#run-sme) · [Metal kernels](../../roadmap/runtime.md#run-gpu-kernels) · [Shared expert and hyper reads](../../roadmap/runtime.md#run-metal-branches) · [LUTI4-ready weights and ANE](../../roadmap/runtime.md#run-format)

## Long context and later models

- [KV and YaRN foundations](../../roadmap/models.md#ctx-base) · [Selected attention](../../roadmap/models.md#ctx-select) · [Locality trace](../../roadmap/models.md#ctx-trace) · [P0 · SSD streaming](../../roadmap/models.md#ctx-spill)
- [KV prefetch](../../roadmap/models.md#ctx-prefetch) · [Context options](../../roadmap/models.md#ctx-options) · [Long-context qualification](../../roadmap/models.md#ctx-qualify)
- [Qwen3-30B-A3B](../../roadmap/models.md#model-qwen3) · [Generic Qwen4-35B-A3B](../../roadmap/models.md#model-qwen4) · [Optional MoE and Qwen4 features](../../roadmap/models.md#model-options) · [Energy and external comparisons](../../roadmap/models.md#model-compare)
- [MODEL-LOOP-ADAPTER · Trained recurrent-depth adapters after Qwen4 base](../../roadmap/models.md#model-loop-adapter)

Update status and evidence in the [canonical records](../../roadmap/README.md).

## Read a roadmap item as a testable question

Take [the native Inkling gate](../../roadmap/inkling.md#ink-gate). The C search found +5.531% code perplexity for a specific candidate. The [linked width table](../../measurements/evidence.md#expert-widths-in-the-linked-inkling-build) identifies which representation was emitted. The unresolved question is what the binary predicts on reserved texts in prefill and decode. Its answer belongs in the gate record, with the checkpoint, settings, evaluated rows and measured deltas. A faster kernel, a smaller file and an agreeing tiny fixture each answer a different question. [How to evaluate the binary](../measurements/protocol.md)

---

[Handbook](../README.md) · [Previous · CLI and chat](../interfaces/cli-and-chat.md)
