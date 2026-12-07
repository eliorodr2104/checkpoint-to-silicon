# Measuring a compiled model

**English** · [Italiano](../../it/measurements/protocol.md) · [Español VE](../../es-VE/measurements/protocol.md)

| Question | What to record |
|---|---|
| Did compression alter predictions? | Identify the source checkpoint and precision. Compare mean negative log-likelihood per token on exactly the same held-out tokens. Relative perplexity change is `100 × (exp(NLL_candidate − NLL_reference) − 1)`. The ordinary default limit is +5% on each served panel. Record prefill and decode separately. |
| How strong is the result? | A sensitivity probe estimates a local change. C search panels evaluate the candidate used to select formats. Native/C agreement checks the implementation. A held-out native gate tests the delivered binary against the source. List panels, row lengths, row counts, modes and any shortened verification. |
| How fast is inference? | Record prompt tokens newly processed, tokens reused, output tokens and wall time by phase. Record backend, draft acceptance, sampling, thread count, machine load and cold/warm state. Separate forced continuations from freely generated tokens. |
| What got smaller? | Record source bytes, core payload, executable, expert file and total shipped bytes. Report MB/GB in decimal, MiB/GiB in binary. Track resident memory (RSS), process footprint, expert cache, KV and temporary disk workspace separately. |
| Did the build get faster? | Compare equal checkpoint, input hashes, quality policy, target, toolchain and memory allowance. Report cold and warm runs, time by stage, cache hits, reused layers and failed attempts. A resumed run measures the remaining work. |
| How much energy? | State the counters and interval. Divide energy by newly processed prompt tokens or generated tokens as appropriate. Report CPU/process, GPU and any system-wide counters separately. Idle load, panel length and speculation can change the ranking. |

The capped Inkling build illustrates why a memory claim needs the metric and stage. The monitor recorded RSS and physical footprint separately. A resumed C-candidate evaluation recovered calibration state and scored search rows. Native fidelity and the checkpoint quality gate are separate outcomes and need their own sample counts. [Detailed evidence](../../measurements/evidence.md) · [Evaluation implementation](../../../src/eval/eval.c) · [Measured results](results.md)
