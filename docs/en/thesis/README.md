# When does it pay to compile a model for one Mac?

**English** · [Italiano](../../it/thesis/README.md) · [Español VE](../../es-VE/thesis/README.md) · [Handbook contents](../README.md)

Consider shipping a language model in an app. Requests change the words of the prompt. They leave the head count, projection dimensions and learned coefficients fixed. **Which decisions can move ahead of the first request, and what experiment would show that the move was worthwhile?** That is the question behind C2Si.

The compiler makes two interventions. It changes the numerical representation of weights to reduce the bytes stored and read. It also generates a program for the checkpoint’s composition, with operation order, shapes and layouts available to its kernels. The first intervention can alter predictions. The second can introduce an implementation error even with the intended weights. Separating the causes requires two comparisons. [From configuration to executable](../compiler/pipeline.md) · [Comparing three executions](../measurements/protocol.md)

## 1. Why start with one token?

For a dense projection, decode applies a matrix to one new vector. Moving a weight from four bits to three reduces the code portion of the transfer when those weights come from memory. The kernel still needs scales and metadata. It has to prepare the activation, execute the product and hand the result to the next operation. CPU and GPU on a unified-memory Mac access the same physical memory. The cost of feeding their execution units can differ substantially.

In an earlier mixed-precision Inkling build, the profiler attributed about 2.56 GB of weights to each token. A step took 68.7 ms, including 49.3 ms in worker phases and 19.4 ms between them. Dividing 2.56 GB by 0.0687 s gives about 37 GB/s of estimated weight traffic over the step.

Optimizing one product inside a worker can recover only its share of those 49.3 ms. This is one reason a fast standalone matrix benchmark can predict chat throughput poorly. [Profile and conditions](../../measurements/evidence.md#routed-weights-and-trained-loops)

In **prefill** all prompt tokens are already known. Projections can work on multiple rows together and reuse weights before moving to the next matrix. Tile occupancy, operand preparation, dispatch and synchronization now matter. On the very same M4 it makes sense to measure time to first token separately from time between generated tokens. [Prompt and generation paths](../runtime/decode-and-prefill.md) · [Instructions behind the kernels](../hardware/assembly-and-c.md)

## 2. What can disappear from the checkpoint?

| Decision | Change to the distributed model | What must be tested |
|---|---|---|
| Lower a matrix’s precision | Learned values become codes and scales, laid out for the consuming kernel. | Measure error on observed activation directions, then predictions on held-out text. |
| Use ternary weights or prune an expert | A ternary expert retains three levels. Pruning removes its weight extent and changes which experts can receive the token. | Measure local damage and then the joint effect of all choices on the full model. |
| Reuse a matrix | Operations tied in the checkpoint can refer to the same data. Tying two independently trained operands changes the function. | Check that each application preserves its own state, or measure the damage from substitution. |
| Generate the computation | The driver contains calls and references to weights. The router still chooses experts as a function of its input. | Compare the executable and the numerical candidate on the same tokens. |

The [Inkling case study](inkling.md) follows three of these decisions through one stored layer. [Mixed precision](../compiler/weights/mixed-precision.md), [experts](../compiler/weights/experts.md) and [matrix reuse](../compiler/weights/matrix-reuse.md) explain how the compiler makes each choice and what failure looks like.

## 3. Which experiments support the argument?

**CPU decode can compete.** With resident Qwen2.5-0.5B on a base M4 and drafting disabled, q70 generated 185–230 tokens/s against roughly 168–172 for Ollama on GPU. The q70 payload was 296 MB, the Ollama Q4_K_M 397 MB. This compares two complete configurations. Attributing the difference to compilation at matched quality would also require scoring Ollama on the same panels.

**The result changes with the phase and the prompt length.** At 128 tokens SME prefilled at 2,312 tokens/s against 2,125 for Ollama GPU. At 512 the rates were 2,617 and 3,104. In that campaign SME consumed 2.7 mJ per prompt token at 512 positions against 4.5 for Metal in our binary. The energy comparison covers those two paths and the measured channels. [Results and conditions](../measurements/results.md) · [Interpreting joules](../hardware/memory-and-energy.md)

**Changing the checkpoint tests generality.** The same compiler produced a 926 MB Qwen2.5-1.5B. With a 512-token prompt it reached 555 tokens/s prefill and 98 decode, at +1.24% English and +2.85% Italian native perplexity relative to its checkpoint. The pipeline and quality checks worked on a second size. A speed comparison with Ollama at that size requires a separate run.

For Qwen3-30B-A3B the 12.61 GB build passed five native decode panels and reached +5.23% on code prefill, beyond the +5% limit. On Qwen2.5-0.5B forcing adjacent layers to share weights raised perplexity by 81% in English and 217% in Italian even after the tested distillation. These failures rule out two overly broad versions of the claim. [Experimental record](../../measurements/evidence.md) · [Sharing and factorization](../compiler/weights/matrix-reuse.md)

## 4. When does compilation pay for itself?

An app that repeatedly uses one model can compare the upfront cost with time saved per request. At matched quality and workload, if the measured saving is positive, the break-even request count is approximately `compile time / time saved per request`. The denominator must include prefill and decode in the proportions the application actually uses. An editor completing a few words after a retained prefix and a summarizer reading a new document each time have different workloads.

Changing weights or composition requires new artifacts. An expert model needs its companion file. Growing the context can displace resident experts and move latency into I/O. The published results cover the tested Mac and checkpoint compositions the compiler knows how to reconstruct. [Context and residency](../runtime/context-and-cache.md) · [Model coverage](../support/matrix.md)

**Continue with the [Inkling case study](inkling.md)** to identify which bytes survive, what becomes C and which comparison the executable still has to pass.

---

[Handbook](../README.md) · [Next · Inkling layer 8](inkling.md)
