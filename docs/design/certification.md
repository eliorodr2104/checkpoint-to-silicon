# Quality certification for compiled C2Si models

**Design document · Read-only review · 13 December 2026**

| | |
|---|---|
| Repository | `C2Si` |
| Inspected revision | `aab1746` |
| Target platform | Apple M4, 10 CPU cores, 16 GB unified memory |
| Reference deployment | Qwen4-Mixed-16G |
| Proposed entry point | `tools/certify.sh` |
| Recommended default | Standard tier, approximately 4 hours |
| Status | Design proposal, no implementation or new measurements |

The objective is to distribute a compiled model with a verifiable record of its numerical quality, task performance, execution speed and resource consumption. A recipient should be able to inspect that record, authenticate it and compare the compiled model with its original checkpoint without possessing or executing the original weights.

The strongest foundation already exists in C2Si. The detached quality gate provides a substantially more useful reference than a collection of published benchmark scores.

The proposed pipeline preserves that mechanism, adds established external evaluation harnesses and packages the results into a signed, reproducible certificate.

---

## 1. Inventory and capability gaps

### 1.1 Recommendation

Build one Bash entry point that orchestrates five independent components.

1. **Identity and provenance** establish exactly which compiled artifact is being evaluated.
2. **Numerical fidelity** runs the existing detached C2Si quality gate against a saved original-checkpoint teacher.
3. **Task evaluation** uses EleutherAI's LM Evaluation Harness and EvalPlus.
4. **Performance and hardware evaluation** reuse the existing native benchmarks, instrumentation and measurement safeguards.
5. **Certification** validates the evidence, generates JSON and Markdown, hashes the complete record and signs it.

The certificate should expose separate verdicts for these components.

A model may pass the numerical gate, lose measurable coding capability, improve decode throughput and consume more energy. Combining those outcomes into one arbitrary quality percentage would conceal useful information.

**The primary numerical qualification remains the existing C2Si gate.** External benchmarks measure complementary capabilities and provide evidence about whether numerical degradation translates into application-level degradation.

### 1.2 Evidence terminology

Throughout this document:

| Term | Meaning |
|---|---|
| Existing | Implemented in the inspected repository |
| Measured | Produced by an identified execution with retained evidence |
| Reported | Published by the original checkpoint's authors |
| Derived | Calculated from existing measurements or stated assumptions |
| Proposed | A design or policy requiring implementation |
| Unavailable | Evidence does not exist or cannot be authenticated |
| Not comparable | Both numbers may exist, but their evaluation protocols differ |

All duration estimates below are derived estimates. No benchmarks were started for this review.

### 1.3 Existing C2Si components

| Component | Location | Existing capability | Required work |
|---|---|---|---|
| Measurement protocol | `docs/en/measurements/protocol.md` | Numerical, timing, memory and energy definitions | Make these definitions machine-readable |
| Teacher export | `src/eval/eval.c:955–1031` | Original checkpoint responses with provenance | Reference inventory and certificate integration |
| Detached gate | `src/eval/gate_detached.c:267–315` | Validates teacher, executable, tokenizer, sidecars and mask | Invoke and preserve evidence |
| Gate evaluator | `src/compile.c:659–708` | Full native prefill and decode qualification | Preserve exact verdict and policy |
| Gate statistics | `src/eval/eval.c:1182–1221` | Paired NLL differences, uncertainty, KL and agreement | Export detailed rows if desired |
| Runtime scoring | `runtime/native.c:4983–5106` | Target loss, reference distributions and agreement | Optional top-5 instrumentation |
| Persistent inference | `runtime/native.c:6602–6625` | Greedy token-based `serve` protocol | Python harness adapter |
| Model metadata | `runtime/native.c:6252–6299` | Context, vocabulary, stop tokens, runtime capabilities | Normalize into certificate metadata |
| Chat rendering | `frontend/chat/template.py` | Checkpoint Jinja templates and reasoning effort | Explicit evaluation configuration |
| Python server client | `frontend/chat/session.py:381–439` | Persistent process management and request handling | Extract reusable transport |
| Runtime benchmarks | `src/eval/bench.c` | Existing performance and energy accounting | External orchestration and evidence capture |
| Final qualification | `tools/final_test.sh` | ABBA, thermal guard, profiles, token checks, energy | Remove campaign-specific assumptions |
| Energy measurement | `tools/energy.c` | Process and device energy through existing macOS interfaces | Structured request-level collection |
| Memory bandwidth | `tools/membw.c` | CPU sequential and chunked bandwidth | Optional hardware characterization |
| Compute ceiling | `tools/computepeak.c` | Computational throughput characterization | Optional full-tier diagnostics |
| Regression fixtures | `tests/test_gate.c`, `tests/check_gate_detached.py` | Teacher and detached gate verification | Extend coverage to certification |

The current implementation is already close to supporting the numerical half of the proposed certificate.

The principal missing components are reference management, third-party harness integration, reproducible execution plans and authenticated packaging.

### 1.4 Important discovery — the existing teacher already contains distributions

The current `gate-teacher` implementation stores considerably more than ordered token IDs and loss sums.

`src/reference/reference.h:134` defines:

```c
enum { REFERENCE_TOP = 16 };
```

`src/eval/eval.h:97–103` retains the corresponding IDs and log probabilities for every predicted position.

`src/eval/eval.c:1004–1016` serializes the following for each domain.

| Data | Representation |
|---|---|
| Ordered token IDs | `uint32_t` |
| Reference row NLL sums | FP64 |
| Reference prediction counts | FP64 |
| Top-16 token IDs per prediction | `uint32_t` |
| Top-16 normalized log probabilities per prediction | FP32 |

The binary format is identified as `c2si-gate-teacher-v1`.

Its header includes checkpoint shard digests, configuration and tokenizer identification, reference identity, vocabulary, effective source readout, domain mask and evaluation geometry.

**C2Si can already measure top-16 grouped KL divergence and top-1 agreement without executing the original checkpoint again.**

A new full-logit teacher format is unnecessary for the first implementation.

### 1.5 Existing hardware evidence

The retained measurements are particularly useful for estimating the certification cost.

`docs/measurements/qwen4-mixed-report-it.md` and `docs/measurements/qwen4-mixed-16g-m4.json` identify the historical mixed-precision build.

| Existing measurement | Value |
|---|---:|
| Linked executable | 2.296 GB |
| Expert sidecar | 14.776 GB |
| PLE sidecar | 9.234 GB |
| Total package | 26.306 GB |
| Original BF16 teacher evaluation | 3,153 s |
| Candidate gate evaluation | 4,172 s |
| Historical candidate peak memory | 8.3 GB |
| Historical teacher peak memory | 7.4 GB |

The 16G name refers to the expert planning budget. It does not describe the complete package size or runtime residency.

The certificate must keep those three quantities separate.

Another important observation appears in `docs/measurements/qwen4-final-test-m4.md`. The 10 GiB measurements suffered noise and swap growth. The 8 GiB configuration produced more useful evidence.

I recommend **8 GiB as the default runtime budget**, with an absolute 10 GiB test-process ceiling.

---

## 2. Certificate architecture

### 2.1 Execution model

```mermaid
flowchart TD
    A[Compiled model and sidecars] --> P[Preflight and identity]
    B[Compiler report] --> P
    C[Saved original teacher] --> N
    D[Stored benchmark references] --> J
    E[Published author references] --> J

    P --> N[Existing native quality gate]
    P --> I[Existing intelligence harnesses]
    P --> H[Native performance benchmarks]

    N --> V[Validate evidence]
    I --> V
    H --> V

    V --> J[Compare compatible references]
    J --> R[Canonical JSON and Markdown]
    R --> M[SHA-256 manifest]
    M --> S[Signature]

    S --> O[Offline verification]
```

The pipeline has no path that loads original model weights.

Original reference production belongs to a separate, optional preparatory workflow. It may have happened during compilation, on another machine or during an earlier evaluation campaign.

### 2.2 Explicit non-goals

The first version should avoid:

- Training or modifying any model weights.
- Implementing new intelligence benchmarks.
- Writing independent replacements for established benchmark answer parsers.
- Running an original checkpoint as an implicit fallback.
- Downloading models, datasets or evaluation packages during certification.
- Automatically changing quantization, runtime budgets or numerical switches after a disappointing result.
- Executing generated code directly on the owner's Mac.
- Publishing held-out evaluation prompts or private teacher files by default.
- Introducing checkpoint-specific branches into the compiler.

### 2.3 Proposed repository layout

```text
tools/
    certify.sh
    certify/
        plan.py
        identity.py
        reference.py
        native.py
        lm_eval_adapter.py
        evalplus_adapter.py
        statistics.py
        evidence.py
        render.py
        verify.py
        requirements.lock

        schemas/
            certificate-v1.json
            manifest-v1.json
            profile-v1.json
            reference-v1.json
            protocol-v1.json

        protocols/
            quick-v1.json
            standard-v1.json
            full-v1.json

        profiles/
            generic-text.json
            generic-instruct.json
            generic-code.json

        fixtures/
            ...

    measurement/
        guard.py
        transport.py
        counters.py

docs/
    design/
        quality-certificate.md

    en/
        measurements/
            certification.md

tests/
    test_certify_identity.py
    test_certify_gate.py
    test_certify_adapter.py
    test_certify_statistics.py
    test_certify_resume.py
    test_certify_verify.py
```

Bash owns orchestration, phase ordering, signal handling, exit status and the user interface.

Python handles structured data, process communication, statistical calculations and the APIs of external Python harnesses.

Native inference remains in the existing compiled executable.

The shared measurement helpers should be extracted from `final_test.sh` so both scripts benefit from fixes to thermal handling, parsing and memory protection.

### 2.4 CLI

All commands in this document describe the proposed implementation.

#### Inspect a model and plan the work

```bash
tools/certify.sh plan \
  --model "$MODEL/model" \
  --candidate-report "$MODEL/report.json" \
  --references "$REFS" \
  --tier standard \
  --memory 8G
```

Example output:

```text
C2Si certification plan

Model                  Qwen4-Mixed-16G
Package                26.31 GB
Runtime budget          8 GiB
Test-process ceiling   10 GiB

Numerical gate         available
GSM8K                  100 / 1319
IFEval                 100 / 541
MMLU-Pro               140 / 12032

Original numerical     available, pinned teacher
Original intelligence  unavailable

Estimated duration     3 h 30 min – 4 h 30 min
Required downloads     none
Signing                configured
```

Planning must support a metadata-only mode that does not launch the model.

#### Check dependencies

```bash
tools/certify.sh doctor \
  --tier standard \
  --profile "$MODEL/certification.json"
```

Report installed dependencies, cached datasets, missing files, versions, estimated installation sizes, signing capabilities and resource requirements.

`doctor` must never install anything.

#### Produce a certificate

```bash
tools/certify.sh run \
  --model "$MODEL/model" \
  --candidate-report "$MODEL/report.json" \
  --references "$REFS" \
  --profile "$MODEL/certification.json" \
  --tier standard \
  --memory 8G \
  --seed 1729 \
  --sign-key "$SIGNING_KEY" \
  --out "$OUT"
```

#### Resume an interrupted certification

```bash
tools/certify.sh resume \
  --run "$OUT" \
  --sign-key "$SIGNING_KEY"
```

#### Execute a specific existing benchmark

```bash
tools/certify.sh run \
  --model "$MODEL/model" \
  --only gsm8k,ifeval \
  --tier standard \
  --memory 8G \
  --out "$OUT"
```

A selectively executed run must declare its partial scope.

#### Verify without running inference

```bash
tools/certify.sh verify \
  --certificate "$OUT/public" \
  --trusted-signers "$TRUSTED_SIGNERS"
```

#### Verify the distributed model as well

```bash
tools/certify.sh verify \
  --certificate "$OUT/public" \
  --trusted-signers "$TRUSTED_SIGNERS" \
  --model "$MODEL/model"
```

#### Recreate the readable report

```bash
tools/certify.sh render \
  --certificate "$OUT/public/certificate.json"
```

Rendering must be deterministic and require no evaluation packages.

---

## 3. Comparing with the original checkpoint

### 3.1 Reference hierarchy

Every reference score must carry an explicit origin.

| Origin | Required evidence | Intended use |
|---|---|---|
| `MEASURED` | Stored reference artifact, SHA-256, checkpoint identity, evaluation protocol | Direct comparison |
| `REPORTED` | Author publication, URL, publication date, retrieved date, protocol description | Comparison when compatible, otherwise contextual information |
| `UNAVAILABLE` | Reason for missing evidence | Candidate-only result |

`MEASURED` is preferable because it allows exact protocol matching and potentially paired statistical analysis.

A reported author score remains useful, but a matching benchmark name alone is insufficient to establish comparability.

The certificate should retain both measured and reported scores when both exist. They must occupy separate reference entries.

### 3.2 Saved reference package

Proposed layout outside the source repository:

```text
references/
    <checkpoint-id>/
        checkpoint.json
        gate/
            teacher-v1.bin
            teacher-v1.json
        intelligence/
            gsm8k/
                <protocol-id>/
                    reference.json
                    items.jsonl
            ifeval/
                <protocol-id>/
                    reference.json
                    items.jsonl
            mmlu-pro/
                <protocol-id>/
                    reference.json
                    items.jsonl
        reported/
            author-scores.json
        manifest.json
        manifest.json.sig
```

The original weights are deliberately absent.

`checkpoint.json` identifies the original source through its files.

```json
{
  "schema": "c2si-checkpoint-v1",
  "repository": "publisher/model",
  "revision": "immutable-source-revision",
  "weight_format": "BF16",
  "config_sha256": "<sha256>",
  "tokenizer_sha256": "<sha256>",
  "index_sha256": "<sha256>",
  "shards": [
    {
      "path": "model-00001-of-00012.safetensors",
      "sha256": "<sha256>"
    }
  ],
  "checkpoint_sha256": "<sha256>"
}
```

The aggregate checkpoint digest is the SHA-256 of a canonical, ordered identity record containing the individual file digests.

This permits identity verification from retained provenance without rereading tens of gigabytes of original weights.

A hash provided only through a model's human-readable name is insufficient.

### 3.3 Numerical reference production

The existing command remains the authoritative producer.

```bash
c2si gate-teacher "$ORIGINAL" "$TEACHER" \
  --gate-rows "$GATE_ROWS" \
  --memory 4
```

This operation is performed once when the original checkpoint is available.

The resulting file can be reused by multiple compiled candidates generated from that checkpoint, provided the candidate report and evaluation protocol are compatible.

The certification pipeline invokes only the detached evaluation path.

```bash
MODEL_MEMORY=8G \
MODELC_TMPDIR="$RUN/scratch" \
c2si gate \
  --teacher "$TEACHER_SHA:$TEACHER" \
  "$BINARY" \
  --candidate-report "$REPORT_SHA:$REPORT" \
  --quality 5 \
  --memory 8
```

`src/eval/gate_detached.c` already implements important checks:

- Teacher and candidate-report content hashes.
- Original checkpoint identity.
- Tokenizer and tokenizer metadata.
- Gate input sequence identity.
- Domain mask and evaluation geometry.
- Runtime context limit.
- Effective vocabulary and readout mask.
- Executable digest.
- Expert and PLE sidecar digests.
- Private staging of candidate files.

Preserve these checks intact.

If an older model lacks the required `gate_binding` provenance, record `UNAVAILABLE_LEGACY_PROVENANCE`. The pipeline must never silently fall back to a live original-checkpoint evaluation.

The existing detached implementation also requires appropriate same-volume staging. Preflight must verify the scratch location and APFS clone capability.

### 3.4 Intelligence reference production

Intelligence benchmarks require a different reference format.

Teacher-forced next-token distributions over the numerical gate cannot reconstruct the original model's free-generation answers to unrelated benchmark questions.

A measured intelligence reference should contain:

```json
{
  "schema": "c2si-reference-v1",
  "origin": "MEASURED",
  "checkpoint_sha256": "<sha256>",
  "benchmark": "gsm8k",
  "protocol_sha256": "<sha256>",
  "dataset_sha256": "<sha256>",
  "item_set_sha256": "<sha256>",
  "harness": {
    "name": "lm-evaluation-harness",
    "revision": "<git-commit>"
  },
  "precision": "BF16",
  "items": 1319,
  "metric": "exact_match,strict-match",
  "score": "0.000000",
  "item_results_sha256": "<sha256>",
  "measured_at": "<UTC timestamp>"
}
```

The score above is a schema placeholder.

The optional `items.jsonl` contains one record per problem.

```json
{"id":"test:000017","prompt_sha256":"<sha256>","answer_sha256":"<sha256>","correct":true}
```

Retaining item-level correctness is particularly valuable.

A full measured original reference can be projected onto a predetermined candidate subset when the exact item prompts, few-shot examples and evaluation settings match.

This makes short paired comparisons possible long after the original checkpoint has been removed.

### 3.5 Published references

```json
{
  "schema": "c2si-reference-v1",
  "origin": "REPORTED",
  "checkpoint_revision": "<revision>",
  "benchmark": "gpqa_diamond",
  "metric": "accuracy",
  "score": "<published-value>",
  "source": {
    "publisher": "<checkpoint-author>",
    "url": "<author-publication>",
    "published_at": "<date>",
    "retrieved_at": "<UTC timestamp>",
    "document_sha256": "<sha256>",
    "location": "<table-or-section>"
  },
  "protocol": {
    "thinking": "unknown",
    "shots": null,
    "temperature": null,
    "max_new_tokens": null
  }
}
```

Unknown settings remain unknown.

The certificate must never infer that a published result used greedy decoding simply because the publication omitted sampling parameters.

For the current example, the [Qwen4-35B-A3B model card](https://huggingface.co/Qwen/Qwen4-35B-A3B) documents different thinking and non-thinking sampling recommendations. The checkpoint's default reasoning configuration also matters.

A local greedy evaluation with reasoning disabled cannot automatically be compared with the checkpoint author's published reasoning results.

I did not establish a complete, matching author-published protocol for the five requested intelligence benchmarks. The initial reference catalogue should therefore leave those comparisons unavailable until each source is qualified.

### 3.6 Determining comparability

Each result receives a separate comparison record.

```json
{
  "comparable": false,
  "comparison_kind": "not_comparable",
  "reasons": [
    "different_item_set",
    "different_thinking_mode",
    "unknown_reference_sampling"
  ],
  "delta": null,
  "paired": false
}
```

The comparison engine evaluates the following fields.

| Field | Required match |
|---|---|
| Original checkpoint | Exact source identity or independently established equivalent revision |
| Dataset | Version, configuration, split and content |
| Items | Identical item set or exact projection of a full measured reference |
| Prompt | Identical rendered content |
| Few-shot examples | Count, IDs and ordering |
| Chat template | Template and relevant configuration |
| System prompt | Exact text or absence |
| Reasoning | Thinking mode, effort and output handling |
| Sampling | Greedy, temperature, top-p, top-k and penalties |
| Repetitions | Identical sample count and aggregation |
| Output limit | Same cap and stop rules |
| Scoring | Same metric, normalization, extraction and evaluator semantics |
| Harness | Same pinned implementation or demonstrated equivalent behavior |

When the reference uses a different inference engine, record that fact as a possible confound. A matching task comparison can establish the difference between the two deployed systems. It cannot isolate quantization as the sole cause without further controls.

Proposed comparison classes:

```text
PAIRED_MEASURED
AGGREGATE_MEASURED
MATCHED_REPORTED
NOT_COMPARABLE
NO_REFERENCE
```

Only the first three permit numerical deltas.

Performance comparisons additionally require compatible hardware, execution settings, workload, cache state and measurement boundaries.

---

## 4. Numerical fidelity

### 4.1 Retain the complete gate

The established full gate uses five domains for the normal MoE workload.

| Domain | Prefill rows | Decode rows |
|---|---:|---:|
| English | 64 | 16 |
| Italian | 64 | 16 |
| Code | 64 | 16 |
| Mathematics | 64 | 16 |
| Reasoning | 64 | 16 |

Each row contains 512 tokens and 511 predictions.

| Workload | Predictions |
|---|---:|
| Prefill | 163,520 |
| Decode | 40,880 |
| Total candidate predictions | 204,400 |

Decode evaluates the first 16 reference rows in each domain. Their original distributions are reused from the stored teacher.

The compiler's actual domain mask determines the required groups. The certificate must never assume all models have the same five domains.

### 4.2 Recommended numerical metrics

| Metric | Recommendation | Existing support |
|---|---|---|
| Mean NLL | Required | Yes |
| Perplexity | Required, derived from NLL | Yes |
| Relative perplexity change | Primary qualification metric | Yes |
| Paired NLL uncertainty | Required | Yes |
| Top-16 grouped KL | Required diagnostic | Yes |
| Top-1 agreement | Required diagnostic | Yes |
| Teacher top-5 containment | Optional diagnostic | Small instrumentation extension |
| Top-5 set overlap | Optional future diagnostic | Additional candidate ranking work |
| Exact full-vocabulary KL | Exclude from standard certification | Requires much larger reference evidence |

### 4.3 NLL and perplexity

For matched predictions:

\[
\mathrm{NLL} = \frac{\sum_i L_i}{\sum_i N_i}
\]

\[
\mathrm{PPL} = \exp(\mathrm{NLL})
\]

\[
\Delta\mathrm{PPL}\% =
100\left(\exp(\mathrm{NLL}_C-\mathrm{NLL}_R)-1\right)
\]

Here \(C\) is the compiled candidate and \(R\) is the original reference.

The certificate should publish the original and compiled NLL, both perplexities, the relative change, the number of predictions and the uncertainty separately for every domain and execution side.

Example using an existing historical measurement:

| English prefill | Value |
|---|---:|
| Original NLL | 2.111803 |
| Compiled NLL | 2.122162 |
| Predictions | 32,704 |
| Relative perplexity change | +1.041% |
| One-sided upper bound | +1.627% |
| Grouped KL | 0.083720 nat |
| Top-1 agreement | 86.858% |

Source: `docs/measurements/qwen4-mixed-16g-m4.json`.

This historical measurement illustrates the proposed report structure. It cannot certify another binary without matching provenance.

### 4.4 Gate verdict and uncertainty

There is a discrepancy between the historical narrative and the current implementation.

The historical mixed-precision report describes qualification using the upper confidence bound.

The inspected `src/compile.c:669–689` evaluates the weighted point estimate against the quality threshold. `src/compile.h:107–110` explicitly identifies the upper bound as informational.

The certificate should preserve both.

```json
{
  "gate": {
    "policy": "c2si-native-point-estimate-v1",
    "limit_pct": "5.000",
    "focus": null,
    "z": "1.645",
    "native_verdict": "PASS",
    "upper_bound_within_limit": true
  }
}
```

The ordinary +5% threshold corresponds to:

\[
\ln(1.05) \approx 0.04879016
\]

For each paired row, calculate the NLL difference and retain the standard error already computed by the gate.

The informational upper bound is:

\[
100\left(\exp(\Delta\mathrm{NLL}+1.645\,SE)-1\right)
\]

If `--focus` is active, preserve the corresponding weighting and effective limits.

A stricter release policy may require the upper bound to pass as well. That would be an explicit additional policy, independently versioned.

The existing native gate's exit code is authoritative. Code `0` indicates a passing evaluation, and code `2` indicates a completed evaluation outside the quality limit.

The orchestrator must distinguish that outcome from a crashed or incomplete evaluation.

### 4.5 KL divergence

The current runtime implements a useful grouped approximation.

For each prediction, take the teacher's top-16 tokens and aggregate all remaining probability mass into one residual bin.

\[
D_{\mathrm{KL}}^{(16)}(P\parallel Q)
=
\sum_{i\in T_{16}} p_i \log \frac{p_i}{q_i}
+
p_{\mathrm{rest}}\log
\frac{p_{\mathrm{rest}}}{q_{\mathrm{rest}}}
\]

The precise mask, dropped-token treatment, floating-point representation and residual handling must also be recorded.

`runtime/native.c:4998–5012` already implements this calculation.

For a shared support and consistently normalized distributions, grouping loses information and generally understates full-vocabulary KL.

Use the explicit metric name:

```text
kl_teacher_top16_rest_nat
```

Avoid the unqualified label `KLD`.

### 4.6 Reference storage cost

For 163,520 unique teacher predictions, the dominant storage cost for top-\(k\) distributions is:

\[
S = 163520 \times k \times (4+4)
\]

Each retained entry contains a 32-bit token ID and a 32-bit log probability.

| Reference representation | Approximate storage |
|---|---:|
| Ordered token IDs | 0.66 MB |
| Loss sums and counts | 0.005 MB |
| Top-5 distributions | 6.54 MB |
| Top-16 distributions | 20.93 MB |
| Top-32 distributions | 41.86 MB |
| Top-64 distributions | 83.72 MB |
| Full FP16 distribution, example vocabulary 248,320 | **81.21 GB** |
| Full FP32 distribution, same vocabulary | **162.42 GB** |

The existing top-16 teacher should therefore occupy approximately **21.6 MB plus metadata** for the complete five-domain cohort.

The example full-vocabulary calculation uses the padded output dimension documented in the [Qwen4 model card](https://huggingface.co/Qwen/Qwen4-35B-A3B). Real calculations must use the recorded reference readout.

**Full-distribution storage exceeds the owner's 1 GB approval threshold by a large margin.** It is technically unnecessary for routine certification.

### 4.7 Top-1 and top-5

Top-1 agreement measures whether the candidate selects the same highest-probability token as the original.

\[
A_1 = \frac{1}{N}\sum_t
\mathbf{1}[\arg\max Q_t=\arg\max P_t]
\]

The existing teacher supports a second inexpensive diagnostic.

\[
A_{1\in5} = \frac{1}{N}\sum_t
\mathbf{1}[\arg\max Q_t\in \mathrm{Top5}(P_t)]
\]

This measures how often the compiled model's preferred token was among the original model's five preferred tokens.

It requires only an additional counter in the existing scoring loop.

A genuine top-5 overlap metric requires retrieving the candidate's five highest-probability tokens:

\[
A_5 = \frac{1}{N}\sum_t
\frac{|\mathrm{Top5}(P_t)\cap\mathrm{Top5}(Q_t)|}{5}
\]

These metrics answer different questions. Neither should be presented as benchmark accuracy.

I would ship the existing top-1 metric first and postpone the additional counter until the main certification pipeline is stable.

### 4.8 Detailed evidence extension

The gate already holds row-level NLL, KL and agreement accumulators.

Its public JSON currently summarizes the domains.

Proposed minimal extension:

```bash
c2si gate ... \
  --rows-report "$RUN/private/gate-rows.jsonl"
```

Example record:

```json
{"domain":"code","side":"decode","row":3,"predictions":511,"reference_nll_sum":"1234.5","candidate_nll_sum":"1238.1","kl_sum":"41.2","top1_matches":438}
```

The extension should export existing measurements without changing scoring, evaluation order or pass criteria.

It enables independent statistical reconstruction and paired bootstrap intervals for the remaining numerical diagnostics.

---

## 5. Intelligence benchmarks

### 5.1 Harness selection

Use two existing evaluation projects.

| Harness | Responsibility |
|---|---|
| [EleutherAI LM Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness) | GSM8K, IFEval, MMLU-Pro, GPQA Diamond |
| [EvalPlus](https://github.com/evalplus/evalplus) | HumanEval+ generation format and functional correctness evaluation |

The LM Evaluation Harness provides existing task definitions, prompt construction, few-shot selection, answer extraction and metric aggregation.

EvalPlus provides existing code-generation evaluation and strengthened tests.

C2Si should implement model transport and certification logic. Benchmark content and scoring remain owned by their respective harnesses.

### 5.2 Benchmark inventory

| Benchmark | Items | Primary capability | Proposed use |
|---|---:|---|---|
| GSM8K | 1,319 | Arithmetic and multi-step problem solving | Quick, standard, full |
| IFEval | 541 | Verifiable instruction following | Quick, standard, full |
| MMLU-Pro | 12,032 | Broad knowledge and reasoning across 14 subjects | Standard subset, full |
| GPQA Diamond | 198 | Difficult scientific reasoning | Optional extended and full |
| HumanEval+ | 164 | Functional Python code generation | Optional isolated full evaluation |

The dataset counts come from the [GSM8K dataset metadata](https://huggingface.co/datasets/openai/gsm8k), [IFEval dataset](https://huggingface.co/datasets/google/IFEval), [MMLU-Pro dataset metadata](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro), [GPQA paper](https://arxiv.org/html/2311.12022v1) and [EvalPlus paper](https://arxiv.org/html/2305.01210v3).

### 5.3 GSM8K

**Recommendation — include in every tier.**

Use the existing [`gsm8k` task](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/gsm8k/gsm8k.yaml).

The inspected task definition uses:

- The `main` dataset configuration.
- Five few-shot examples from the training split.
- Generation-based evaluation.
- Strict and flexible answer extraction.
- Exact-match scoring.

Proposed primary metric:

```text
exact_match,strict-match
```

Also retain the flexible-extraction result and the number of answers that could not be parsed.

A substantial difference between the two extraction modes may indicate formatting degradation, especially when quantization affects instruction following.

The model adapter must preserve the harness's stop strings.

### 5.4 IFEval

**Recommendation — include in every tier and prioritize completing it in full.**

IFEval provides verifiable instruction-following tasks without requiring an external model judge.

The existing [IFEval task configuration](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/ifeval/ifeval.yaml) uses zero-shot generation and a 1,280-token limit.

Publish all four existing metrics.

| Metric | Meaning |
|---|---|
| Prompt-level strict | All instructions satisfied for a prompt |
| Instruction-level strict | Fraction of individual instructions satisfied |
| Prompt-level loose | All instructions satisfied under relaxed processing |
| Instruction-level loose | Relaxed individual-instruction score |

Use prompt-level strict accuracy as the primary result.

This is especially valuable for compiled assistant models because small numerical differences may affect formatting, length constraints and obedience even when general knowledge remains strong.

### 5.5 MMLU-Pro

**Recommendation — retain, with explicit subject-balanced sampling.**

MMLU-Pro contains more than twelve thousand questions across fourteen subjects.

The inspected [LM Evaluation Harness MMLU-Pro implementation](https://github.com/EleutherAI/lm-evaluation-harness/tree/main/lm_eval/tasks/mmlu_pro) uses generation, five demonstrations and a 2,048-token cap.

Its cost is substantial on this machine.

For standard certification:

- Select ten items per subject.
- Preserve the existing task prompts and extraction.
- Report all fourteen subject results.
- Report the subject-balanced subset score.
- Also derive an estimate weighted by the original subject population.
- Keep the ordinary full harness result separate.

Ten examples per subject provide coverage. They provide weak evidence about the performance of any individual subject.

A 140-item balanced subset must never appear under an unqualified `MMLU-Pro` headline.

Use:

```text
MMLU-Pro — stratified subset, 140/12032
```

### 5.6 GPQA Diamond

**Recommendation — optional because access and protocol matching require additional preparation.**

Use the existing [`gpqa_diamond_cot_zeroshot` task](https://github.com/EleutherAI/lm-evaluation-harness/tree/main/lm_eval/tasks/gpqa/cot_zeroshot).

The [official GPQA dataset](https://huggingface.co/datasets/Idavidrein/gpqa) requires acceptance of its access conditions.

Reference collection and evaluation must respect those conditions. No credentials enter the certificate.

The benchmark is short enough to run completely on this hardware. I would generally prefer a complete 198-item evaluation over publishing a 20-item estimate.

The scientific reasoning workload can require considerably longer generation than GSM8K. Record reasoning mode and truncation rates prominently.

### 5.7 HumanEval+

**Recommendation — evaluate all 164 problems when safe execution infrastructure is available.**

Use EvalPlus with one greedy completion per problem and report `pass@1` for the base and extended tests separately.

Example generated input:

```json
{"task_id":"HumanEval/0","completion":"<generated completion>"}
```

Evaluation command inside the isolated environment:

```bash
evalplus.evaluate \
  --dataset humaneval \
  --samples /work/samples.jsonl \
  --parallel 1
```

The current [EvalPlus evaluator](https://github.com/evalplus/evalplus/blob/master/evalplus/evaluate.py) checks for complete task coverage. The certification design should respect that requirement rather than assume that arbitrary subsets work with the stock evaluator.

Generated code is untrusted. The [original HumanEval project](https://github.com/openai/human-eval) explicitly recommends robust sandboxing.

The following separation is required.

1. Generate completions locally using the compiled model.
2. Stop the model and release its memory.
3. Transfer only the required evaluation inputs into an approved isolated environment.
4. Disable network access and provide no credentials or user-directory mounts.
5. Apply CPU, memory, process and time limits.
6. Import and hash the resulting EvalPlus evidence.

A disposable VM is preferable for a stronger isolation boundary.

If no approved environment exists, retain a `GENERATED_UNSCORED` result. Never present that state as a successful coding evaluation.

### 5.8 Benchmarks excluded from the default

| Benchmark family | Reason |
|---|---|
| Original MMLU | Considerable overlap with MMLU-Pro |
| HumanEval base alone | EvalPlus already supplies stronger tests |
| LLM-as-judge benchmarks | Introduce an external model, cost and judge variability |
| SWE-bench | Repository setup, execution environments and long agent trajectories |
| LiveCodeBench | Additional execution isolation and version-sensitive datasets |
| Long-context suites | Require separately qualified context and memory configurations |
| AIME-style reasoning | Highly sensitive to reasoning budgets and sampling protocol |

These are reasonable future extensions when a specific compiled model warrants them.

The initial certificate should remain practical on the M4 and have reproducible scoring without paid APIs.

---

## 6. Model interface and harness integration

### 6.1 The existing native server is sufficient

The runtime already exposes:

```text
model info
model score
model bench PREFILL_TOKENS
model generate MAX_TOKENS
model serve
model logits PREFIX_TOKENS
```

`runtime/native.c:6061–6079` documents these commands.

`serve` is a persistent standard-input/standard-output protocol.

An example request:

```text
generate 512
5 123 456 789 100 200
```

An example response:

```text
TOKEN 345
TOKEN 678
TOKEN 901
METRICS {"prompt_tokens":5,"prefill_ms":12.3,"decode_ms":85.7}
```

The server remains loaded for subsequent requests.

This is preferable to launching the model through the interactive chat CLI once per problem.

It also removes the need to implement an HTTP server solely for evaluation.

### 6.2 Recommended model adapter

Implement a Python class using the existing [LM Evaluation Harness model interface](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/api/model.py).

```python
class C2SiLM(LM):
    def generate_until(self, requests):
        ...

    def apply_chat_template(self, messages, **kwargs):
        ...

    def loglikelihood(self, requests):
        ...

    def loglikelihood_rolling(self, requests):
        ...
```

The initial adapter implements generation and chat rendering.

Likelihood methods explicitly reject unsupported requests until their target masking and continuation semantics have been qualified.

The selected existing generation tasks can run through `generate_until`.

Use the harness's Python API with the adapter instance. This avoids installing a plugin into the upstream package.

The [existing evaluator API](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/evaluator.py) also supports explicit sample indices, useful for deterministic subsets.

### 6.3 Transport responsibilities

Extract minimal common functionality from:

```text
frontend/chat/run.py
frontend/chat/session.py
frontend/chat/template.py
```

The adapter must:

1. Start the compiled model exactly once per evaluation session.
2. Render the prompt using the selected protocol.
3. Tokenize with identified checkpoint assets.
4. Verify that the prompt and requested output fit the compiled context.
5. Send the token IDs to `serve`.
6. Timestamp the first and subsequent `TOKEN` responses.
7. Decode output with the correct tokenizer.
8. Apply the harness's exact stopping and output-extraction semantics.
9. Read and preserve the terminating `METRICS`.
10. Return the expected response to the harness.

It must not invoke workspace tools, conversational history management, automatic continuation, retries with revised prompts or interactive reasoning controls.

### 6.4 Text stop sequences

The existing native server takes model stop IDs and maximum generation length.

External harnesses also use arbitrary text stop sequences.

The first adapter can truncate the returned text at the appropriate harness stop sequence while draining the remainder of the native response to maintain protocol synchronization.

This preserves the scored answer, but may waste generation time.

Record both:

```text
generated_tokens_raw
generated_tokens_scored
```

If wasted generation becomes significant, consider a small generic request-cancellation or stop-sequence extension to the existing server.

Validate that extension against uncancelled generation before using it for certification.

### 6.5 Context limits and truncation

For every request:

\[
\mathrm{prompt\_tokens}+\mathrm{max\_new\_tokens}
\leq \mathrm{context\_limit}
\]

A request exceeding the available context must follow its declared evaluation protocol.

Never silently remove demonstrations, shorten the original prompt or reduce the output cap.

Unsupported protocol requests should be accounted for explicitly. A benchmark with missing required items cannot receive a complete score.

### 6.6 General model profile

Proposed `certification.json`:

```json
{
  "schema": "c2si-model-profile-v1",
  "capabilities": {
    "text_generation": true,
    "chat": true,
    "code": true,
    "reasoning": true
  },
  "tokenizer": {
    "source": "compiled_metadata",
    "expected_fingerprint": "<sha256>"
  },
  "prompt": {
    "format": "chat",
    "template_source": "checkpoint",
    "template_sha256": "<sha256>",
    "system_prompt": null,
    "reasoning_effort": "off",
    "preserve_thinking": false
  },
  "generation": {
    "mode": "greedy",
    "batch_size": 1,
    "concurrency": 1,
    "stop_ids_source": "runtime_info"
  },
  "benchmarks": {
    "gsm8k": true,
    "ifeval": true,
    "mmlu_pro": true,
    "gpqa_diamond": true,
    "humaneval_plus": true
  }
}
```

The profile describes the evaluation of a particular model.

It does not change the compiler's lowering, weight layout or execution policy.

A plain completion model may require raw prompts. A code model may prioritize HumanEval+. A multilingual assistant may require additional established language benchmarks.

The profile should be validated against `model info`, tokenizer metadata and the compiled artifact's supported capabilities.

An unsupported capability becomes an explicit exclusion.

---

## 7. Dependencies and storage

### 7.1 Installation strategy

The existing `tools/requirements.txt` contains `tokenizers` and `jinja2`.

Extend certification through a separate locked environment.

Use a Python version supported by the selected harness revision. The inspected LM Evaluation Harness development configuration requires Python 3.10 or later.

Its [current dependency declaration](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/pyproject.toml) separates the core evaluation package from optional model backends.

This matters because C2Si already supplies inference.

Avoid installing Transformers, PyTorch model backends, vLLM or checkpoint weights unless a specific verified dependency requires them.

### 7.2 Estimated package costs

These are planning estimates for a fresh Apple Silicon environment. They were not verified through a package resolver during this review.

| Dependency | Estimated download | Estimated installed footprint |
|---|---:|---:|
| Bash, `shasum`, OpenSSH | Existing macOS tools | Existing |
| Python 3 | Existing supported installation preferred | Environment-dependent |
| Tokenizers and Jinja2 | 5–20 MB | 20–60 MB |
| LM Evaluation Harness core and dependencies | 120–300 MB | 400–900 MB |
| IFEval extras and NLTK resources | 10–40 MB | 30–100 MB |
| EvalPlus evaluation environment | 50–300 MB incremental | 150–700 MB |
| Optional general Transformers/PyTorch backend | Potentially hundreds of MB | **May exceed 1 GB** |
| Disposable evaluation VM or container runtime | **May exceed 1 GB** | **May exceed 1 GB** |

Shared dependencies make the rows non-additive.

The [IFEval utilities](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/ifeval/instructions_util.py) can attempt to download NLTK's `punkt_tab` resource during import. Pre-stage and hash that asset before offline execution.

The [EvalPlus upstream requirements](https://github.com/evalplus/evalplus/blob/master/requirements.txt) include inference providers and additional backends that are unnecessary for evaluating pre-generated completions.

Resolve and test an evaluation-only environment separately. Do not blindly install the complete development requirements.

### 7.3 Dataset sizes

| Dataset | Published approximate size | Access |
|---|---:|---|
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k) | 5.9 MB | Public |
| [IFEval](https://huggingface.co/datasets/google/IFEval) | 215 KB | Public |
| [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) | 4.21 MB | Public |
| [GPQA](https://huggingface.co/datasets/Idavidrein/gpqa) | 8.71 MB | Gated |
| [HumanEval+](https://huggingface.co/datasets/evalplus/humanevalplus) | 14.4 MB | Public dataset representation |
| Existing numerical teacher | Approximately 21.6 MB | Private evaluation artifact |

Published dataset sizes refer to available repository representations. Actual pinned releases, cached conversions and evaluation assets may differ.

EvalPlus should pin its official data release, currently identified by the inspected [HumanEval+ loader](https://github.com/evalplus/evalplus/blob/master/evalplus/data/humaneval.py) as `v0.1.10`.

### 7.4 Approval boundary

The normal `run`, `resume`, `plan` and `verify` commands must have no automatic download behavior.

A separate preparation workflow may report missing dependencies and expected sizes.

Before installation or downloading anything exceeding 1 GB, obtain the owner's approval with the resolved size. Apply the same rule to a combined installation transaction that exceeds that amount.

If package sizes cannot be established confidently, preparation remains pending.

A standard certificate should be possible without installing another inference engine or downloading any model weights.

---

## 8. Feasibility on the base M4

### 8.1 Estimation model

Use the supplied approximate throughput:

```text
Prefill      140 tokens/s
Decode        23 tokens/s
Concurrency    1
Batch size     1
```

The approximate inference time for \(N\) questions is:

\[
T=N\left(\frac{P}{140}+\frac{G}{23}\right)
\]

Where:

- \(P\) is the mean number of prompt tokens including demonstrations.
- \(G\) is the mean number of generated tokens, including reasoning.
- Additional costs include model startup, tokenizer work, evaluation, thermal pauses and discarded output after stop sequences.

The estimates assume ordinary greedy generation with a relatively short reasoning configuration.

Long reasoning traces can increase the runtime severalfold.

### 8.2 Per-benchmark cost

| Benchmark | Items | Assumed prompt | Assumed generated | Proposed cap | Time per item | Full inference |
|---|---:|---:|---:|---:|---:|---:|
| GSM8K | 1,319 | 900 | 180 | 512 | 14.3 s | 5 h 13 min |
| IFEval | 541 | 160 | 320 | 1,280 | 15.1 s | 2 h 16 min |
| MMLU-Pro | 12,032 | 1,600 | 260 | 2,048 | 22.7 s | 76 h |
| GPQA Diamond | 198 | 450 | 512 | 2,048 | 25.5 s | 1 h 24 min |
| HumanEval+ | 164 | 250 | 240 | 1,024 | 12.2 s | 33 min |

These prompt and generation lengths are estimates, not measured properties of this particular compiled model.

The 512-token GSM8K, 2,048-token GPQA and 1,024-token HumanEval+ caps are proposed protocol choices. They must be recorded as such.

IFEval and MMLU-Pro retain the maximum generation lengths found in the inspected harness task definitions.

### 8.3 Output-length sensitivity

If every item reaches its configured generation cap:

| Benchmark | Expected inference | At the proposed cap |
|---|---:|---:|
| GSM8K | 5.2 h | 10.5 h |
| IFEval | 2.3 h | 8.5 h |
| MMLU-Pro | 76.0 h | 335.8 h |
| GPQA Diamond | 1.4 h | 5.1 h |
| HumanEval+ | 0.6 h | 2.1 h |

MMLU-Pro dominates the complete evaluation cost.

For this reason, the planner should update its projected completion time after the first ten completed items of every benchmark.

Those items belong to the predetermined evaluation set. No additional benchmark is needed.

Record:

```text
estimated_total_seconds_initial
estimated_total_seconds_updated
mean_prompt_tokens_observed
mean_generated_tokens_observed
generation_cap_rate
remaining_items
```

Revised estimates must never modify the predetermined sample or generation configuration.

### 8.4 Numerical gate cost

A simple throughput estimate gives:

\[
163520/140 + 40880/23 \approx 2946\text{ seconds}
\]

That is approximately 49 minutes.

The existing historical candidate measurement took 4,172 seconds, approximately 69.5 minutes.

Gate scoring, vocabulary projection, evaluation accounting and the actual execution configuration differ from ordinary generation.

Use the historical observation as the planning anchor and reserve **65–85 minutes** for the full gate.

### 8.5 Proposed tiers

| Workload | Quick | Standard | Full |
|---|---:|---:|---:|
| Identity and provenance | Complete | Complete | Complete |
| Native numerical gate | Deferred or authenticated existing result | Full | Full |
| GSM8K | 12 | 100 | 1,319 |
| IFEval | 12 | 100 | 541 |
| MMLU-Pro | — | 140 | 12,032 |
| GPQA Diamond | — | Optional | 198 if authorized |
| HumanEval+ | — | Optional | 164 if isolated |
| Performance | Short existing workload | Repeated existing workload | Extended workload |
| Energy | Optional | Required when available | Repeated |
| Bandwidth | — | Optional | Yes |
| Kernel characterization | — | — | Yes |
| Signing and verification | Yes | Yes | Yes |

#### Quick

Expected duration **10–20 minutes**.

Intended for:

- Smoke qualification.
- Detecting obvious functional regressions.
- Checking model packaging.
- Checking that the certificate workflow works.

The current detached gate requires complete evaluation. Quick mode should initially defer it or reference an authenticated matching gate result from an earlier execution.

A quick certificate must visibly state that fresh numerical qualification was deferred.

#### Standard — recommended default

| Phase | Expected time |
|---|---:|
| Identity, hashing and preflight | 3–8 min |
| Full numerical gate | 65–85 min |
| GSM8K, 100 items | 24 min |
| IFEval, 100 items | 25 min |
| MMLU-Pro, 140 items | 53 min |
| Performance and energy | 20–35 min |
| Reporting and verification | 1–3 min |
| Additional overhead and cooling | 15–40 min |
| **Total** | **Approximately 3.5–4.5 hours** |

This tier provides complete numerical qualification, 340 external evaluation items and useful deployment performance evidence.

Its intelligence scores remain estimates from named subsets.

#### Full

Expected inference time for the five complete intelligence benchmarks is approximately 85.4 hours.

Including the numerical gate, extended hardware qualification, code execution, thermal pauses and evaluation overhead:

**Plan for approximately four to five days of available machine time.**

Long reasoning generations could extend that substantially.

The full tier should support interruption over several days without discarding completed intelligence evaluations.

If gated or isolated tasks cannot run, report `FULL_PARTIAL` with the exact exclusions.

### 8.6 Optional intermediate profile

A useful additional preset would be `standard-plus`.

Keep the ordinary standard plan, then:

- Complete IFEval.
- Complete GPQA Diamond if authorized.
- Complete HumanEval+ if isolated.

The additional inference cost is approximately four hours.

This offers broader evidence within an overnight execution window while avoiding the approximately 76-hour MMLU-Pro workload.

---

## 9. Statistical validity

### 9.1 Fixed deterministic subsets

Each released evaluation protocol defines a seed and an immutable item-selection algorithm.

Proposed default seed:

```text
1729
```

For each item, compute:

```text
SHA256(
    protocol_version ||
    dataset_sha256 ||
    task_name ||
    seed ||
    stable_item_id
)
```

Sort by the resulting digest and select the first required items within each declared stratum.

Use unambiguous canonical encoding for the combined fields.

For MMLU-Pro, perform selection independently per subject.

Advantages:

- Reproducible across Python and package versions.
- Independent of dataset iteration order when stable IDs exist.
- Quick samples can be subsets of standard samples.
- The owner cannot accidentally select a favorable subset after seeing results.
- The selected IDs can be independently reproduced.

Persist the final selected item manifest before launching inference.

If a dataset has no stable identifier, derive one from its canonical input representation and record the derivation version.

### 9.2 Confidence intervals

For ordinary binary accuracy, report a 95% Wilson score interval.

For a measured proportion \(\hat p\):

\[
CI =
\frac{
\hat p+\frac{z^2}{2n}
\pm z\sqrt{
\frac{\hat p(1-\hat p)}{n}+\frac{z^2}{4n^2}
}
}{
1+\frac{z^2}{n}
}
\]

with \(z=1.96\).

Approximate worst-case uncertainty near 50% accuracy:

| Items | Approximate 95% half-width |
|---:|---:|
| 12 | ±24.6 percentage points |
| 50 | ±13.4 pp |
| 100 | ±9.6 pp |
| 140 | ±8.2 pp |
| 164 | ±7.6 pp |
| 198 | ±6.9 pp |
| 541 | ±4.2 pp |
| 1,319 | ±2.7 pp |
| 12,032 | ±0.9 pp |

These intervals illustrate sampling uncertainty under an item-population interpretation. A completed fixed benchmark has an exact observed score on those items. Its uncertainty about future questions is a separate statistical interpretation.

Use the following methods for more complex cases.

| Metric | Recommended uncertainty |
|---|---|
| Numerical NLL change | Existing paired-row standard error |
| Numerical KL and agreement | Bootstrap entire rows |
| Matched original/candidate accuracy | Paired item bootstrap |
| MMLU-Pro stratified subset | Stratified bootstrap with fixed population weights |
| IFEval instruction accuracy | Cluster bootstrap by prompt |
| HumanEval+ greedy pass@1 | Wilson interval over problems |
| Throughput | Repeated-run distribution and block bootstrap when sufficient |
| Latency percentiles | Empirical quantiles and block-bootstrap intervals |
| Energy | Repeated workload mean and observed range |

Use 10,000 deterministic resamples for certificate generation where bootstrap intervals apply.

Avoid reporting an invented zero-width interval when evidence is insufficient.

### 9.3 Paired comparisons

For saved item-level reference results, calculate:

\[
d_i = c_i-r_i
\]

with \(c_i,r_i\in\{0,1\}\).

Report:

```text
Original correct, compiled correct
Original correct, compiled incorrect
Original incorrect, compiled correct
Original incorrect, compiled incorrect
```

Example:

| | Compiled correct | Compiled incorrect |
|---|---:|---:|
| Original correct | 76 | 6 |
| Original incorrect | 4 | 14 |

This illustrative result gives:

- Original accuracy of 82%.
- Compiled accuracy of 80%.
- Six regressions.
- Four improvements.
- Net difference of −2 percentage points.

The distinction between two changed answers and ten changed answers is valuable even when the aggregate difference is identical.

A paired bootstrap interval and optional exact McNemar test provide better evidence than comparing two independent accuracy intervals.

### 9.4 Qualification semantics

A statistically insignificant difference does not establish equivalence.

The default certificate should avoid an automatic intelligence pass/fail threshold until the owner defines acceptable degradation by benchmark.

A future non-inferiority policy could require the lower confidence limit of the paired difference to exceed a predefined negative margin.

The margin must be declared before evaluation.

Also record whether gate or benchmark inputs previously informed compiler tuning. `src/compile.h` explicitly recognizes that gate-driven retries can turn held-out data into a selection signal.

Repeatedly qualifying against the same panel reduces its independence as a final generalization test.

---

## 10. Performance and hardware measurement

### 10.1 Preserve existing workloads

Reuse:

```text
tools/final_test.sh
src/eval/bench.c
runtime/native.c
tools/energy.c
tools/membw.c
tools/computepeak.c
```

Do not invoke the current complete `final_test.sh` blindly.

The inspected script contains campaign-specific paths, model assumptions, relinking and temporary build management.

In particular:

- `tools/final_test.sh:26–35` identifies a specific staged model and BF16 directory.
- Its matrix uses an expert-slot size specific to the campaign.
- Its default step sequence includes linking.
- Its runtime benchmark and profiling code already supplies valuable reusable workloads.

Extract the general execution logic while keeping the existing campaign functional.

The certificate evaluates the exact distributed binary. Relinking would change the artifact being certified.

### 10.2 Performance workloads

| Workload | Existing mechanism | Intended result |
|---|---|---|
| Fresh prefill | Native `bench` and existing kernel prompts | Prompt throughput |
| Teacher-forced decode | Native `bench` | Stable workload comparison |
| Free generation | Persistent `serve` | User-visible generation throughput |
| First request | Fresh server process | Startup plus first-response latency |
| Warm requests | Existing final-test request sequence | Stable serving performance |
| Kernel profiling | `MODEL_PROFILE=kernels` | Time and bandwidth decomposition |
| Memory bandwidth | `tools/membw.c` | CPU bandwidth ceiling |

Reuse the existing prompt lengths of 64, 512 and 2,000 tokens where supported. Include the existing 4,096-token case in extended measurements when context and memory permit.

Pin the exact token IDs used.

For models with shorter contexts, preserve supported lengths and declare exclusions.

### 10.3 Throughput definitions

#### Prefill

\[
\mathrm{prefill\ tok/s} =
\frac{\mathrm{prompt\ tokens}-\mathrm{reused\ tokens}}
{\mathrm{prefill\ seconds}}
\]

A fully reused prompt receives a separate reuse result.

#### Teacher-forced decode

\[
\mathrm{decode\ tok/s} =
\frac{\mathrm{processed\ continuation\ tokens}}
{\mathrm{decode\ seconds}}
\]

#### Free-generation decode

The first output token comes from the prompt's final logits.

`runtime/native.c:5834–5838` already distinguishes this boundary.

Use the number of emitted tokens after the first output divided by the corresponding decode interval. Preserve stop-token behavior and actual execution-step counts.

This distinction is important because `tools/final_test.sh:200–215` currently calculates a rate from the number of observed `TOKEN` lines. Certification should normalize the denominator consistently with the native phase definition and maintain a legacy field if historical compatibility is needed.

For speculative configurations, separately record accepted drafts, proposals, decode steps and emitted tokens.

### 10.4 TTFT and latency

The runtime flushes token responses individually in `runtime/native.c:5723–5724` and subsequent generation paths.

The transport can timestamp the response stream using a monotonic clock.

Record:

| Metric | Boundary |
|---|---|
| Model startup | Process launch to readiness |
| Cold TTFT | Process launch to first emitted token |
| Warm TTFT | Request submission to first emitted token |
| First visible text | Request submission to first user-visible decoded output |
| Inter-token latency | Adjacent emitted token timestamps |
| End-to-end request latency | Request submission to terminating metrics |
| Tokenization latency | Input processing outside model inference |

Reasoning models may emit hidden reasoning before visible text. Publish TTFT and time to first visible text separately where the tokenizer and template support that distinction.

A fresh process does not guarantee cold filesystem caches. Use the label `process_cold` and record that the operating-system cache was uncontrolled.

Never flush system caches as part of normal certification.

### 10.5 Percentiles

Proposed minimum reporting rules:

| Metric | Minimum observations | Recommended observations |
|---|---:|---:|
| P50 | 10 | 50+ |
| P95 | 100 | 200+ |
| P99 | 1,000 | 5,000+ |

These are proposed reporting thresholds to prevent misleading tail-latency claims.

Standard-tier measurement should target at least 100 warm requests using repetitions of existing workloads and collect thousands of token intervals.

Consequently, a standard certificate can reasonably publish token-latency P99. Request-level P99 may remain unavailable.

A small number of repeated fixed prompts estimates runtime variability on those prompts. Record both observation count and unique prompt count.

### 10.6 ABBA and repeated measurements

`tools/final_test.sh` already alternates performance configurations in forward and reverse order.

Apply ABBA when comparing two executable configurations or runtime policies on identical workloads.

```text
Warm-up
A
B
B
A
Cooldown and validation
```

For more than two variants, retain the existing mirrored ordering.

Use two complete ABBA rounds when a meaningful comparative claim is required.

When evaluating a single compiled artifact:

- Keep a fixed request sequence.
- Repeat it under the same runtime configuration.
- Report dispersion.
- Avoid introducing an artificial baseline merely to produce an ABBA result.

A historical original-checkpoint timing obtained on another machine cannot form a paired ABBA comparison.

### 10.7 Backend verification

Record both requested and executed backends.

The current `tools/final_test.sh:427–450` already checks:

- Metal availability.
- Executed backend.
- Fallback reason.
- Positive command and dispatch counts.
- Requested and executed operation masks.
- Operation-level coverage.

Reuse these checks.

A requested GPU benchmark that actually executed the CPU path must be recorded as a fallback. It must not contribute to a claimed GPU measurement.

### 10.8 Memory

Collect existing runtime metrics, including:

```text
peak_rss_bytes
rss_bytes
footprint_bytes
compressed_bytes
memory_bytes
memory_budget_bytes
weights_bytes
kv_capacity_bytes
expert_budget_bytes
expert_slot_bytes
expert_slots
memory_pressure
```

Report the following as distinct quantities.

| Quantity | Interpretation |
|---|---|
| Package bytes | Total distributed executable and sidecar sizes |
| Runtime budget | Configured allocation policy |
| Peak process RSS | Maximum observed resident pages |
| Physical footprint | macOS task memory accounting |
| Group peak | Model plus orchestration and active evaluator processes |
| Compressed bytes | Memory compressed by macOS |
| KV residency | Current context storage |
| Expert residency | Mapped prefix and active slots |

Runtime `MODEL_MEMORY` is a model allocation budget. Process RSS and physical footprint can diverge from it.

The certificate therefore needs an independent guard.

### 10.9 SSD and expert caching

`runtime/native.c:5986–5991` already exports separate prefill and decode expert statistics.

Collect:

```text
hits
slot_hits
misses
rounds
read_bytes
read_ms
wait_ms
prefetches
prefetch_hits
skipped
```

For ordinary demand accesses:

\[
H =
\frac{\mathrm{hits}+\mathrm{slot\ hits}}
{\mathrm{hits}+\mathrm{slot\ hits}+\mathrm{misses}}
\]

Report prefix and slot hits separately.

Also calculate:

\[
\mathrm{explicit\ read\ bytes/token} =
\frac{\mathrm{read\ bytes}}{\mathrm{processed\ tokens}}
\]

\[
\mathrm{expert\ wait\ ms/token} =
\frac{\mathrm{wait\ ms}}{\mathrm{processed\ tokens}}
\]

Track separately:

- Expert file reads.
- PLE reads.
- KV spill reads and writes.
- Scheduled or speculative prefetch reads.
- Page-ins and VM faults.
- Cold expert skips or approximate execution.

Read operations issued by the runtime are measurable. The exact volume physically transferred from NAND may differ because of filesystem caching and operating-system behavior.

Use the label `explicit_runtime_io_bytes` unless an independently validated physical-device counter exists.

Dense models may have no expert-cache metrics. Their result is `NOT_APPLICABLE`.

### 10.10 Energy

`tools/energy.c:112–180` already supports:

```bash
energy --json --idle 3 --pid "$MODEL_PID" --wait
```

The tool signals readiness, samples the selected interval and completes after its input closes.

This permits precise measurement around existing serving workloads.

Preserve separate channels.

| Channel | Scope |
|---|---|
| `ri_energy_nj` | Selected process CPU/SME energy |
| IOReport GPU | Device-wide GPU activity |
| IOReport CPU | System-wide CPU channel when available |
| IOReport ANE | Device-wide ANE activity when available |
| IOReport DRAM | Memory-system channel when available |
| Idle baseline | Background system consumption |

Calculate:

\[
\mathrm{mJ/token}=\frac{1000E}{N}
\]

\[
\mathrm{average\ watts}=\frac{E}{t}
\]

For phase-specific decode energy, reuse the existing matched prefill-only subtraction methodology from `src/eval/bench.c`.

Publish both the raw intervals and the derived difference.

If a channel is unavailable, stale or failed to advance, report the reason. Never substitute zero.

Avoid summing overlapping process and system channels.

The certificate should distinguish process energy, measured device channels and complete system energy. A wall-power claim requires an appropriate external measurement.

### 10.11 Memory bandwidth and kernel analysis

Reuse `tools/membw.c` to establish the CPU bandwidth ceiling.

The existing final-test workload uses a 1 GiB memory region and measures sequential and chunked access across thread counts.

Run it separately from model inference.

The full certificate may include:

- Maximum CPU read bandwidth.
- Bandwidth at the model's actual thread count.
- Measured workload bandwidth.
- Estimated bandwidth utilization.
- Per-kernel timing.
- Existing compute ceilings.
- Time waiting for expert storage.

Use decimal GB/s consistently.

A standalone CPU bandwidth measurement is an explanatory hardware characteristic. It does not directly measure the model's total unified-memory traffic.

---

## 11. Machine safety and environmental controls

### 11.1 Memory policy

Proposed defaults:

```text
Default MODEL_MEMORY       8 GiB
Maximum test group        10 GiB
Concurrent model runs      1
Concurrent requests        1
Concurrent evaluators      1
Default MODEL_LOCK         0
```

The script parses memory values into integer bytes before validating limits.

Reject unrecognized units, malformed values, overflow and budgets above the configured ceiling.

The effective launch budget is:

\[
B_{\mathrm{model}} =
\min(B_{\mathrm{requested}},
10\,\mathrm{GiB}-B_{\mathrm{helpers}}-B_{\mathrm{reserve}})
\]

A conservative initial reserve of 512 MiB should be evaluated on the target machine.

The harness should measure its own footprint before starting the model and record any resulting budget reduction.

The existing compiler's `native_memory_room()` in `src/eval/bench.c:21–59` already subtracts compiler footprint and working buffers when constraining the native child.

Preserve this behavior for detached evaluation.

### 11.2 Independent process-group guard

Follow the measured-memory principles in `docs/en/hardware/memory-and-energy.md`.

Use a small macOS process-accounting helper or existing available native instrumentation to sample the complete process group.

Measure both RSS and physical footprint.

Proposed sampling policy:

| Stage | Action |
|---|---|
| Before launch | Check available memory, pressure and swap |
| Normal execution | Sample group memory every 250–500 ms |
| Approaching ceiling | Increase sampling frequency and stop scheduling |
| Above conservative guard threshold | Interrupt inference and preserve completed evidence |
| Confirmed 10 GiB breach | Terminate the group and invalidate affected measurements |

Memory sampling is a detection mechanism. It cannot mathematically guarantee that a transient allocation never crosses a threshold between samples.

Therefore, the actual preventive controls are conservative allocation budgets, constrained concurrency, reserved headroom and refusal to launch workloads whose memory requirements cannot fit.

Until the independent guard and headroom are validated, the pipeline cannot honestly guarantee a strict 10 GiB physical-memory maximum.

### 11.3 Idle-machine check

The existing `tools/final_test.sh:84–145` measures CPU load, memory pressure, swap and thermal restrictions.

Reuse its starting policy.

```text
CPU busy              <25%
Idle wait limit        240 seconds
Cooldown wait limit    600 seconds
Low-power mode         disabled for qualified performance
Memory pressure        normal
```

Record CPU activity before starting a measurement.

Sample the entire machine while serving is idle between blocks, since CPU utilization during inference includes intentional model activity.

For standard certification, delay or suspend performance work if these conditions are not met. The user can resume later.

### 11.4 Thermal monitoring without sudo

Existing commands include:

```bash
pmset -g therm
pmset -g
pmset -g batt
memory_pressure -Q
sysctl -n vm.swapusage
sysctl -n kern.memorystatus_vm_pressure_level
```

Capture available values for:

```text
CPU_Speed_Limit
CPU_Scheduler_Limit
CPU_Available_CPUs
lowpowermode
power_source
memory_pressure
swap_used
```

A small future native helper could additionally expose Apple's [ProcessInfo thermal state](https://developer.apple.com/documentation/foundation/processinfo/thermalstate-swift.enum).

```text
nominal
fair
serious
critical
```

These are thermal pressure indicators.

**`pmset -g therm` does not provide a reliable CPU temperature in degrees Celsius.**

Precise sensor temperatures and detailed privileged hardware telemetry are outside the default no-sudo certificate. Availability through other tools varies by hardware and macOS version.

Do not print a fabricated temperature derived from a CPU speed limit.

If `pmset` omits a field, record `unknown`. The current final-test implementation sometimes defaults unavailable limits to 100. The certification pipeline should preserve missingness explicitly.

### 11.5 Noisy-run handling

Reuse existing conditions from `tools/final_test.sh:150–177`.

A measurement becomes noisy when:

- The machine failed to become sufficiently idle.
- Memory pressure increased into a warning state.
- Swap usage grew by more than approximately 300 MB.
- The CPU speed or scheduler limit decreased.
- Low-power mode affected the run.
- A thermal restriction occurred during execution.

Additionally flag:

- Loss of available CPUs when the value is present.
- A change in power source.
- Missing required thermal telemetry.
- A runtime backend fallback.
- Large changes in effective memory residency.

For comparative performance:

1. Preserve every attempt.
2. Exclude invalid attempts from the qualified summary.
3. Repeat a complete affected comparison block after cooling.
4. Limit automatic retries to two per block.
5. Report persistent noise or insufficient clean measurements.

Numerical and intelligence answers remain eligible for separate evaluation when the execution completed correctly and the runtime configuration remained unchanged. Their timing may still be invalid.

---

## 12. Reproducibility and resumability

### 12.1 Run directory

```text
build/certificates/<run-id>/
    plan.json
    state.json
    events.jsonl

    inputs/
        identity.json
        environment.json
        model-info.json
        compiler-report.json
        profile.json
        protocols.json
        dataset-manifest.json
        sample-manifest.json

    private/
        numerical/
            gate.json
            gate.stderr
            gate-rows.jsonl
        intelligence/
            gsm8k/
            ifeval/
            mmlu-pro/
            gpqa/
            humaneval-plus/
        performance/
            requests.jsonl
            blocks.jsonl
            energy.jsonl
            memory.jsonl
            thermal.jsonl
            kernels.json
            membw.json

    scratch/

    public/
        certificate.json
        report.md
        evidence-index.json
        manifest.json
        manifest.sha256
        manifest.json.sig
        signer.pub
```

The public directory is the distributable certificate.

Private evidence can remain with the evaluator or be distributed separately where licenses and confidentiality permit.

### 12.2 Required provenance

| Category | Required fields |
|---|---|
| Compiler | Git commit, dirty flag, source diff digest, compiler executable SHA-256 |
| Runtime | Embedded runtime revision if available, runtime ABI or schema, executable SHA-256 |
| Compilation | Exact command arguments, bit plans, precision choices, budgets, flags, calibration identity |
| Source | Repository, immutable revision, configuration, tokenizer, shard hashes |
| Compiled package | Executable, experts, PLE, optional draft files, bundled metadata, sizes and hashes |
| Evaluation | Harness revisions, dependency lock digest, datasets, configurations, splits, seeds |
| Prompts | Template, system prompt, demonstration IDs, reasoning settings and rendered input digest |
| Runtime settings | Effective environment, threads, backend, KV, caching, approximation controls |
| Machine | Chip, CPU counts, performance/efficiency core counts, RAM, architecture |
| Operating system | macOS version and build, kernel version |
| Power | Power source, low-power mode, available thermal state |
| Execution | UTC timestamps, monotonic durations, attempts, interruptions, exclusions |
| Results | Counts, units, uncertainty, evidence hashes, reference compatibility |
| Certification | Schema version, protocol revision, signing principal and key fingerprint |

Separate the compiler that produced the model from the compiler executable used later to run its detached evaluation.

The current checkout revision cannot establish which compiler produced a historical binary.

Missing compilation facts should be reported as `UNKNOWN`. Future compiler reports should include a dedicated build-provenance record.

### 12.3 Runtime environment

Start evaluation subprocesses with a controlled environment.

Explicitly record applicable settings, including:

```text
MODEL_MEMORY
MODEL_BUDGET
MODEL_THREADS
MODEL_LOCK
MODEL_PREFILL
MODEL_DECODE
MODEL_PREFER
MODEL_REUSE
MODEL_DRAFT
MODEL_PREFETCH
MODEL_SKIP
MODEL_KV
MODEL_KV_SPILL
MODEL_SLOTS
MODEL_EXPERT_COMPACT
MODEL_GENERATED_Q4
MODEL_PROFILE
MODEL_HYBRID_OPS
MODEL_METAL_SHARED
MODEL_METAL_HYPER
```

This is an illustrative subset. The implementation should capture every relevant `MODEL_*`, `MODELC_*` and supported legacy alias in force.

Proposed baseline:

```text
MODEL_MEMORY=8G
MODEL_LOCK=0
MODEL_DRAFT=0
MODEL_PREFETCH=0
MODEL_REUSE=0
MODEL_SKIP=0
```

Preserve the model's qualified default numerical configuration unless the selected protocol explicitly requests another configuration.

Record unset variables separately from explicitly set values. Defaults can change across runtime versions.

Avoid passing credentials, unrelated shell environment values and user-specific paths into public evidence.

### 12.4 Immutable execution identity

Before inference, calculate:

```text
plan_sha256 = SHA256(canonical(plan.json))
```

The plan contains the artifact identity, selected item IDs, evaluation policies, reference hashes, runtime configuration and all other inputs affecting results.

The completed run references this digest.

Resume must reject accidental continuation if any immutable input has changed.

A changed memory budget, model file, tokenizer, benchmark revision or prompt template produces a different run identity.

### 12.5 Checkpointing

Each completed intelligence item receives a durable result record.

```json
{
  "task": "gsm8k",
  "item_id": "test:000017",
  "plan_sha256": "<sha256>",
  "prompt_sha256": "<sha256>",
  "output_sha256": "<sha256>",
  "finish_reason": "eos",
  "prompt_tokens": 847,
  "generated_tokens": 173,
  "metrics": {
    "strict_match": true
  },
  "status": "COMPLETE"
}
```

Use atomic publication of records or a transactional SQLite journal through Python's standard library.

The harness adapter may retrieve an already completed response from the journal when its complete request hash matches.

This allows the upstream harness to reconstruct the final aggregate with its original scoring machinery.

The native gate initially resumes at whole-phase granularity.

An interrupted ABBA comparison resumes at the beginning of its affected block. Individual timings from different incomplete blocks must not be assembled into one apparently paired result.

### 12.6 Failure isolation

Each phase has an independent state.

```text
PENDING
RUNNING
COMPLETE
FAILED
INTERRUPTED
SKIPPED
UNAVAILABLE
NOT_APPLICABLE
```

A failure in GPQA must not delete completed GSM8K, numerical or performance evidence.

Global failures are reserved for invalid artifact identity, memory safety violations, integrity failures or an inability to preserve trustworthy state.

The final report includes every scheduled task and its outcome.

Recommended top-level process exit codes:

| Code | Meaning |
|---:|---|
| 0 | Completed requested qualification |
| 2 | Completed with quality-policy failure |
| 3 | Partial evidence or unavailable required phase |
| 4 | Invalid artifact, reference or execution plan |
| 5 | Machine safety interruption |
| 6 | Signing or verification failure |
| 130 | User interruption |

Signing a partial record is permitted. Its partial status must remain conspicuous.

---

## 13. Machine-readable certificate

### 13.1 Proposed schema

Illustrative abbreviated certificate:

```json
{
  "schema": "c2si-quality-certificate-v1",
  "run": {
    "id": "<run-id>",
    "tier": "standard",
    "plan_sha256": "<sha256>",
    "status": "COMPLETE",
    "started_at": "<UTC timestamp>",
    "finished_at": "<UTC timestamp>"
  },
  "artifact": {
    "name": "<compiled-model>",
    "package_sha256": "<sha256>",
    "checkpoint_sha256": "<sha256>",
    "package_bytes": 26306401216,
    "files": [
      {
        "path": "model",
        "sha256": "<sha256>",
        "bytes": 2296394840
      }
    ]
  },
  "compiler": {
    "commit": "<git-commit>",
    "dirty": false,
    "report_sha256": "<sha256>",
    "compile_parameters_sha256": "<sha256>"
  },
  "runtime": {
    "revision": "<revision>",
    "memory_budget_bytes": 8589934592,
    "configuration_sha256": "<sha256>"
  },
  "machine": {
    "chip": "Apple M4",
    "cpu_cores": 10,
    "ram_bytes": 17179869184,
    "macos_build": "<build>"
  },
  "numerical": {
    "status": "COMPLETE",
    "native_verdict": "PASS",
    "teacher_sha256": "<sha256>",
    "quality_limit_pct": "5.000",
    "results": []
  },
  "intelligence": {
    "tasks": []
  },
  "performance": {
    "workloads": []
  },
  "resources": {
    "memory": {},
    "energy": {},
    "storage": {},
    "thermal": {}
  },
  "coverage": {
    "planned_tasks": 3,
    "completed_tasks": 3,
    "original_references_available": 0
  },
  "evidence_index_sha256": "<sha256>",
  "signer": {
    "principal": "c2si-release",
    "fingerprint": "<public-key-fingerprint>"
  }
}
```

All values are illustrative placeholders or examples. They do not constitute a newly measured certificate.

### 13.2 Individual benchmark result

```json
{
  "benchmark": "gsm8k",
  "variant": "main",
  "metric": "exact_match,strict-match",
  "status": "COMPLETE",
  "coverage": {
    "kind": "seeded_subset",
    "items_evaluated": 100,
    "items_available": 1319,
    "selection_seed": 1729,
    "item_set_sha256": "<sha256>"
  },
  "candidate": {
    "origin": "MEASURED",
    "correct": 80,
    "score": "0.800000",
    "confidence": {
      "level": "0.95",
      "method": "wilson",
      "lower": "0.711171",
      "upper": "0.866633"
    },
    "evidence_sha256": "<sha256>"
  },
  "references": [
    {
      "origin": "REPORTED",
      "score": "<author-value>",
      "source_sha256": "<sha256>",
      "comparable": false,
      "reasons": [
        "different_item_set",
        "unknown_reference_sampling"
      ]
    }
  ],
  "comparison": {
    "kind": "NOT_COMPARABLE",
    "delta_pp": null
  }
}
```

A validated schema must reject:

- Missing units or ambiguous scale.
- Non-finite numerical values.
- Scores outside their legal range.
- Incorrect evaluated-item totals.
- Missing mandatory provenance.
- Reported references without sources.
- Measured references without evidence digests.
- Numeric differences attached to incompatible references.
- Subsets identified as full benchmarks.

### 13.3 Public evidence index

The index should enumerate the supporting artifacts.

```json
{
  "schema": "c2si-evidence-index-v1",
  "files": [
    {
      "id": "native_gate",
      "visibility": "private",
      "sha256": "<sha256>",
      "bytes": 12034,
      "media_type": "application/json"
    }
  ]
}
```

The public index may commit to private evidence through hashes without distributing its contents.

Offline verification must distinguish evidence that was actually inspected from evidence whose digest was merely authenticated as part of the signed record.

---

## 14. Readable report

The Markdown report is generated exclusively from validated certificate data.

Example layout using historical numerical figures and illustrative placeholders:

---

### C2Si quality certificate

**Qwen4-Mixed-16G · Standard evaluation**

| Qualification | Result |
|---|---|
| Numerical quality | PASS |
| Original numerical reference | MEASURED · BF16 teacher |
| Intelligence evaluation | 340 selected items |
| Original intelligence comparison | Unavailable |
| Runtime configuration | 8 GiB |
| Certificate integrity | Verify using the accompanying signature |

#### Numerical quality against the original checkpoint

| Domain | Prefill ΔPPL | Upper bound | Decode ΔPPL | Upper bound |
|---|---:|---:|---:|---:|
| English | +1.04% | 1.63% | +1.03% | 2.09% |
| Italian | +0.27% | 0.81% | +0.41% | 1.59% |
| Code | +2.89% | 4.22% | +2.73% | 4.76% |
| Mathematics | +1.59% | 2.29% | +2.43% | 3.85% |
| Reasoning | −0.19% | 0.15% | +0.33% | 1.08% |

These example values are from the existing historical report.

#### Intelligence

| Benchmark | Coverage | Compiled | Original | Difference |
|---|---:|---:|---:|---:|
| GSM8K | 100/1,319 | Score and CI | Unavailable | — |
| IFEval strict | 100/541 | Score and CI | Unavailable | — |
| MMLU-Pro | 140/12,032 | Score and CI | Unavailable | — |

#### Performance

| Measurement | Result | Observations |
|---|---:|---:|
| Fresh prefill | Measured tok/s | — |
| Teacher-forced decode | Measured tok/s | — |
| Free generation | Measured tok/s | — |
| Warm TTFT | P50 and P95 | — |
| Inter-token latency | P50, P95 and P99 | — |
| Peak group memory | Measured GiB | — |
| Expert-cache hit rate | Measured percentage | — |
| Explicit expert reads | Measured MB/token | — |
| Process decode energy | Measured mJ/token | — |

#### Limitations

- Numerical reference evaluated on identified fixed token sequences.
- Intelligence results cover seeded subsets.
- Published author scores require protocol matching.
- Power measurements identify their available channels.
- The signature authenticates the certificate's contents and issuer.

---

The real report should additionally include protocol settings, comparability reasons, failed tasks, thermal exclusions, artifact hashes and verification instructions.

---

## 15. Hashing, signing and offline verification

### 15.1 Threat model

The certificate should detect:

- Substitution of the executable or weight sidecars.
- Modification of benchmark scores.
- Replacement of the reference teacher.
- Replacement of a dataset or prompt configuration.
- Alteration of a published Markdown report.
- Removal of declared failures from signed evidence.
- Signing with an unauthorized key.

It cannot independently establish that:

- The evaluator executed every claimed benchmark honestly.
- The model was never trained on benchmark data.
- The reported machine was physically isolated.
- The signed source implementation was free from bugs.
- An author-reported benchmark score is correct.
- A private signing key has never been compromised.

A compiler signature is an authenticated statement by the holder of a signing key.

It does not provide hardware attestation or proof of computation.

### 15.2 Canonical JSON

For version one, use a constrained canonical JSON format implementable with Python's standard library.

Rules:

- UTF-8 encoding.
- Object keys sorted in deterministic order.
- No insignificant whitespace.
- No duplicate keys.
- No byte-order mark.
- Unicode strings normalized according to the declared canonicalization version.
- Integer counts and sizes.
- Decimal strings with explicitly defined precision for measured fractional values.
- No NaN or infinity.
- No trailing newline in canonical JSON bytes.
- Arrays retain their semantic ordering.

Example:

```python
json.dumps(
    validated_object,
    ensure_ascii=False,
    sort_keys=True,
    separators=(",", ":"),
    allow_nan=False,
).encode("utf-8")
```

Normalization, decimal validation and duplicate-key rejection must happen separately.

Name the format `c2si-canonical-json-v1`.

Do not claim full RFC 8785 compatibility unless its exact number and key-ordering semantics are implemented and tested.

### 15.3 Hash every input and output

Use streaming SHA-256.

```bash
shasum -a 256 "$FILE"
```

Python's `hashlib.sha256()` is suitable for the structured verifier and large-file streaming.

The signed manifest contains:

```json
{
  "schema": "c2si-manifest-v1",
  "digest_algorithm": "sha256",
  "files": [
    {
      "path": "certificate.json",
      "bytes": 18472,
      "sha256": "<sha256>"
    },
    {
      "path": "report.md",
      "bytes": 9421,
      "sha256": "<sha256>"
    },
    {
      "path": "evidence-index.json",
      "bytes": 3221,
      "sha256": "<sha256>"
    }
  ],
  "inputs": [
    {
      "role": "model.experts",
      "sha256": "<sha256>",
      "bytes": 14775812096
    }
  ]
}
```

Include every declared evaluation input and retained output.

Transient scratch files need not be distributed, but any transient file that materially determines a result must have its identity preserved before deletion.

The manifest cannot include its own digest or detached signature without creating a circular dependency.

Use the following order:

1. Finalize evaluation evidence.
2. Generate `evidence-index.json`.
3. Generate canonical `certificate.json`.
4. Render deterministic `report.md`.
5. Generate canonical `manifest.json`.
6. Calculate `manifest.sha256`.
7. Sign the manifest.
8. Immediately verify the finished package.

The manifest hash becomes the external certificate identifier.

### 15.4 Signing technology

Recommend the OpenSSH signing functionality available through compatible macOS installations.

The [OpenSSH `ssh-keygen` manual](https://man.openbsd.org/ssh-keygen) documents detached signing, verification, namespaces and allowed-signers files.

Proposed namespace:

```text
c2si-quality-v1
```

Signing command:

```bash
ssh-keygen -Y sign \
  -f "$SIGNING_KEY" \
  -n c2si-quality-v1 \
  "$PUBLIC/manifest.json"
```

Expected output:

```text
manifest.json.sig
```

Verify with:

```bash
ssh-keygen -Y verify \
  -f "$TRUSTED_SIGNERS" \
  -I c2si-release \
  -n c2si-quality-v1 \
  -s "$PUBLIC/manifest.json.sig" \
  < "$PUBLIC/manifest.json"
```

The trust file contains an authorized public key and principal.

```text
c2si-release namespaces="c2si-quality-v1" ssh-ed25519 AAAA...
```

Probe the installed OpenSSH capabilities during `doctor`.

OpenSSL is a possible fallback through a separately specified and tested signature scheme. macOS installations may expose different OpenSSL-compatible implementations and feature sets.

Avoid silently substituting an unqualified signing backend.

### 15.5 Key management

The private signing key must:

- Remain outside the repository.
- Remain outside the compiled model.
- Remain outside distributed certificate directories.
- Never appear in logs, shell history arguments containing key material or Git.
- Use appropriate filesystem protections and preferably a passphrase or supported agent.
- Be available only to the intended issuer.

A compiler binary containing a globally shared private key would allow anyone who extracts it to issue forged certificates.

The compiler project should publish its authorized public key through a separately trusted project release channel.

There should be two issuer categories:

| Issuer | Interpretation |
|---|---|
| `official` | Signed by an authorized C2Si release identity |
| `local` | Signed by an independently managed evaluator key |

A local user can produce an authentic local evaluation without acquiring the official release identity.

The `signer.pub` included in the bundle is informational. Trust must come from an external key or independently authenticated fingerprint.

Support key rotation and a versioned offline revocation list. Record which trust information was used during verification.

### 15.6 Offline verification

The verifier should require only a supported Python standard library, SHA-256 support and the chosen native signature tool.

It must never launch the model, load original weights, fetch remote URLs or execute code from the certificate.

Verification sequence:

1. Validate paths and reject absolute paths, traversal, unexpected symlinks and duplicate entries.
2. Parse the manifest using strict JSON validation.
3. Confirm canonical encoding.
4. Recalculate the manifest digest.
5. Authenticate the signature against the external trust store.
6. Verify all embedded public output hashes.
7. Validate certificate schema and cross-field consistency.
8. Verify supplied model files when available.
9. Verify supplied private evidence and references when available.
10. Recalculate derived scores and verdicts to the extent supported by available evidence.

Example output:

```text
C2Si certificate verification

Manifest integrity          PASS
Signature                   PASS
Trusted issuer              PASS
Certificate schema          PASS
Readable report             PASS
Compiled model identity     PASS
Reference identity          AUTHENTICATED DIGEST ONLY
Raw evaluation evidence     NOT PROVIDED

Numerical qualification     PASS
Intelligence coverage       SEE SUBSET RESULTS
```

The verifier's result is independent of whether the compiled model passes its numerical quality threshold.

An authentic certificate documenting a failed gate is still an authentic certificate.

---

## 16. Work breakdown and acceptance tests

Each phase should be independently implementable and testable using tiny fixtures before scheduling real-model work.

No acceptance test described below was executed during this review.

### Phase I — Artifact identity and immutable execution plans

Implement:

```text
tools/certify.sh
tools/certify/plan.py
tools/certify/identity.py
tools/certify/schemas/
```

Support:

- `plan`
- `doctor`
- Profile loading.
- Artifact enumeration.
- Source and compiler provenance.
- Effective runtime configuration.
- Deterministic plan hashes.

**Acceptance tests**

- Two identical plans produce identical canonical bytes and hashes.
- Changing one expert-sidecar byte changes the artifact identity.
- Changing the tokenizer or profile invalidates the plan.
- Missing metadata is explicitly identified.
- An impossible budget is rejected before inference.
- A dense-model fixture works without expert or PLE sidecars.
- Planning performs no downloads or model execution.

### Phase II — Machine guard and durable execution state

Implement:

```text
tools/measurement/guard.py
tools/certify/evidence.py
```

Extract the relevant guard and measurement logic from `final_test.sh`.

Add independent process-group monitoring, signal handling and atomic evidence persistence.

**Acceptance tests**

- Mock thermal limits suspend scheduling.
- Missing telemetry remains unknown.
- Swap growth marks the affected performance block.
- A simulated memory-limit crossing terminates the supervised processes.
- Interrupting a task preserves previous completed records.
- Resume refuses modified immutable inputs.
- A failed benchmark does not remove other evidence.
- Existing final-test synthetic behavior remains covered.

### Phase III — Numerical certificate using the existing detached gate

Implement:

```text
tools/certify/reference.py
tools/certify/native.py
```

Integrate the existing teacher and detached evaluator.

Initially consume the current aggregate JSON without modifying the numerical code.

**Acceptance tests**

- Existing detached and classic gate fixtures produce matching numerical metrics.
- An invalid teacher digest is rejected.
- A binary or sidecar substitution is rejected.
- A different tokenizer or effective vocabulary is rejected.
- Gate exit code `2` produces a completed quality failure.
- Missing teacher data never causes original weights to be loaded.
- Quick mode cannot accidentally claim a fresh full gate.
- All evaluated domains and both execution sides appear in the report.

**Real-model decision gate**

The first future real-model run should compare the wrapper against a direct detached evaluation on the same binary and teacher.

The numerical results and native verdict must match.

### Phase IV — Certificate rendering, hashing and signing

Implement:

```text
tools/certify/render.py
tools/certify/verify.py
```

Support:

- Canonical JSON.
- Deterministic Markdown.
- Evidence manifest.
- Native detached signature.
- Trusted offline verification.

**Acceptance tests**

- Changing one byte of any signed output invalidates verification.
- An untrusted signer is rejected.
- An embedded replacement public key cannot establish trust.
- Duplicate JSON keys are rejected.
- Path traversal and symlink substitutions are rejected.
- A missing private evidence file is reported accurately.
- Verification works without the compiled model.
- Verification with a substituted compiled package fails.
- An authentic signed quality failure remains verifiable.

At this milestone C2Si can already distribute useful signed numerical certificates.

### Phase V — Native harness transport and GSM8K

Implement:

```text
tools/measurement/transport.py
tools/certify/lm_eval_adapter.py
```

Extract the existing persistent `serve` client.

Connect the selected pinned LM Evaluation Harness revision.

Start with GSM8K.

**Acceptance tests**

- A mock native server receives the expected token IDs.
- The adapter produces the same tokens as direct greedy serving.
- Chat rendering matches the pinned expected template.
- Context overflow is detected before inference.
- Stop strings spanning token boundaries are handled correctly.
- Raw and scored token counts remain distinct.
- Existing GSM8K answer extraction is preserved.
- Interrupt and resume reproduce an uninterrupted aggregate.
- No interactive tools or hidden conversation history enter prompts.

### Phase VI — Intelligence suite and reference matching

Add:

```text
IFEval
MMLU-Pro
GPQA Diamond
Seeded sampling
Reference compatibility
Paired statistics
```

**Acceptance tests**

- A fixed seed produces the same selected IDs across runs.
- Quick samples are nested inside standard samples.
- MMLU-Pro contains all fourteen required strata.
- A full original item-level reference can be projected onto the matching subset.
- A full published aggregate cannot be compared directly with a subset.
- A different thinking mode produces `NOT_COMPARABLE`.
- A mismatched few-shot demonstration changes the protocol identity.
- Strict and flexible answer metrics are preserved separately.
- Bootstrap calculations reproduce fixed statistical fixtures.
- Gated dataset access failure leaves the remaining suite usable.

### Phase VII — Performance and hardware integration

Extract the existing performance workloads from `final_test.sh` without linking or modifying the candidate binary.

Integrate:

- Native `bench` and `serve`.
- Request-level timestamps.
- Existing energy measurement.
- Runtime expert counters.
- Optional bandwidth and kernel characterization.
- ABBA comparisons.
- Noisy-run analysis.

**Acceptance tests**

- First-token timing is captured before terminating metrics.
- Prefill throughput excludes reused tokens.
- Decode throughput follows the actual native token boundary.
- Profile-enabled runs cannot contaminate ordinary speed summaries.
- Unsupported GPU execution is classified correctly.
- Zero-dispatch Metal measurements cannot pass as GPU work.
- Missing energy channels never produce zero-joule claims.
- Cache-hit calculations match hand-checked counter fixtures.
- Request P99 is withheld with too few observations.
- The evaluated model's digest is unchanged after all phases.

### Phase VIII — HumanEval+ isolated evaluation

Implement:

```text
tools/certify/evalplus_adapter.py
```

Support generation, sample export and importing an isolated EvalPlus result.

**Acceptance tests**

- Every generated completion maps to its expected task ID.
- Complete task coverage is checked before invoking EvalPlus.
- Generated source is never executed by the host orchestration process.
- The isolated execution environment receives no credentials.
- Timeouts and execution failures remain visible.
- Missing isolation yields `GENERATED_UNSCORED`.
- Imported results are bound to the exact generated sample digest.

### Phase IX — Detailed gate evidence and final qualification

Add the optional row export and teacher top-5 containment counter.

Qualify all tiers on representative artifacts.

**Acceptance tests**

- Enabling row export leaves existing numerical results unchanged.
- Aggregate metrics reconstructed from rows agree with the gate.
- Top-5 containment reproduces hand-constructed fixtures.
- A full standard certification stays inside its validated resource envelope.
- A deliberately interrupted long run resumes without repeated completed intelligence items.
- A distributed certificate verifies on another machine without original weights.
- A second model family uses the same pipeline without compiler-specific changes.

---

## 17. Ranked risks

### 1. Incompatible original benchmark references — Critical

Author-reported scores may use different prompts, reasoning budgets, sampling, datasets or model revisions.

**Mitigation:** exact protocol identity, explicit comparison classes, immutable reference evidence and refusal to calculate unsupported deltas.

### 2. Exceeding memory limits during evaluation — Critical

A Python harness can consume substantial additional memory alongside an 8–10 GiB runtime. File-backed memory and macOS accounting can diverge from the configured model budget.

**Mitigation:** conservative headroom, serialized workloads, independent group monitoring and validated preflight limits.

### 3. Unsafe execution of generated code — Critical

HumanEval+ requires running untrusted generated Python.

**Mitigation:** isolated evaluation, no host execution, no credential exposure and an explicit unscored state.

### 4. Incorrect model adapter semantics — High

A mismatched template, missing stop token or unintended reasoning setting can affect hundreds of answers.

**Mitigation:** token-level prompt fixtures, exact protocol hashing and parity against direct native generation.

### 5. Misleading statistical conclusions — High

A difference of a few percentage points on 100 questions is often within sampling uncertainty.

**Mitigation:** paired original references, confidence intervals, declared subsets and independently defined non-inferiority policies.

### 6. Signing creates excessive confidence — High

A valid signature can authenticate inaccurate or deliberately fabricated results.

**Mitigation:** transparent trust model, independent raw-evidence verification, reproducible plans and separately published authorized keys.

### 7. Long-running thermal and SSD variability — High

The base M4 may have significantly different performance after prolonged execution.

**Mitigation:** thermal monitoring, fixed workload repetition, mirrored comparisons, noise exclusions and resumable blocks.

### 8. Full benchmark duration — High

MMLU-Pro alone can consume several days. Longer reasoning can extend that to weeks.

**Mitigation:** seeded standard-tier samples, actual token-length forecasting and resumability.

### 9. Evaluation package drift — Medium

Harness changes can alter few-shot selection, parsing and aggregation without any change in model weights.

**Mitigation:** pinned revisions, dependency locks, task-definition hashes, dataset digests and regression fixtures.

### 10. Repeated use of held-out data — Medium

Compiler optimization informed by certification panels reduces their independence.

**Mitigation:** record data lineage, training and tuning exposure, preserve reserved evaluation splits and periodically introduce independently established holdouts when appropriate.

---

## 18. Open decisions for the owner

These choices should remain configurable until the owner establishes a release policy.

| Decision | Recommended default |
|---|---|
| Default tier | Standard, approximately four hours |
| Runtime memory | 8 GiB, maximum test group 10 GiB |
| Numerical qualification | Existing native point-estimate gate, upper bound displayed separately |
| Stricter release criterion | Optional requirement that every upper bound also passes |
| Intelligence scope | GSM8K, IFEval and MMLU-Pro subsets |
| Reasoning policy | Explicit model-profile configuration, separate protocol per effort |
| Original reference production | Preserve teacher and item-level results whenever original weights are available |
| Missing original intelligence scores | Publish candidate-only scores with explicit unavailability |
| GPQA | Opt in after dataset access is approved |
| HumanEval+ | Run only with approved isolated execution |
| Signing authority | Project release key plus separately identified local keys |
| Public evidence | Publish summaries and hashes, retain restricted raw inputs privately |
| Intelligence acceptance margins | Define after observing paired original/candidate behavior |
| Long campaign scheduling | Support interruption and multi-day resume |

The most consequential decision is whether preparing original references becomes a standard part of future compilation campaigns.

I recommend preserving the numerical teacher by default whenever the original checkpoint is evaluated, along with optional original intelligence results generated through the same pinned benchmark protocols.

This one-time investment makes future quantization experiments substantially easier to interpret.

---

## 19. Exact first three implementation steps

### Step 1 — Establish the model identity and execution plan

Create:

```text
tools/certify.sh
tools/certify/plan.py
tools/certify/identity.py
tools/certify/schemas/
tests/test_certify_identity.py
```

Implement only `plan` and `doctor`, canonical file identities, candidate-report validation, profile selection, tier expansion and integer memory-budget checks.

Use existing tiny test fixtures.

**Completion criterion:** a deterministic plan identifies every required model file and evaluation input, rejects unsupported configurations and requires no inference.

### Step 2 — Wrap the existing detached gate safely

Create:

```text
tools/certify/native.py
tools/certify/reference.py
tools/certify/evidence.py
tools/measurement/guard.py
tests/test_certify_gate.py
```

Reuse the existing detached gate, thermal checks, compiler child-memory accounting and regression fixtures.

Preserve the full JSON, exit status, raw diagnostic output and reference identity.

**Completion criterion:** numerical certification produces the exact native results and correct verdict without possessing the original weights. Invalid identities fail before scoring, and interruptions preserve evidence.

### Step 3 — Produce and verify the first signed certificate

Create:

```text
tools/certify/render.py
tools/certify/verify.py
tests/test_certify_verify.py
```

Generate the canonical certificate, readable report, manifest and detached signature.

Verify the package against a separately supplied public key.

**Completion criterion:** another machine can authenticate the numerical certificate offline, optionally verify the compiled executable and sidecars, and detect any modification of the authenticated record.

Only after these three steps would I introduce external intelligence harness dependencies.

---

## 20. Verification limits of this design review

I inspected the current repository at commit `aab1746`, the measurement protocol, relevant sections of `docs/design/metal-prefill.md`, the native evaluation and serving implementations, existing measurement tools, historical reports and upstream benchmark documentation.

The root `AGENTS.md` and `CLAUDE.md` files were absent in the inspected checkout. I followed the supplied project instructions. The requested codebase graph tools were unavailable, so source discovery used targeted file reads.

The following remain unverified:

- Whether the specific retained Qwen4-Mixed-16G artifact includes a candidate report accepted by the current detached gate.
- Whether its original exported teacher remains available with a trustworthy external digest.
- Whether complete matching original intelligence reference results exist.
- Actual installed dependency sizes and Apple Silicon compatibility of the selected harness revisions.
- Actual prompt lengths, generation lengths and benchmark durations.
- Actual memory overhead of the combined harness and compiled model.
- Availability and accuracy of all energy and thermal channels on this Mac.
- Availability of an approved isolated HumanEval+ execution environment.
- Compatibility of the installed OpenSSH version with the proposed signing workflow.

No files were modified, no builds or tests were executed, no models were launched, and no packages or datasets were downloaded.

---

## Final design decision

Proceed with a **signed, reference-aware certification pipeline** built around the existing detached numerical gate and native persistent inference protocol.

The proposed standard certificate requires approximately four hours on the stated M4 under the assumed generation lengths. It provides complete numerical qualification, 340 established intelligence benchmark items, repeated performance measurements and authenticated provenance.

The full certificate remains a multi-day qualification campaign.

The most valuable existing capability is the approximately 21.6 MB numerical teacher. It already preserves enough information to compare future compiled candidates against the original checkpoint across more than 160,000 reference predictions, including grouped KL divergence and top-1 agreement.

Extending the same preservation principle to item-level intelligence evaluations would allow C2Si to distribute compiled models whose quality can be meaningfully compared with their original checkpoints long after the original weights have been removed.


