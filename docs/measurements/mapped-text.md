# Hybrid text compilation on CPU

The experimental `--weights source` mode uses [validated tensor metadata](../../src/frontend/hybrid.c) to generate a schedule of operations and file offsets for the [mapped decoder](../../runtime/mapped.c). The decoder reads its original shards at runtime. A small executable does not reduce the storage needed by the weights. Keep the original files together. The decoder checks file sizes and header hashes on open. It does not rehash the full payload.

The input layout has `params.json`, a Megatron sublayer pattern, and indexed or single-file safetensors. The frontend binds delta products with repeated updates, unrotated sparse MQA, dense or latent routed squared-ReLU projections and wide residual streams. The shape and parameters select these operations. The recipe has no repository-name or parameter-count check. The CPU path processes up to eight prompt tokens per block. Recurrent updates and attention reads remain causal. Its FP32 recurrent state, residuals, index scores and KV differ from the vendor's reduced-precision execution.

```sh
make -j4 build/c2si
model=data/models/NemoChonk-Nano-95B-A7B-Preview
binary=data/builds/NemoChonk-Nano-95B-A7B-Preview/mapped-text
build/c2si inspect "$model"
# Use a fresh output name for a new build.
build/c2si compile "$model" --weights source -o build/decoder
"$binary" info
MODEL_HEAD_GREEDY=1 MODEL_PREFETCH=2 "$binary" complete "$model" 2 'La capitale italiana è'
```

`complete` adds a BOS token and treats the supplied text as ordinary input. It implements raw completion. Use `build/c2si tokenize "$model" --ordinary` to obtain counted IDs. `generate MODEL_DIR COUNT ID...` expects the IDs without a count and writes one greedy ID per line. `logits MODEL_DIR ID...` writes the full final vector as little-endian float32.

## Compiling a package

```sh
make -j4 build/c2si
build/c2si inspect "$model"
package=build/automatic
MODELC_TMPDIR="$PWD/build" build/c2si compile "$model" -o "$package" --weights search
"$package/model" info
```

`--weights search` keeps this side route's own search until the shared pipeline replaces it; a plain `compile` of a `params.json` checkpoint now takes the shared pipeline ([nano-standardization](../design/nano-standardization.md)). The search builds a source reference and profiles routing on the 90 search rows from the three standard panels. It offers ternary, Q3 and the original MXFP4 representation for each expert projection. Eligible BF16 projections can use Q4, Q8 or their original representation. Stored FP8, embeddings, router, vectors and other fixed parameters retain their original bytes.

For routed experts whose input and output dimensions are multiples of 64 within the native quantizer limit, the compiler uses the [MoE training row selector](../../src/analysis/moe.c), 32 rows per domain by default. It excludes the held-out gate neighborhoods. The source decoder accumulates a 64 by 64 second moment per projection over the routed inputs after MX rounding. Each projection pools its column groups. The compiler adds a prior from the same layer and projection direction to cover rare or unseen experts.

The [native GPTQ fitter](../../src/quant/quant.c) applies its signed Hadamard rotation, damped inverse Cholesky factor, error feedback and header repair within each 64-column group. The compiler measures activation-weighted error on samples from each projection for ternary and Q3. The four-row [NEON kernel](../../runtime/tech/affine_tile.h) reads independent FP16 units for each group. This bounded approximation omits cross-group correlations and uses the source activations for both projections. Full-width sequential GPTQ with a refitted upstream projection has different calibration semantics. Other eligible shapes and compact dense weights use the group32 estimator and kernels.

The shared allocator prices aligned storage including scales. Expert costs use the highest observed route frequency across the five domains, with the shared route prior to give unseen experts a nonzero weight. The native search measures actual CPU decoder losses including activation rounding and changes in routing.

The search bisects the feasible weight range for up to `QUALITY_ATTEMPTS` candidates. It uses the worst domain's relative perplexity growth in log space with the compiler's search margin. The default small-gain stopping rule applies to passing allocations. Only one candidate payload exists at a time. If needed, the compiler rebuilds the smallest passing allocation tested. The separate prefill and decode gate below decides publication. A successful package includes `report.json` with both input digests, the per-domain search losses relative to the source, the selected size and the held-out verdict.

`--budget` sets a maximum in weight bytes. Leave room for the executable and tokenizer. Without a cap, reserve the upper bound printed by `inspect`. `--quality` defaults to 5 percent. `--corpora` selects the input directory. Fixed encodings and manual RMS experiments require the explicit diagnostic modes below.

The package contains the native executable, `model.hot`, and available top-level tokenizer and license files. ID requests need no tokenizer. For raw completion supply the directory with the matching tokenizer. The compiler stages the files beside the requested destination and refuses to replace an existing package. The default checks the full payload at startup. New builds use SHA-256 per MiB and expose an optional first-use verification policy. This adds cold-start cost outside the reported prefill and decode times. Reuse a single server across requests.

The compiler uses the native grouped search and gate protocol for automatic packages. The report includes calibration and search input digests, the SHA-256 of the ordered shard digests, per-domain perplexity changes, the top-16 KL estimate and top-1 agreement. The reference cache stores the search losses with routes and the complete gate teacher separately. Keys cover shard contents, layout, reference executable, compiler reference, host settings and the respective ordered inputs. The cache defaults to build/cache. The --cache directory overrides this location. Calibration moments and the packed candidates are outside that cache.

The hybrid frontend binds its own operation schedule. It uses the same [runtime_build and runtime_link_attested](../../src/emit/link.c) functions as the staged linker. The CPU decoder maps its weights from a separate file. The linker checks the file size against the decoder's declared weight length. A package does not expose the staged BF16 manifest, PLE or Metal tuning interface. The automatic build covers the text decoder only. The older diagnostic packages remain unchanged.

## Diagnostic builds

Without `--standalone`, the quantized modes produce an executable and a sibling `.hot` file with the recompressed matrices only. The remaining tensors still come from the checkpoint. This permits small trial builds before exporting a large payload.

* `q8` and `q4` use the shared [group32 encoder](../../src/emit/draft_pack.c) and [NEON kernels](../../runtime/tech/group32_kernel.h). A group has 32 signed codes and one FP16 scale. The input is packed to INT8. For scaled BF16 the compiler applies the original E4M3 rounding before fitting the weights, and the runtime retains MX input rounding. Matrices are processed in tiles of up to 1,048,576 values.
* Eligible matrices have BF16 source data, at least 32 rows and complete 32-column groups. The embedding and expert router retain their original representations. The diagnostic build without an expert override preserves packed MXFP4 experts, stored FP8 matrices, small projections and vector parameters.
* `mixed` probes up to 4,096 evenly spaced groups per dense or shared FFN projection. It selects Q4 when the shared width estimator fits a relative RMS error budget of 0.095, otherwise Q8. Other eligible matrices use Q8. The budget is an experimental weight-error heuristic. This estimate uses weights alone. Run the separate perplexity comparison before relying on a candidate. Inspect `q4_matrices` and `q8_matrices` for the actual selection.

## Expert selection and quality checks

The installed binaries used for the earlier M4 measurements predate automatic allocation. Their measurements apply only to those builds. Explicit `--weights` builds bypass automatic selection and verification. For a separate comparison, use `c2si gate-mapped MODEL_DIR SOURCE_BINARY CANDIDATE_BINARY` with fresh binaries. The diagnostic `--expert-rms` option has no role in automatic compilation.

The earlier manual planning runs on the original checkpoint are recorded here for reproducibility. These are storage estimates. All 361 dense projections used Q8 and no expert selected ternary in those runs.

| Diagnostic RMS budget | Q3 projections | MXFP4 projections | Standalone weight bytes | Trial GB |
| --- | ---: | ---: | ---: | ---: |
| 0.18 | 25 | 28,647 | 54,019,908,520 | 4.44 |
| 0.20 | 6,085 | 22,587 | 52,232,741,800 | 12.78 |
| 0.22 | 27,905 | 767 | 45,797,761,960 | 42.81 |

For new packages, `MODEL_VERIFY=lazy` checks each touched MiB once before serving it to workers. The server reports cumulative `verified_bytes`. Untouched blocks can contain undetected damage until accessed. Keep files immutable while mapped. Omit the option or set `MODEL_VERIFY=full` for a full check. The startup effect on Nano is unmeasured.

The decoder's `score MODEL_DIR` reads counted token rows and emits total negative log likelihood and the number of predictions per row. The first token is input only. `gate-mapped` compares a source binary with a candidate using the existing panel loader and paired standard error. It checks matching parameter and shard header fingerprints and vocabulary size. This fingerprint omits the tensor payload. Supply the original matching checkpoint and tokenizer. The comparison covers English, Italian, code, math and reasoning. Each domain uses 64 rows of 512 IDs for batched prefill and the first 16 rows for single-token decoding. The upper bound on the paired log loss gap uses 1.645 standard errors. A bound above 5% relative perplexity growth in any domain or mode returns failure. The automatic compiler applies this bound at the requested quality limit before publishing. It compares with the mapped CPU source and gives no vendor certification.

The corpus preflight with the actual tokenizer validated 320 rows and all token ranges. The ordered gate input digest was `cc8c29437ed0b8143067884f1bf6089b718f76c73cc432071e7171874e56aab0`. The full gate on the real checkpoint remains unmeasured. The optional `C2SI_TEST_FULL_PANEL=1 make test-mapped` runs the full panel dimensions on repeated synthetic inputs with a tiny decoder. It tests orchestration and numerical consistency. A separate controlled scorer checks rejection of a regression confined to the reasoning decode panel.

## Layer-wise scoring

The compiler passes fixed-length row counts through MODEL_SCORE_ROWS for the source and MODELC_NATIVE_ROWS for candidate scoring. The [shared iterator](../../src/common/sweep.h) keeps layer and batch boundaries consistent across reference paths. The mapped decoder retains one window in memory. It reuses weights across up to 8,192 prediction positions, or 16 rows of 512 IDs. The bound text reference retains its existing 16,384-position expert limit. No CLI option is needed.

Each row starts with fresh recurrent, convolution and attention state. The decoder groups work by expert within a window and sums each token's contributions in router rank order. With teacher-forced IDs, the decode gate runs each layer’s single-token serving kernels in causal order for each sequence while keeping the layer resident. It covers all 16 decode rows per domain. The gate measures likelihood. Only a separate generation benchmark can measure serving speed. Direct streaming requests retain the prompt batch setting. The tiny test compares every score and route count across a 16-row window and a one-row tail against single-token execution.

The Nano training selector produced 160 rows of 512 IDs. A calibration check fed the first four IDs of one row per domain through all 72 operations. All 28,672 second-moment matrices were finite and symmetric, including zero matrices for unvisited projections. The 64 by 64 FP32 matrices occupied 448 MiB. This checks the calibration layout. It cannot establish expert coverage or the quality of fitted weights.

A short M4 check on the real source used two six-ID rows with 10 predictions. Layer-wise single-token scoring took 14.14 s and incremental scoring took 81.07 s. The two row losses matched exactly. All 10 top-1 IDs agreed with the batched teacher. The summed KL estimates were below 2e-14 per row. Other tests ran concurrently. This one pair does not establish a throughput ratio for a full gate or a packed candidate.

Before adding calibration and the shared native score normalizer, on the M4 with the original Nano shards, a paired `score-routes` check used two counted rows of IDs 1–33 and 100–132. The previous decoder took 80.43 s and the new decoder took 20.47 s. Reversing the order gave 20.06 s then 84.62 s. The combined ratio was 4.07×. All four outputs matched byte for byte, including per-row losses and expert counts. The new decoder used `MODEL_SCORE_ROWS=2`.

The first 16 search rows took 456.80 s in one `score-routes` invocation. The 8,176 predictions produced finite row losses and 2,289,280 expert assignments. Every row recorded exactly 5,110 assignments in each of 28 routed layers. This checks accounting only. The previous run stopped after four rows, so there is no matched 16-row baseline. Other local tests overlapped part of this run. At the observed rate, the 90-row source pass would take roughly 43–46 minutes, depending on the last partial window. Candidate packing, rescoring and the separate held-out gate are additional.

## Reusing work

The native and mapped runtimes share [request helpers](../../runtime/tech/serve_common.h), [KV page management](../../runtime/tech/kv_spill.h), [DeltaNet updates](../../runtime/tech/deltanet.c) and [ranking](../../runtime/tech/draft_rank.h). The following example forces spill on a short prompt. Use a private, writable scratch directory.

```sh
mkdir -p build/kv-test
{
  for repeat in 1 2; do
    printf 'generate 2\n6 1 2599 9056 1398 10188 1460\n'
  done
} | MODEL_REUSE=aligned MODEL_ALIGNED_PREFIX=auto MODEL_PREFETCH=2 \
    MODEL_KV_SPILL="$PWD/build/kv-test" MODEL_KV_SPILL_RAM=256K \
    "$binary" serve "$model"
rmdir build/kv-test
```

* `serve` accepts counted `generate` requests. `MODEL_REUSE=turn` retains one exact recurrent and convolution checkpoint before the last prompt token. `aligned` uses a 32-token boundary when available. It can reuse a matching live extension. A divergent prefix triggers replay. `MODEL_REUSE=0` disables reuse.
* `MODEL_KV_SPILL` activates private unlinked backing files. The RAM setting limits hot KV records only. The mapped decoder stores FP32 K, V and index keys. The regular runtime's compact KV5 format, total memory planner and Metal path are separate.
* `MODEL_BATCH=1..8` controls prompt batching. The default is eight. A block stops at a saved prefix boundary. Shared projections reuse the decoded weights across tokens. Requests to the same expert share a batched product, followed by each token’s original rank-ordered sum. `expert_merges` counts avoided expert calls.
* `MODEL_EXPERT_CACHE=256M` enables an optional direct-mapped cache for packed expert codes and scales. A repeated route can displace a less frequent entry. The budget covers packed bytes. Counters and scratch space are additional. Hits and loads count expert calls after merging, independent of OS page residency. A budget below one expert disables storage. The default is off.
* `MODEL_PREFETCH=N` hints the pages of the first N selected experts before the preceding mixer runs. It uses the learned shortcut to select experts early. A successful OS hint does not establish a cache hit.
* `MODEL_HEAD_GREEDY=1` reduces BF16 head tiles to their local winners. `MODEL_DUMP_LOGITS=FILE` in serve mode keeps the full scores and appends the regular two-word header and vector. Leave it unset outside debugging.

## Scope of verification

Run `make test-mapped PYTHON=python3` with NumPy installed. [The test](../../tests/check_mapped_text.py) compares logits with an independent tiny forward, including top-k index selection, packed experts and scaled matrices. It compares all prompt logits and generated IDs between cold and cached requests, forces disk eviction, changes prefixes, and checks malformed inputs.

The [official checkpoint](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07) was checked against its published file digests. The [reference implementation](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia) informed the equations. No vendor logits or full evaluation panels were available for comparison.

In the initial single-token implementation on a 16 GiB Mac, two requests for “The capital of France is” with the above settings and logit dumps produced IDs 13125 and 1046. All 262,144 first-step logits matched byte for byte between requests. The second reused five of six tokens. The process reported 44.19 s then 7.77 s of prefill, 7.85 s then 7.81 s for one additional decode step, and peak RSS of 7,172,734,976 bytes. OS cache warmth also changed. This pair does not isolate a speedup or measure sustained generation.

In that initial build the Italian raw completion above generated “ stata sede” in 42.77 seconds. It did not name the city. The process peaked at 7,239,843,840 bytes RSS with 3,070,516 page faults. The compact head was enabled for this run. The two prompts are too short to establish model quality.

The measured build omits the vision tower and MTP. It has no chat template, DFlash, tuning or production qualification. The advertised context is a configuration limit. Long sequences on the real checkpoint remain untested.

## M4 comparison on 16 GiB

The [per-request measurements](mapped-text-m4.json) compare the same four counted prompts (26 input tokens) and three greedy tokens per request. Each process served the full set with `MODEL_REUSE=0`, `MODEL_PREFETCH=2`, `MODEL_KV_SPILL_RAM=64M`, private spill files and full logit dumps. The eight post-prefill decode steps are a small sample. Runs were sequential and the OS page cache was uncontrolled. The cache experiment overlapped other build activity. Timings exclude process startup.

| Run | Total prefill, s | Decode, s/token | Peak RSS, GiB | Matching IDs / 12 | Mean KL, nats |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial source | 180.17 | 7.770 | 6.87 | 12 | 0 |
| Batched source | 50.52 | 7.804 | 6.71 | 12 | 0 |
| Batched source with 256 MiB cache | 55.75 | 9.219 | 7.22 | 12 | 0 |
| Q8 trial | 21.37 | 0.891 | 7.69 | 12 | 0.00435 |
| Q4 trial | 14.41 | 0.486 | 7.92 | 11 | 0.02514 |
| Mixed trial | 22.72 | 0.669 | 8.14 | 12 | 0.00435 |
| Standalone mixed package | 27.03 | 1.161 | 7.76 | 12 | 0.00435 |

The scalar and batched source variants matched bit for bit at all four prompt positions. Batching merged 2,292 expert calls over these requests. Cache performance was inconclusive and it stays disabled by default.

The preliminary selection required finite logits, all 12 IDs unchanged, mean first-step KL(source || candidate) below 0.01 nat and faster decode than batched source. Q4 missed both the ID and KL criteria. Mixed selected Q8 on all 361 eligible matrices. The Q8, mixed and packaged prompt logits were identical. The differing timings across these three runs show why the sample cannot rank equivalent layouts by speed.

The retained package in `data/builds/NemoChonk-Nano-95B-A7B-Preview/Mixed` contains 54,062,908,258 bytes including the tokenizer and license. Its 54,027,281,320-byte payload stores the routed experts as original MXFP4 with block scales. The original source includes vision and MTP tensors excluded from this package. The difference in size is only partly attributable to recompression. The first server launch took approximately 107.4 s before inference, including full-file verification. Peak RSS excludes nonresident mapped pages.

The source decoder used for comparison is an experimental implementation. Agreement with it cannot establish vendor parity, long-context correctness or the five-domain perplexity bound used by Qwen4.

### Additional prompts

The [comparison tool](../../tools/measurement/mapped_compare.py) ran the package first and the optimized source decoder second on five fresh short prompts. The first token matched on four of five, with mean KL 0.00528. For “Il capoluogo della Toscana è” the source chose “ Firenze” (63534), while the package chose “ una” (2278). A separate ten-token package completion produced “ una città che si può visitare in un giorno,” in 123.09 s including startup. This is a material output difference. Keep the package experimental and use the source path for comparison.

```sh
package=data/builds/NemoChonk-Nano-95B-A7B-Preview/Mixed
MODEL_PREFETCH=2 python3 -B -m tools.measurement.mapped_compare "$model" "$binary" "$package/model" \
  'The largest ocean on Earth is' 'Il capoluogo della Toscana è' 'def square(x):
    return' '3 + 5 =' 'A precedes B. B precedes'
```
