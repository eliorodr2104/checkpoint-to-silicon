#!/bin/sh
# Runtime feature coverage: each runtime feature on one dense (tiny-qwen3), one MoE
# (tiny-qwen3moe) and one looped (tiny-inkling2) build, lowered at fixed widths and linked without tune. A feature that
# applies must leave a trace (an info field, a changed score, a METRICS count, a profile line); one that does not apply
# must say so on stderr or refuse. Fails at the first silent one. `make features`; under a minute on an M4.
set -e
dense=${1:-data/models/tiny-qwen3} moe=${2:-data/models/tiny-qwen3moe} looped=${3:-data/models/tiny-inkling2}
for m in "$dense" "$moe" "$looped"; do
    python3 tests/with_model.py --check "$m" || { status=$?; [ "$status" = 77 ] && exit 0; exit "$status"; }
done
dir=$(mktemp -d build/features.XXXXXX)
inkling=
trap 'rm -rf "$dir" $inkling' EXIT
export MODEL_THREADS=${MODEL_THREADS:-4} MODELC_THREADS=${MODELC_THREADS:-4}
fail() { echo "features: $*"; exit 1; }
python3 -B tests/check_lower_cache.py build/modelc "$looped" tests/fixtures/tiny-inkling2-projection.json || fail "cache-only lowering"

# Builds: dense and MoE through lower + link (the stage path, no tune); the looped model through test_inkling_native
# to reuse its synthetic rows, repeating prompt and linked binary.
# Dynamic YaRN from position 256 (the 300-token rows cross it), so every feature below also runs past the crossing.
mkdir "$dir/dense" "$dir/moe"
yarn='{"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 256}'
MODELC_ROPE_SCALING="$yarn" build/modelc lower "$dense" tests/fixtures/tiny-qwen2-bits.json -o "$dir/dense" > "$dir/dense/log" 2>&1 || { cat "$dir/dense/log"; fail "lower $dense"; }
MODELC_ROPE_SCALING="$yarn" MODELC_MOE_ROWS=2 build/modelc lower "$moe" tests/fixtures/tiny-qwen3moe-bits.json -o "$dir/moe" --languages en,it \
    > "$dir/moe/log" 2>&1 || { cat "$dir/moe/log"; fail "lower $moe"; }
for k in dense moe; do
    build/modelc link "$dir/$k/schedule.h" "$dir/$k/weights.bin" "$dir/$k/bin" > "$dir/$k/log" 2>&1 \
        || { cat "$dir/$k/log"; fail "link $k"; }
done
inkling=$(MODELC_KEEP=1 build/test_inkling_native "$looped" 2> /dev/null | sed -n 's/.*binary kept in //p')
[ -x "$inkling/bin" ] || fail "test_inkling_native kept no binary"
python3 -I tests/check_kv_tune.py "$inkling/bin" || fail "looped KV tuning prefix reuse"
mkdir "$dir/looped" && cp "$inkling/ids" "$dir/looped/rows" && cp "$inkling/prompt" "$dir/looped/repeat" && cp "$inkling/prompt" "$dir/looped/long"
ln -s "$PWD/$inkling/bin" "$dir/looped/bin" && ln -s "$PWD/$inkling/bin.experts" "$dir/looped/bin.experts"

# Prompts for the decoder builds: 300 tokens (KIVI groups from 128 on), and 40 tokens three times (drafts).
long=300 i=0
while [ $i -lt 300 ]; do long="$long $((1000 + i * 17 % 5000))"; i=$((i + 1)); done
repeat=120 i=0
while [ $i -lt 120 ]; do repeat="$repeat $((2000 + i % 40 * 7))"; i=$((i + 1)); done
for k in dense moe; do echo "$long" > "$dir/$k/rows"; echo "$repeat" > "$dir/$k/repeat"; done

info() { "$dir/$1/bin" info | sed -n "s/.*\"$2\":\([^,}]*\).*/\1/p"; }
metric() { grep METRICS | sed -n "s/.*\"$1\":\([0-9.]*\).*/\1/p" | tail -1; }
score() { "$dir/$1/bin" score < "$dir/$1/rows" 2> "$dir/$1/err" | tail -1; }
# The KV formats' rows: past one KIVI group of 128 positions (the looped rows are 47 tokens: its repeating prompt).
score_kv() { "$dir/$1/bin" score < "$dir/$1/$([ -f "$dir/$1/long" ] && echo long || echo rows)" 2> "$dir/$1/err" | tail -1; }

for k in dense moe looped; do
    b="$dir/$k/bin"
    sme=$(info "$k" sme)
    case "$sme" in true|false) ;; *) fail "$k: info has no SME capability";; esac
    formats=$(info $k kv_formats)
    [ -n "$formats" ] || fail "$k: info has no kv_formats (the attention's KV capability)"
    # KV formats: every one the attention declares changes the decode path's score (codes from position 16); one it
    # does not declare is refused on stderr and runs in FP16.
    base=$(MODEL_SCORE_STEP=1 score_kv $k)
    for f in 1 3 4 5; do
        got=$(MODEL_KV=$f MODEL_KIVI_FROM=16 MODEL_SCORE_STEP=1 score_kv $k)
        if [ $((formats >> f & 1)) = 1 ]; then
            [ "$got" != "$base" ] || fail "$k: MODEL_KV=$f left the score unchanged (format declared, not applied)"
        else
            grep -q "MODEL_KV=$f: this model's attention keeps only" "$dir/$k/err" || fail "$k: MODEL_KV=$f silently ignored"
            [ "$got" = "$base" ] || fail "$k: refused MODEL_KV=$f changed the score"
        fi
    done
    # KIVI by default where the attention keeps it and the target has SME, also without tune.
    kv=$(info $k kv)
    if [ "$sme" = true ] && [ $((formats >> 4 & 1)) = 1 ]; then [ "$kv" = 4 ] || fail "$k: KV_FORMAT $kv, not the KIVI default"
    else [ "$kv" = 0 ] || fail "$k: KV_FORMAT $kv outside its formats"; fi
    # SME prefill changes the arithmetic (int8 SMOPA against NEON's USDOT) and its profile names its stages.
    if [ "$sme" = true ]; then
        [ "$(MODEL_PREFILL=cpu score $k)" != "$(MODEL_PREFILL=neon score $k)" ] || fail "$k: SME prefill not taken"
        MODEL_PREFILL=cpu MODEL_PROFILE=1 "$b" generate 1 < "$dir/$k/rows" > /dev/null 2> "$dir/$k/err"
        grep -q "profile: SME prefill" "$dir/$k/err" || fail "$k: no SME prefill profile"
    fi
    # The decode profiler.
    MODEL_PROFILE=1 "$b" generate 3 < "$dir/$k/rows" > /dev/null 2> "$dir/$k/err"
    grep -q "^profile: .* decoded tokens" "$dir/$k/err" || fail "$k: MODEL_PROFILE printed no decode profile"
    # The kernel profiler: per-class decode and prefill lines, and the same greedy tokens as without it.
    "$b" generate 3 < "$dir/$k/rows" 2> /dev/null | grep '^TOKEN ' > "$dir/$k/plain"
    for v in kernels detail; do
        MODEL_PROFILE=$v "$b" generate 3 < "$dir/$k/rows" > "$dir/$k/profiled" 2> "$dir/$k/err"
        [ "$(grep '^TOKEN ' "$dir/$k/profiled")" = "$(cat "$dir/$k/plain")" ] || fail "$k: MODEL_PROFILE=$v changed the tokens"
        for line in "kernel name=" "kernel-total mb=" "kernel-outside ssd_wait_us=" "prefill-total tokens=" "prefill-kernel name=" \
                    "prefill-outside name=kernels " "prefill-outside name=ssd_wait " "prefill-outside name=serial "; do
            grep -q "^profile: $line" "$dir/$k/err" || fail "$k: MODEL_PROFILE=$v printed no '$line' line"
        done
        # Every weight byte of a decoded token lands in a named class: "other" may hold under 3% of the bytes.
        awk '/^profile: kernel name=other /{split($5,a,"="); o+=a[2]} /^profile: kernel-total /{split($3,b,"="); t=b[2]} \
             END{exit !(t > 0 && o <= 0.03 * t)}' "$dir/$k/err" 2> /dev/null \
            || fail "$k: MODEL_PROFILE=$v: the other class holds over 3% of the weight bytes"
    done
    # Drafts: same greedy tokens as without them, and accepted on a repeating prompt after one of the prefill paths
    # (a random model repeats its prompt by chance; which path's greedy tokens do depends on the model).
    accepted=0
    for p in neon cpu; do
        for n in 24 40; do
            MODEL_PREFILL=$p "$b" generate $n < "$dir/$k/repeat" > "$dir/$k/drafted"
            MODEL_PREFILL=$p MODEL_DRAFT=0 "$b" generate $n < "$dir/$k/repeat" > "$dir/$k/plain"
            [ "$(grep TOKEN "$dir/$k/drafted")" = "$(grep TOKEN "$dir/$k/plain")" ] || fail "$k: drafts changed the greedy tokens"
            accepted=$((accepted + $(metric accepted_drafts < "$dir/$k/drafted")))
        done
    done
    [ $accepted -gt 0 ] || fail "$k: no draft accepted on a repeating prompt"
    # serve with the default backend and drafts: repeat a prompt and compare against cold requests.
    { echo "generate 2"; head -1 "$dir/$k/rows"; echo "generate 2"; head -1 "$dir/$k/rows"; } > "$dir/$k/requests"
    env -u MODEL_VERBOSE -u QWEN_VERBOSE "$b" serve < "$dir/$k/requests" > "$dir/$k/served" 2> "$dir/$k/err"
    MODEL_REUSE=0 "$b" serve < "$dir/$k/requests" > "$dir/$k/plain" 2> /dev/null
    [ "$(grep '^TOKEN ' "$dir/$k/served")" = "$(grep '^TOKEN ' "$dir/$k/plain")" ] || fail "$k: serve changed the greedy tokens"
    [ "$k" = looped ] || [ "$(metric reused_tokens < "$dir/$k/served")" -gt 0 ] || fail "$k: serve reused no prompt"
    if grep -q '^serve: prompt reuse within' "$dir/$k/err"; then fail "$k: prompt-reuse notice appeared without MODEL_VERBOSE"; fi
    memory_mib=64
    [ "$k" != moe ] || memory_mib=96  # the separate readout and reserved workspaces need more than 64 MiB
    MODEL_MEMORY=${memory_mib}M MODEL_PREFILL=neon MODEL_DRAFT=0 MODEL_VERBOSE=1 "$b" serve < "$dir/$k/requests" > "$dir/$k/memory" 2> "$dir/$k/err" \
        || { cat "$dir/$k/err" >&2; fail "$k: serve under MODEL_MEMORY"; }
    if [ "$k" = looped ]; then
        [ "$(grep -c '^serve: prompt reuse within' "$dir/$k/err")" = 1 ] || fail "$k: expected one verbose prompt-reuse notice"
        [ "$(metric reused_tokens < "$dir/$k/memory")" = "$(metric prompt_tokens < "$dir/$k/memory")" ] \
            || fail "$k: serve did not reuse the complete repeated prompt"
    fi
    budget=$((memory_mib * 1024 * 1024))
    [ "$(metric memory_budget_bytes < "$dir/$k/memory")" = "$budget" ] || fail "$k: wrong total memory budget"
    rss=$(metric rss_bytes < "$dir/$k/memory") compressed=$(metric compressed_bytes < "$dir/$k/memory")
    [ "$(metric memory_bytes < "$dir/$k/memory")" = "$((rss + compressed))" ] || fail "$k: wrong total memory metric"
    [ "$(metric peak_rss_bytes < "$dir/$k/memory")" -le $((budget * 102 / 100)) ] || fail "$k: peak RSS exceeds MODEL_MEMORY by over 2%"
    if MODEL_MEMORY=1M "$b" serve < "$dir/$k/requests" > /dev/null 2> "$dir/$k/err"; then fail "$k: accepted a budget below its core and workspace"; fi
    grep -q '^MODEL_MEMORY:' "$dir/$k/err" || fail "$k: low budget failed without a MODEL_MEMORY diagnostic"
    # bench answers with METRICS.
    "$b" bench 32 < "$dir/$k/rows" | grep -q '"prefill_ms"' || fail "$k: bench printed no METRICS"
    # Expert tiers: a 1-byte budget reads experts from the file; a model without experts says the setting is ignored.
    MODEL_BUDGET=1 "$b" generate 4 < "$dir/$k/rows" > "$dir/$k/out" 2> "$dir/$k/err"
    if [ "$(info $k expert_file_bytes)" != 0 ]; then
        [ "$(grep METRICS "$dir/$k/out" | sed -n 's/.*"misses":\([0-9]*\).*/\1/p' | head -1)" -gt 0 ] 2> /dev/null \
            || fail "$k: MODEL_BUDGET=1 read no expert"
    else
        grep -q "MODEL_BUDGET: this model has no experts" "$dir/$k/err" || fail "$k: MODEL_BUDGET silently ignored"
    fi
    # The GPU: either the binary has the path or it says which op lacks a Metal kernel.
    if [ "$(info $k gpu)" = false ]; then
        MODEL_PREFILL=gpu "$b" generate 1 < "$dir/$k/rows" > /dev/null 2> "$dir/$k/err"
        grep -q "no GPU path" "$dir/$k/err" || fail "$k: no GPU path and no word of it"
    fi
    # Dynamic YaRN changes a row past its crossing (MODEL_YARN=0: plain RoPE); a model without RoPE says so.
    sed 's/^300 /300 40 /' "$dir/$k/rows" > "$dir/$k/spans"
    if [ "$(info $k yarn_original)" != 0 ]; then
        [ "$(score $k)" != "$(MODEL_YARN=0 score $k)" ] || fail "$k: YaRN left a row past its crossing unchanged"
        MODEL_SCORE_STEP=1 MODEL_KIVI_FROM=16 MODEL_SCORE_VARIANTS=dense,kv4,kv5,yarn0 "$b" score < "$dir/$k/spans" \
            > "$dir/$k/out" || fail "$k: score variants failed"
        [ "$(grep -c '^SCORE' "$dir/$k/out")" = 4 ] && [ "$(cut -d' ' -f3 "$dir/$k/out" | sort -u | wc -l)" -ge 3 ] \
            || fail "$k: score variants did not score every variant differently"
    else
        MODEL_YARN=1 score $k > /dev/null
        grep -q "MODEL_YARN: this model has no dynamic YaRN" "$dir/$k/err" || fail "$k: MODEL_YARN silently ignored"
        ! MODEL_SCORE_VARIANTS=dense "$b" score < "$dir/$k/spans" > /dev/null 2> "$dir/$k/err" \
            && grep -q "MODEL_SCORE_VARIANTS: this model" "$dir/$k/err" || fail "$k: score variants not refused"
    fi
    echo "features: $k ok (kv_formats $formats, KV_FORMAT $kv, gpu $(info $k gpu), yarn from $(info $k yarn_original))"
done

# Reconstruction applies only to dense decoder layers.
! build/modelc lower "$moe" tests/fixtures/tiny-qwen3moe-bits.json -o "$dir/moe" --reconstruct on 2> "$dir/err" > /dev/null
grep -q "reconstruct: dense decoder layers only" "$dir/err" || fail "--reconstruct on a MoE model not refused"
# The pruned MoE keeps the chat delimiters and accepts a dropped padding ID as input using its separate embedding.
[ "$(info moe readout_rows)" -lt "$(info moe vocab_size)" ] || fail "--languages did not shrink the MoE readout"
printf '2 151935 151645\n' | "$dir/moe/bin" score | grep -q '^SCORE .* 0 dropped$' || fail "--languages dropped a chat delimiter"
printf '2 151644 151935\n' | "$dir/moe/bin" score | grep -q '^SCORE .* 1 dropped$' || fail "--languages kept a padding token in the readout"
echo "features: ok (dense, MoE, looped: KV formats, KIVI default, SME, profiler, drafts, serve reuse, bench, expert tiers, GPU rule, YaRN, score variants, MoE vocabulary pruning)"
