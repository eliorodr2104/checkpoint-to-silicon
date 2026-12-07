#!/bin/sh
# Lowers and links the tiny Qwen2 checkpoint (tools/make_tiny.py) with fixed widths and runs every prefill path once:
# the runtime's GPU, SME and split code is only compiled inside a real link, which the C tests never do.
set -e
dir=$(mktemp -d build/link.XXXXXX)
trap 'rm -rf "$dir"' EXIT
mkdir "$dir/en"  # the same widths with the vocabulary pruned to English (--languages en), lowered alongside
build/modelc lower "$1" tests/fixtures/tiny-qwen2-bits.json -o "$dir/en" --languages en > "$dir/en/log" 2>&1 || { cat "$dir/en/log"; exit 1; }
build/modelc lower "$1" tests/fixtures/tiny-qwen2-bits.json -o "$dir" > "$dir/log" 2>&1 || { cat "$dir/log"; exit 1; }
build/modelc link "$dir/schedule.h" "$dir/weights.bin" "$dir/bin" > "$dir/log" 2>&1 || { cat "$dir/log"; exit 1; }
build/modelc link "$dir/en/schedule.h" "$dir/en/weights.bin" "$dir/en/bin" > "$dir/log" 2>&1 || { cat "$dir/log"; exit 1; }
python3 -I tests/check_verify.py "$dir/bin"
ids=64
i=0
while [ $i -lt 64 ]; do ids="$ids $((1000 + i * 37))"; i=$((i + 1)); done
for path in neon cpu gpu split; do
    echo "$ids" | MODEL_PREFILL=$path MODEL_SPLIT_TOKENS=1 "$dir/bin" generate 4 > /dev/null 2> "$dir/log" \
        || { echo "link: MODEL_PREFILL=$path failed"; cat "$dir/log"; exit 1; }
done
echo "$ids" | "$dir/bin" score | grep -q '^SCORE' || { echo "link: score failed"; exit 1; }
# KIVI keys (MODEL_KV=4) and compact (5) keep the GPU: a 300-token prompt with codes read from 128 positions on, filled
# (4) or packed from the transient FP16 copy (5) after the GPU's keys (gpu, split) before decode reads them.
long=300
i=0
while [ $i -lt 300 ]; do long="$long $((1000 + i * 17))"; i=$((i + 1)); done
for kv in 4 5; do
    for p in neon cpu gpu split; do
        echo "$long" | MODEL_KV=$kv MODEL_KIVI_FROM=128 MODEL_PREFILL=$p MODEL_SPLIT_TOKENS=1 "$dir/bin" generate 4 > /dev/null 2> "$dir/log" \
            || { echo "link: MODEL_KV=$kv MODEL_PREFILL=$p failed"; cat "$dir/log"; exit 1; }
        ! grep -q "no GPU path" "$dir/log" || { echo "link: MODEL_KV=$kv lost the GPU"; exit 1; }
    done
done
# Compact on the GPU: its pass reads a transient FP16 copy that starts empty, so a GPU score equals FP16's.
[ "$(echo "$long" | MODEL_KV=5 MODEL_PREFILL=gpu "$dir/bin" score)" = "$(echo "$long" | MODEL_PREFILL=gpu "$dir/bin" score)" ] \
    || { echo "link: MODEL_KV=5 GPU score differs from FP16's"; exit 1; }
# Pruned: every kept token's logit equals the full binary's bit for bit (embedding rows and readout ids remapped), the
# dropped ones are -inf.
echo "$ids" | "$dir/bin" logits 60 > "$dir/full.logits"
echo "$ids" | "$dir/en/bin" logits 60 > "$dir/en.logits"
for v in full en; do od -An -v -t x4 "$dir/$v.logits" | tr -s ' ' '\n' | grep . > "$dir/$v.words"; done
paste "$dir/full.words" "$dir/en.words" |
    awk '$2 == "ff800000" { dropped++; next } $1 != $2 { bad++ } END { exit !(NR == 5 * 151936 && dropped > 0 && !bad) }' \
    || { echo "link: pruned logits differ from the full binary's"; exit 1; }
# One of the ids, 2184 (Cyrillic "р"), is not English: scored as dropped.
echo "$ids" | "$dir/en/bin" score | grep -q '^SCORE .* 1 dropped$' || { echo "link: pruned score failed"; exit 1; }
echo "link: ok (lowered, linked, prefill neon/cpu/gpu/split, KIVI keys, compact KV, score, pruned vocabulary)"
