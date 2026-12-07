#!/bin/sh
# Exercise the generated arithmetic and the generic fallback without a model.
set -eu
dir=$(mktemp -d build/emitted.XXXXXX)
trap 'rm -rf "$dir"' EXIT
cc() { xcrun clang -O3 -Wall -Wextra -Werror -Wno-unused-function -ffp-contract=off "$@"; }
cc -DEMIT_NORM tests/test_emit_norm.c -o "$dir/emit_norm"
cc -DEMIT_Q4 tests/test_emit_q4.c -o "$dir/emit_q4"
"$dir/emit_q4" > "$dir/forward.h"
MODELC_EMIT_RMS=1 "$dir/emit_norm" 128 half > "$dir/norm_half.generated.h"
{
    echo '#include "norm_half.generated.h"'
    cat tests/fixtures/runtime/forward.h
} > "$dir/fixture_forward.h"
sed 's/^#define MODEL_HIDDEN .*/#define MODEL_HIDDEN 2304/' tests/fixtures/runtime/schedule.h > "$dir/schedule.h"
echo '#define MODEL_EMITTED_Q4 1' >> "$dir/schedule.h"

for cpu in apple-m2 apple-m4; do
    emitted=0
    if [ "$cpu" = apple-m4 ]; then
        [ "$(sysctl -n hw.optional.arm.FEAT_SME2 2>/dev/null || echo 0)" = 1 ] || continue
        emitted=1
    fi
    for width in 64 2304; do
        MODELC_EMIT_RMS=1 "$dir/emit_norm" "$width" > "$dir/norm.generated.h"
        cc -mcpu="$cpu" -I"$dir" -Iruntime -DMODEL_WIDTH="$width" -DEXPECT_EMITTED_RMS="$emitted" \
            tests/test_emit_norm.c -o "$dir/norm"
        "$dir/norm"
    done
    cc -mcpu="$cpu" -I"$dir" -Iruntime -fblocks -Wl,-dead_strip -DTEST_EMIT_DENSE_NORM \
        -DEXPECT_EMITTED_RMS="$emitted" tests/test_emit_norm.c -o "$dir/norm_half"
    "$dir/norm_half"
    cc -mcpu="$cpu" -I"$dir" -Iruntime -fblocks -Wl,-dead_strip -DEXPECT_EMITTED_Q4="$emitted" \
        tests/test_emit_q4.c -o "$dir/q4"
    "$dir/q4"
done

cc -DEMIT_NEON_TEST tests/test_neon_dispatch.c -o "$dir/emit_neon"
"$dir/emit_neon" > "$dir/neon.generated.h"
[ "$(cat "$dir/neon.generated.h")" = '#define MODEL_NEON_QUANT_TAGS 0x00080008u' ]
cc -mcpu=native -Itests/fixtures/runtime -fblocks -Wl,-dead_strip tests/test_neon_dispatch.c -o "$dir/neon_all"
cc -mcpu=native -Itests/fixtures/runtime -fblocks -Wl,-dead_strip -include "$dir/neon.generated.h" \
    tests/test_neon_dispatch.c -o "$dir/neon_planned"
"$dir/neon_all" > "$dir/neon_all.out"
"$dir/neon_planned" > "$dir/neon_planned.out"
cmp "$dir/neon_all.out" "$dir/neon_planned.out"
echo 'NEON dispatch: planned tags and affine/table fallbacks match the full dispatcher'
