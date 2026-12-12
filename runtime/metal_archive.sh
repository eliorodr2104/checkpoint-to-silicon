#!/bin/sh
# Keep the portable AIR and the native pipelines in the same embedded Metal library.
set -eu
export LC_ALL=C
input=$1 output=$2 arch=$3 math=${5:-precise}
case "$arch" in ''|*[!A-Za-z0-9_]*) exit 1 ;; esac
case "$math" in precise|fast) ;; *) exit 1 ;; esac
metal=${4:-${MODELC_METAL:-}}
if [ -z "$metal" ]; then metal=$(xcrun --find metal); fi
case "$metal" in
    /*) ;;
    *) printf '%s\n' 'metal_archive: expected an absolute Metal compiler path' >&2; exit 1 ;;
esac
tools=$(dirname "$metal")
sdk=$(xcrun --sdk macosx --show-sdk-version)
temp=$(mktemp -d "$(dirname "$output")/.metal-archive.XXXXXX")
trap 'rm -rf "$temp"' EXIT

# These modelc libraries export only compute kernels; metal-nm returns their Metal host names.
"$tools/metal-nm" "$input" > "$temp/symbols"
awk '$2 == "T" { print $3 }' "$temp/symbols" > "$temp/names"
sort -u "$temp/names" > "$temp/ordered"
awk -v arch="$arch" -v math="$math" '{print arch, math, $1}' "$temp/ordered" > "$temp/manifest"
awk 'BEGIN { print "{\"pipelines\":{\"compute_pipelines\":[" }
     {
         if ($1 !~ /^[A-Za-z_][A-Za-z0-9_]*$/) exit 1
         printf "%s{\"compute_function\":\"%s\"}", count++ ? "," : "", $1
     }
     END { print "]}}"; if (!count) exit 1 }' "$temp/ordered" > "$temp/kernels.mtlp-json"
"$tools/metal-tt" -arch "$arch" -target "air64-apple-macos$sdk" "$input" "$temp/kernels.mtlp-json" -o "$temp/native.metallib"
"$tools/metal-lipo" -create "$input" "$temp/native.metallib" -output "$temp/universal.metallib"
mv -f "$temp/universal.metallib" "$output"
mv -f "$temp/manifest" "$output.manifest"
