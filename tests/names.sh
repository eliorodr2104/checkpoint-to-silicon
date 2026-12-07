#!/bin/sh
# Composition rule: no model family is named in src/ or runtime/ outside
# src/frontend/recipes.c. A line citing a source with the marker "source:" is allowed. Report only, not yet in
# `make test`: prints the files that still name a family and their line counts; exits 1 while any does.
cd "$(dirname "$0")/.." || exit 2
grep -rniE 'qwen|llama|mistral|mixtral|inkling' src runtime | grep -v '^src/frontend/recipes\.c:' | grep -v 'source:' \
    | cut -d: -f1 | sort | uniq -c | sort -rn > "${TMPDIR:-/tmp}/names.$$"
lines=$(awk '{ n += $1 } END { print n + 0 }' "${TMPDIR:-/tmp}/names.$$")
files=$(wc -l < "${TMPDIR:-/tmp}/names.$$" | tr -d ' ')
cat "${TMPDIR:-/tmp}/names.$$"
rm -f "${TMPDIR:-/tmp}/names.$$"
echo "names: $lines lines in $files files name a model family outside src/frontend/recipes.c"
[ "$lines" -eq 0 ]
