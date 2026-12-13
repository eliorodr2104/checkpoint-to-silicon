#!/bin/bash
# Standard-tier quality certificate (about 4 hours) of the compiled Qwen4-Mixed-16G on this Mac.
# Needs: build/certify-venv (uv venv --python 3.12 build/certify-venv; uv pip install -r tools/certify/requirements.lock),
# `tools/certify.sh prepare ...` done once, `tools/certify.sh keygen` done once, an idle Mac and nothing else using the model.
set -eu
cd "$(dirname "$0")/.."
export PATH="$PWD/build/certify-venv/bin:$PATH"
M=${C2SI_CERT_MODEL:-data/builds/Qwen4-Mixed-16G}
OUT=${1:-build/certificates/standard-$(date +%Y%m%d-%H%M)}
args=(--model "$M/model" --candidate-report "$M/model.json" --references build/certify-refs
      --corpora data/corpora --profile tools/certify/profiles/Qwen4-Mixed-16G.json --cache build/certify-data
      --tier standard --memory 8G --seed 1729)
[ -x build/energy ] || xcrun clang -O2 tools/energy.c -o build/energy -lIOReport -framework CoreFoundation
[ -x build/membw ] || xcrun clang -O2 -mcpu=native tools/membw.c -o build/membw -pthread
tools/certify.sh plan "${args[@]}" > /dev/null
tools/certify.sh run "${args[@]}" --out "$OUT"
tools/certify.sh verify --certificate "$OUT/public" --trusted-signers .certify-keys/allowed_signers --model "$M/model" --references build/certify-refs --private "$OUT/private"
echo "Certificate: $OUT/public"
