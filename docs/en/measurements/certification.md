# Certifying a compiled model

[English](../../en/measurements/certification.md) · [Italiano](../../it/measurements/certification.md) · [Español VE](../../es-VE/measurements/certification.md)

Use a trusted compiled package on the same APFS volume as the run directory. Set `MODEL` to the package directory, `CORPORA` to the local final-test corpora and `REFS` to the reference directory. Keep the saved teacher in `gate/teacher-v1.bin` with the original stdout of `c2si gate-teacher` in `gate/teacher-v1.json`. The original weights are unnecessary.

Build the local tools below. Check the [proposed pins](../../../tools/certify/requirements-eval.txt) in a separate Python 3.11 environment before installing. Resolver compatibility and sizes are unverified. Only `prepare` fetches public data, into a new cache. It hashes all retained files.

```bash
make build/c2si
xcrun clang -O2 tools/energy.c -o build/energy -lIOReport -framework CoreFoundation
xcrun clang -O2 -mcpu=native tools/membw.c -o build/membw -pthread
```

```bash
C=tools/certify.sh
PROFILE=tools/certify/profiles/Qwen4-Mixed-16G.json
CACHE=build/certify-data
OUT=build/certificates/standard-01
"$C" keygen
"$C" doctor --profile "$PROFILE"
"$C" prepare --profile "$PROFILE" --cache "$CACHE"
args=(--model "$MODEL/model" --candidate-report "$MODEL/model.json"
      --references "$REFS" --corpora "$CORPORA" --cache "$CACHE"
      --profile "$PROFILE" --tier standard --memory 8G --seed 1729)
"$C" plan "${args[@]}"
"$C" run "${args[@]}" --out "$OUT"
"$C" resume --run "$OUT"
"$C" verify --certificate "$OUT/public" --trusted-signers "$TRUSTED_SIGNERS"
"$C" report --certificate "$OUT/public/certificate.json"
```

Run `keygen` once. The unencrypted Ed25519 key lives in `C2SI_CERT_KEY_DIR` (default `.certify-keys`, mode 700). Protect it. For local checks use the generated `allowed_signers`. Recipients must obtain `TRUSTED_SIGNERS` independently. The signature authenticates the issuer and listed bytes. It cannot prove that measurements happened or that quality passed. Distribute only `public/`. Add `--model "$MODEL/model" --private "$OUT/private" --references "$REFS"` for local verification. Use `resume` after interruption with unchanged inputs. A changed input needs a new run.

Standard estimates 3.5–4.5 hours for the full gate, GSM8K 100, IFEval 100, MMLU-Pro 140 across 14 subjects, performance and energy. Quick defers the gate and uses 12+12. Full adds complete public datasets, bandwidth and kernels. Use `--tier quick|standard|full`, `--only numerical` or `--compare-prefill neon` for two ABBA rounds on standard. The default model budget is 8 GiB. Sampling the group against 10 GiB cannot exclude brief overshoots. `--gpqa` and `--humaneval-plus` record unavailable tasks. Generated code is never executed.

Exit codes are 0 complete, 2 native gate failure, 3 partial, 4 invalid inputs, 5 safety stop, 6 signing or verification error and 130 interrupted. Verification can succeed for an authentic failure. Scores are fractions with 95% intervals. Only matching references support differences. [Design and evidence formats](../../design/certification.md)
