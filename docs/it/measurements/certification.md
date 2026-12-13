# Certificare un modello compilato

[English](../../en/measurements/certification.md) · [Italiano](../../it/measurements/certification.md) · [Español VE](../../es-VE/measurements/certification.md)

Usa un pacchetto fidato sullo stesso volume APFS della prova. Imposta `MODEL` sulla cartella del modello, `CORPORA` sui corpora locali del test finale e `REFS` sulla cartella dei riferimenti. Conserva il teacher in `gate/teacher-v1.bin` e l’output standard originale di `c2si gate-teacher` in `gate/teacher-v1.json`. I pesi originali non servono.

Compila gli strumenti locali. Controlla le [versioni proposte](../../../tools/certify/requirements-eval.txt) in un ambiente Python 3.11 separato prima di installare. Compatibilità e dimensioni restano da verificare. Solo `prepare` scarica i dati pubblici in una nuova cache e registra l’hash di ogni file conservato.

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

Esegui `keygen` una sola volta. Proteggi la chiave Ed25519 senza passphrase in `C2SI_CERT_KEY_DIR` (predefinita `.certify-keys`, permessi 700). Per la verifica locale usa il file `allowed_signers` generato. Chi riceve il certificato deve ottenere `TRUSTED_SIGNERS` da un canale indipendente. La firma autentica il firmatario e i file elencati. Non dimostra che le prove siano state eseguite o superate. Distribuisci solo `public/`. Aggiungi `--model "$MODEL/model" --private "$OUT/private" --references "$REFS"` per i controlli locali. Dopo un’interruzione usa `resume` con gli stessi input.

La stima per standard è di 3,5–4,5 ore con gate completo, GSM8K 100, IFEval 100, MMLU-Pro 140 su 14 materie, prestazioni ed energia. Quick rinvia il gate e usa 12+12. Full aggiunge i tre dataset completi, banda e kernel. Usa `--tier quick|standard|full`, `--only numerical` o `--compare-prefill neon` per due cicli ABBA su standard. Il modello parte da 8 GiB. Il campionamento del gruppo non esclude picchi brevi oltre 10 GiB. `--gpqa` e `--humaneval-plus` indicano prove indisponibili. Il codice generato non viene mai eseguito.

Codici di uscita 0 completo, 2 gate negativo, 3 parziale, 4 input non validi, 5 arresto di sicurezza, 6 errore di firma o verifica, 130 interrotto. Si può autenticare anche un esito negativo. I punteggi sono frazioni con intervalli al 95%. Le differenze richiedono riferimenti compatibili. [Progetto e formati](../../design/certification.md)
