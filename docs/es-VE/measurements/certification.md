# Certificar un modelo compilado

[English](../../en/measurements/certification.md) · [Italiano](../../it/measurements/certification.md) · [Español VE](../../es-VE/measurements/certification.md)

Usa un paquete confiable en el mismo volumen APFS de la prueba. Define `MODEL` como la carpeta del modelo, `CORPORA` como la de los corpus locales de la prueba final y `REFS` como la de referencias. Guarda el teacher en `gate/teacher-v1.bin` y la salida estándar original de `c2si gate-teacher` en `gate/teacher-v1.json`. No necesitas los pesos originales.

Compila las herramientas locales. Revisa las [versiones propuestas](../../../tools/certify/requirements-eval.txt) en un entorno separado de Python 3.11 antes de instalar. Falta validar compatibilidad y tamaño. Solo `prepare` descarga los datos públicos en una caché nueva y registra el hash de cada archivo guardado.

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

Ejecuta `keygen` una sola vez. Protege la clave Ed25519 sin contraseña en `C2SI_CERT_KEY_DIR` (por defecto `.certify-keys`, permisos 700). Para verificar localmente usa el archivo `allowed_signers` generado. Quien reciba el certificado debe conseguir `TRUSTED_SIGNERS` por un canal independiente. La firma autentica al firmante y los archivos indicados. No demuestra que se hayan ejecutado o aprobado las pruebas. Distribuye solo `public/`. Agrega `--model "$MODEL/model" --private "$OUT/private" --references "$REFS"` para verificar localmente. Después de una interrupción usa `resume` con las mismas entradas.

Standard estima 3,5–4,5 horas para el control numérico completo, GSM8K 100, IFEval 100, MMLU-Pro 140 en 14 áreas, rendimiento y energía. Quick deja pendiente el control y usa 12+12. Full agrega los tres conjuntos completos, ancho de banda y kernels. Usa `--tier quick|standard|full`, `--only numerical` o `--compare-prefill neon` para dos rondas ABBA en standard. El presupuesto inicial es de 8 GiB. El muestreo del grupo puede omitir picos breves por encima de 10 GiB. `--gpqa` y `--humaneval-plus` registran pruebas no disponibles. Nunca se ejecuta el código generado.

Códigos de salida 0 completo, 2 control numérico fallido, 3 parcial, 4 entradas inválidas, 5 parada de seguridad, 6 error de firma o verificación y 130 interrumpido. Se puede autenticar un resultado negativo. Las puntuaciones son fracciones con intervalos del 95%. Las diferencias requieren referencias compatibles. [Diseño y formatos](../../design/certification.md)
