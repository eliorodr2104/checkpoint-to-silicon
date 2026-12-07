# Cómo afecta el límite de RAM a Inkling

[English](../../measurements/inkling-runtime.md) · [Italiano](../../it/measurements/inkling-runtime.md)

El ejecutable del M4 corresponde a la revisión `be21cb8`. Cada solicitud arranca en un proceso nuevo con los mismos pesos y tokens, cuatro hilos de CPU, prefill NEON y caché KV en FP16. Se desactivaron la generación especulativa, la omisión de expertos y la reutilización del prefijo. La tabla muestra la mediana de cuatro observaciones por condición. El sistema operativo administra la caché de archivos como de costumbre.

| Límite del runtime | Prefill, tok/s | Decode, tok/s | GB de expertos solicitados, prefill / decode | Espera del hilo principal, prefill / decode |
|---:|---:|---:|---:|---:|
| 4 GiB | 11,01 | 5,19 | 4,279 / 10,053 | 1.137 / 2.296 ms |
| 6 GiB | 15,32 | 8,96 | 2,937 / 5,024 | 722 / 1.018 ms |
| 8 GiB | 17,96 | 15,02 | 2,393 / 2,009 | 553 / 322 ms |

Cada solicitud procesa 16 tokens de entrada y 16 pasos con una continuación fija. Con 4 GiB, cerca de 2,30 de los 3,08 segundos de decodificación se fueron en esperar los pesos de los expertos. Con 8 GiB, la espera bajó a 0,32 de 1,07 segundos. Los datos de 4 GiB provienen de otra sesión. El orden de ejecución y la carga del equipo están mejor controlados al comparar 6 con 8 GiB.

En otra prueba de generación greedy, una entrada de 29 tokens en italiano produjo 32 tokens, incluido el primero que sale del prefill. Con 6 GiB se obtuvieron 17,44 tok/s en prefill y 10,89 en decode. Con 8 GiB se obtuvieron 22,03 y 16,15 tok/s. Durante los 31 pasos de decodificación se solicitaron 7,301 y 3,088 GB de expertos, respectivamente. Son bytes lógicos pedidos al archivo. Medir las lecturas físicas de la memoria NAND requiere otra instrumentación. [Protocolo y pruebas anteriores](../../measurements/evidence.md#retained-inkling-runtime-comparisons)

## De la selección del experto a la espera

1. El enrutador elige un experto. Si sus pesos siguen en la zona residente o en una ranura lista, el cálculo los puede usar de inmediato. Al regresar a una capa compartida, el bucle puede solicitar un experto que otra visita ya desplazó.
2. Cuando falta el experto, `_read_slot` llama a `_dispatch_async` en `0x100072900`. El trabajo en la cola llama a `_pread` en `0x10007294c` para leer el intervalo comprimido. Para un experto ternario, la expansión también debe terminar antes de declarar lista la ranura.
3. Si llega el cálculo y los pesos aún no están listos, `_expert_wait` puede suspenderse en `_os_sync_wait_on_address`, en `0x100006a7c`. Anticipar una lectura puede solaparla con el cálculo. Una predicción equivocada consume bytes y puede desplazar datos útiles. Por eso se comparan las esperas, los bytes y los tokens con pesos idénticos. [RUN-EXPERT-LOCALITY](../../roadmap/runtime.md#run-expert-locality)

## Qué hay dentro del ejecutable

La sección `__text` ocupa 524.280 bytes. Los pesos incorporados ocupan 947.775.744 bytes y el archivo de expertos, 9.951.903.744. Los 242.030.600 bytes virtuales de `__bss` describen espacio de direcciones. El consumo residente se mide en el proceso durante la solicitud.

| Símbolo | Bytes hasta el símbolo siguiente | Función |
|---|---:|---|
| `_quant_rows_at` | 120.472 | Escoge variantes afines por ancho, bloque y entradas residuales. Contiene 10.416 instrucciones USDOT en el código estático. |
| `_fused_unit` | 53.936 | Ejecuta las proyecciones fusionadas que corresponden a una unidad del grupo de trabajo. |
| `_sme_dequant` | 48.996 | Prepara operandos SME a partir de los formatos comprimidos. |
| `_table_rows` | 48.856 | Calcula las proyecciones que usan tablas. |
| `_block_run` | 43.300 | Ejecuta la secuencia de operaciones emitida para el bloque. |

Los tamaños incluyen la alineación entre símbolos. El recuento estático permite estudiar el tamaño del código. Atribuir ciclos o fallos de caché requiere contadores durante la ejecución. En la prueba NEON, emitir solo los anchos necesarios redujo el código de 154.984 a 57.396 bytes. Los 540.672 bytes de salida coincidieron. El ensayo A/B en el modelo debe aislar este efecto de las lecturas de expertos y de la distribución del trabajo. [CMP-KERNEL-IR](../../roadmap/compiler.md#cmp-kernel-ir) · [MODEL-ABLATION](../../roadmap/models.md#model-ablation)

## Cómo reproducir la inspección

Para el binario conservado, `xcrun llvm-objdump --section-headers "$bin"` muestra las secciones, `nm -n "$bin"` ordena los símbolos y `xcrun otool -tvV "$bin"` muestra las llamadas arm64. En el directorio local `data/builds/inkling-4g/qualification-runtime/` están `q4.json`, `memory-6g-8g.json` y `memory-6g-8g-generation.json`. Los primeros dígitos del SHA-256 son `7675152e50e6af40` para el ejecutable y `632a561fce5cf339` para el archivo de expertos. [Herramienta de comparación](../../../tools/bench_ablation.py)
