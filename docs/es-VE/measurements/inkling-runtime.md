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

Los tamaños incluyen la alineación entre símbolos. El recuento estático permite estudiar el tamaño del código. Atribuir ciclos o fallos de caché requiere contadores durante la ejecución. En la prueba NEON, emitir solo los anchos necesarios redujo el código de 154.984 a 57.396 bytes. Los 540.672 bytes de salida coincidieron. Para medir esta selección de anchos en Inkling hace falta volver a emitir la planificación y comparar ambos ejecutables con los mismos pesos. [CMP-KERNEL-IR](../../roadmap/compiler.md#cmp-kernel-ir) · [MODEL-ABLATION](../../roadmap/models.md#model-ablation)

Para medir por separado el despacho y la memoria temporal, genera un nuevo driver general con `MODELC_BLOCK_PROGRAM=1 MODELC_MEMORY_PLAN=1`. `info` muestra `block_program_available` y `workspace_plan_available`. `MODEL_BLOCK_PROGRAM=0` selecciona las llamadas directas y `1` el intérprete. Con `MODEL_REUSE_WORKSPACE=0` ambos usan el pool sin planificación. Con `1` usan los mismos espacios asignados por el compilador. Cambia un solo control por comparación ABBA y conserva los pesos, los identificadores de entrada y el límite de memoria. Las mediciones del binario conservado son anteriores a esta configuración. [MODEL-ABLATION](../../roadmap/models.md#model-ablation)

## Cómo reproducir la inspección

Para el binario conservado, `xcrun llvm-objdump --section-headers "$bin"` muestra las secciones, `nm -n "$bin"` ordena los símbolos y `xcrun otool -tvV "$bin"` muestra las llamadas arm64. En el directorio local `data/builds/inkling-4g/qualification-runtime/` están `q4.json`, `memory-6g-8g.json` y `memory-6g-8g-generation.json`. Los primeros dígitos del SHA-256 son `7675152e50e6af40` para el ejecutable y `632a561fce5cf339` para el archivo de expertos. [Herramienta de comparación](../../../tools/bench_ablation.py)

## Enlace en M4 con los mismos pesos

El runtime de la revisión `8b828e1` se enlazó en 13,83 segundos. El pico de RSS observado en el grupo fue de 1.947 MiB con un límite de compilación de 4 GiB. Ambos ejecutables contienen los mismos 947.775.744 bytes de pesos incorporados y comparten los 9.951.903.744 bytes de expertos. El nuevo ejecutable ocupa 955.950.496 bytes. La sección de código de máquina pasó de 524.280 a 530.764 bytes. La planificación conservada es anterior a la máscara de anchos NEON y a los planes con precisiones distintas por proyección.

Cada flecha compara el ejecutable conservado de la revisión `be21cb8` con el nuevo en el mismo bloque ABBA. Cada cifra es la mediana de dos solicitudes cronometradas por ejecutable, después de un calentamiento por configuración. Cada solicitud arranca en un proceso nuevo. El decode fijo sigue una continuación de 16 tokens después de una entrada de 16 tokens. La generación greedy parte de una entrada de 29 tokens en italiano y produce los mismos 32 tokens, incluido el primero que sale del prefill. El pico de RSS del grupo cubre la comparación A/B a ese límite. El JSON conserva las cuatro solicitudes cronometradas y las comprobaciones de paridad.

| Límite del runtime | Prefill fijo, tok/s | Decode fijo, tok/s | Prefill greedy, tok/s | Decode greedy, tok/s | Pico de RSS del grupo, MiB |
|---:|---:|---:|---:|---:|---:|
| 4 GiB | 10,96 → 11,05 | 5,16 → 5,15 | 12,95 → 13,01 | 6,15 → 6,00 | 3405 |
| 6 GiB | 15,27 → 15,31 | 8,99 → 8,96 | 17,27 → 17,27 | 10,70 → 10,56 | 5372 |
| 8 GiB | 17,83 → 17,87 | 14,04 → 13,84 | 22,04 → 22,14 | 16,10 → 16,18 | 7233 |

Con 4 GiB ambos ejecutables solicitaron unos 10,06 GB de expertos durante la continuación fija y pasaron unos 2,33 s esperándolos. Con 8 GiB solicitaron unos 2,01 GB. En el decode corto, las pequeñas diferencias entre los runtimes son comparables con la variación observada. La energía por solicitud incluye el arranque, el prefill y el decode. El contador de GPU abarca todo el sistema. Las mediciones de CPU, ANE y DRAM requieren un muestreo activo de PMGR. El ejecutable original pasó la evaluación independiente en los cinco dominios. La comparación del reenlace comprueba los logits en secuencias fijas y los tokens generados en modo greedy. [Evaluación con textos reservados](../../measurements/evidence.md#full-held-out-inkling-gate)

### ¿Cuánto influye la profundidad de prefetch con cada límite de RAM?

| Comparación con los mismos pesos | Prefill, tok/s | Decode, tok/s | GB solicitados para expertos durante el decode |
|---|---:|---:|---:|
| Decode fijo, 4 GiB, prefetch 8 → 2 | 10,64 → 10,96 | 5,11 → 5,30 | 10,06 → 7,57 |
| Greedy, 4 GiB, prefetch 8 → 2 | 12,89 → 12,89 | 6,35 → 6,90 | 14,90 → 10,96 |
| Decode fijo, 4 GiB, prefetch 0 → 2 | 10,49 → 10,87 | 5,46 → 5,65 | 7,50 → 7,57 |
| Decode fijo, 4 GiB, política adaptativa desactivada → activa con profundidad 2 | 10,92 → 10,96 | 5,71 → 5,55 | 7,57 → 7,57 |
| Prefill de 128 tokens, 6 GiB, epílogo SME en los hilos desactivado → activo | 35,49 → 35,37 | 10,08 → 10,13 | 2,03 → 2,02 |
| Prefill de 128 tokens, 4 GiB, runtime anterior → nuevo (NEON) | 28,51 → 28,55 | 5,45 → 5,47 | 4,71 → 4,71 |
| Greedy, 6 GiB, prefetch 8 → 2 | 15,81 → 17,25 | 10,65 → 11,36 | 7,31 → 5,03 |
| Greedy, 8 GiB, prefetch 8 → 2 | 21,93 → 22,06 | 16,14 → 16,45 | 3,09 → 1,90 |
| Greedy, 4 GiB, prefetch 0 → 2 | 13,05 → 12,17 | 6,81 → 7,03 | 10,87 → 10,96 |

La planificación conservada ajustó la residencia de los expertos con un presupuesto de 512 MiB. Sus valores se aplican por debajo de 768 MiB. Con 4 GiB totales, el runtime asignó 2,60 GiB a los expertos, fuera de ese intervalo. La profundidad predeterminada pasó a ser el top-k del enrutador, ocho. Reducirla cambia cuándo y cuántos intervalos comprimidos se leen. Los pesos y los expertos elegidos siguen siendo los mismos. En estas pruebas coincidieron tanto la suma de comprobación de los logits en la secuencia fija como los tokens generados. Con profundidad dos, la política adaptativa eligió el modo normal en las 752 decisiones por solicitud. Esta muestra deja pendiente el beneficio del cambio de modo. La variante SME ejecutó 3.597 lotes con softcap por solicitud y conservó la misma suma de comprobación. Su velocidad de prefill quedó dentro de la variación del control. Las dos pruebas mantienen el valor predeterminado general.

Con la entrada de 29 tokens, al pasar de ocho a dos expertos anticipados, la mediana de decode subió 8,6% con 4 GiB, 6,6% con 6 GiB y 2,0% con 8 GiB. Las lecturas lógicas de expertos bajaron con los tres límites. Con 4 GiB, el hilo principal esperó 3,03 s por los expertos durante el decode, frente a los 3,39 s anteriores. Cada comparación incluye dos solicitudes cronometradas por configuración con una sola entrada. Una conversación más larga puede activar otra secuencia de expertos.

La suma de comprobación de la secuencia fija se calculó en solicitudes de paridad separadas para excluir su costo de los tiempos. En la generación greedy también se guardó la huella de los tokens de cada solicitud cronometrada. El contador de energía PMGR no produjo muestras válidas en las 60 solicitudes cronometradas.

[Contadores por solicitud, energía, huellas de las salidas y controles de memoria](../../measurements/inkling-runtime-samples.json)
