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

## Validación del runtime con los mismos pesos y entradas reservadas

La campaña en M4 usó un ejecutable recién enlazado con el runtime `8c5d1ac` y los mismos pesos del núcleo y de los expertos de la compilación original de 10,91 GB. Los ejecutables tienen huellas SHA-256 distintas. La prueba completa de calidad corresponde al original. El nuevo reprodujo una fila archivada de cada dominio en cada modalidad, con variación reportada de cero en NLL, KL y concordancia top-1. Son 2.555 predicciones en prefill y 2.555 en decode paso a paso. El JSON conserva ambas huellas, los encabezados retenidos y los puntajes archivados. [Prueba completa de calidad](../../measurements/evidence.md#full-held-out-inkling-gate) · [Mediciones por bloque y evidencia](../../measurements/inkling-native-qualification.json)

### ¿Qué cambia al anticipar la lectura de dos expertos en vez de ocho?

Las pruebas cortas procesan 64 tokens de prompt y una continuación fija de 16 tokens. Las entradas de Wiki, código y razonamiento salen de la primera mitad de los corpus de validación, lejos de las filas que se usaron al final para medir sensibilidad. Cada celda tiene un bloque ABBA con dos procesos nuevos cronometrados por variante y pruebas separadas de paridad de logits antes y después. Se desactivaron la reutilización del prefijo y el enrutamiento aproximado. Cada cifra es la mediana de la variante. Se cuentan los bytes lógicos solicitados al archivo de expertos y el tiempo que el hilo principal esperó por esas lecturas. El tráfico físico del SSD se mide con contadores aparte.

| Límite de RAM | Entrada de validación | Decode tok/s | Lecturas de expertos solicitadas, GB | Espera de expertos, s |
|---:|---|---:|---:|---:|
| 4 GiB | Wiki | 5,59 → 6,12 | 9,15 → 6,85 | 2,09 → 1,86 |
| 4 GiB | Código | 5,64 → 6,15 | 9,01 → 6,82 | 2,06 → 1,85 |
| 4 GiB | Razonamiento | 5,26 → 5,89 | 9,47 → 7,15 | 2,27 → 1,96 |
| 6 GiB | Wiki | 9,64 → 10,06 | 4,39 → 3,22 | 0,91 → 0,85 |
| 6 GiB | Código | 9,57 → 10,11 | 4,43 → 3,17 | 0,92 → 0,82 |
| 6 GiB | Razonamiento | 9,55 → 10,07 | 4,73 → 3,37 | 0,92 → 0,85 |
| 8 GiB | Wiki | 15,69 → 15,93 | 1,55 → 1,09 | 0,28 → 0,27 |
| 8 GiB | Código | 14,46 → 14,96 | 2,00 → 1,34 | 0,35 → 0,32 |
| 8 GiB | Razonamiento | 15,06 → 15,97 | 1,68 → 1,15 | 0,25 → 0,26 |

Bajar la profundidad redujo entre 24 y 33 % las lecturas lógicas de decode en las nueve celdas. Los presupuestos efectivos para expertos se mantuvieron en 2,60, 4,60 y 6,60 GiB con límites totales de 4, 6 y 8 GiB. Reducir las lecturas y aumentar el presupuesto de expertos son intervenciones distintas. En Wiki, con profundidad ocho, subir el límite de 4 a 8 GiB redujo de 9,15 a 1,55 GB las lecturas y de 131 a 17 ms por token la espera del hilo principal durante los mismos 16 pasos. En razonamiento a 8 GiB, la profundidad dos redujo las lecturas, mientras la espera subió de 0,25 a 0,26 s por solicitud.

Otra prueba mantuvo 128 ranuras configuradas. En código a 8 GiB, la profundidad dos bajó las lecturas de 5,60 a 4,36 GB, mientras la espera aumentó de 1,08 a 1,21 s y el decode bajó de 8,41 a 8,13 tok/s. En Wiki, con el mismo límite y profundidad dos, pasar de 128 a 256 ranuras configuradas cedió 0,51 GiB del prefijo residente y ganó 128 ranuras activas (120 → 248). El presupuesto de expertos siguió en 6,60 GiB. Las lecturas de decode pasaron de 1,60 a 1,50 GB.

La política adaptativa alternó entre profundidad normal y reducida en Wiki y código a 4 y 6 GiB. A 8 GiB, ambas solicitudes cronometradas de Wiki mantuvieron la profundidad reducida durante las 752 decisiones de cada solicitud. En los seis pares, la política recortó entre 12 y 28 % las lecturas lógicas de decode. No se activaron el estado deshabilitado ni la recuperación bajo presión. El predictor que usa el historial de enrutamiento acertó 201 de 286 predicciones por solicitud de código a 6 y 8 GiB. El decode pasó de 10,12 a 10,07 y de 14,58 a 14,76 tok/s, respectivamente. Las lecturas fueron de 3,17 a 3,20 GB y de 1,342 a 1,339 GB. [Localidad de expertos y política adaptativa](../../roadmap/runtime.md#run-expert-locality)

### ¿Por qué difieren las tasas de prefill de unos 20 y 89 tok/s?

Los 21,5–27,4 tok/s históricos a 1.024 tokens se midieron con pesos uniformes a 4 bits de 13,99 GB, un presupuesto de 6 GiB para expertos, otras compilaciones en paralelo y cerca de 4–4,6 GB de swap en uso. En la prueba actual cambian los pesos de varias precisiones, el prompt, el límite total, el backend y las condiciones del equipo. Con el nuevo ejecutable, 64 tokens de Wiki en NEON llegaron a 18,28 y 31,58 tok/s con límites totales de 4 y 8 GiB. A 8 GiB, la ejecución CPU con SME habilitable solicitó cerca de 8 MB de expertos por token de un prompt de 1.024 tokens. La de 64 tokens en NEON solicitó unos 76 MB. Un bloque más largo puede reutilizar la lectura de un experto para más filas. La comparación entre cargas no aísla el efecto del nuevo enlace. En la prueba larga actual el uso de swap se mantuvo cerca de 684 MiB durante las mediciones. [Mediciones históricas de modelos con expertos](../../measurements/evidence.md#routed-weights-and-trained-loops)

Con la misma entrada de 1.024 tokens a 8 GiB, la CPU con SME habilitable completó el prefill en 11,45 s (89,47 tok/s), y el híbrido con las compuertas de mensajes en Metal, en 13,19 s (77,63 tok/s). El híbrido envió 96 comandos por solicitud cronometrada y registró cerca de 1,04 s en el dispositivo. La mediana del tiempo de la solicitud completa, con un paso de decode, pasó de 11,71 a 13,50 s. Las huellas de control coincidieron. Se omitió la comparación de respaldo NEON/SME porque la híbrida se ejecutó correctamente. Reutilización del prefijo, costos de transferencia y el driver completo para GPU se validan aparte. [Hoja de ruta del prefill](../../roadmap/inkling.md#ink-prefill)

En una prueba posterior en CPU se usaron el mismo ejecutable, los mismos 1.024 tokens de Wiki y la misma caché KV en FP16. El prefill tomó 16,35 s con NEON forzado (62,64 tok/s) y 11,45 s con SME habilitado (89,42 tok/s). Las sumas de comprobación de los logits de la continuación fija difirieron. La prueba se detuvo antes del bloque cronometrado ABBA. Aún falta medir la mejora con salidas equivalentes. [Tiempos y sumas de comprobación](../../measurements/inkling-follow-up.json)

### ¿Qué mostraron los demás cambios con los pesos fijos?

El bloque ABBA de DSpark usó dos servidores nuevos por variante. Cada servidor procesó los mismos dos prompts independientes de Wiki y código. Cada turno generó 32 tokens sin reutilizar el prefijo. El archivo oficial BF16 a profundidad tres preservó todas las salidas greedy y logró 68 propuestas aceptadas de 168 en cada límite. El decode agregado bajó de 9,40 a 0,92 tok/s a 6 GiB y de 14,21 a 1,03 a 8 GiB. En los cuatro turnos con DSpark de cada límite, el contador de propuestas sumó unos 106 s y el del contexto, unos 4,5 s. La verificación del modelo principal registró por separado 26,20 s a 6 GiB y 13,32 s a 8 GiB. La prueba confirma paridad para estos turnos, con un costo considerable en velocidad. [Procedimiento nativo de DSpark](../../../tools/qualify_draft.py)

En el decode corto de Wiki, pasar de cuatro a diez trabajadores dio 9,68 → 10,13 tok/s a 6 GiB y 15,82 → 17,66 a 8 GiB. A 6 GiB, tanto el Q4 generado como la caché de las fuentes de mensajes cambiaron la tasa menos de 0,2 tok/s. El programa de bloques interpretado no estaba disponible en los encabezados retenidos. Se validaron 30 de 32 casos, sin divergencias de salida. El pico RSS muestreado del controlador y su proceso nativo fue de 7.742 MiB. Con un solo bloque cronometrado por comparación y sin medición de energía, quedan pendientes los percentiles de latencia, el consumo y la selección de los valores predeterminados. [Protocolo de comparación pareada](../../../tools/bench_ablation.py) · [Casos, contadores y motivos de las exclusiones](../../measurements/inkling-native-qualification.json)
