# Resultados medidos en Apple M4

[English](../../en/measurements/results.md) · [Italiano](../../it/measurements/results.md) · **Español VE**

Las pruebas usan un Apple M4 base con 16 GB de memoria unificada. Cada resultado identifica el checkpoint, la carga y la salida medida. Las compilaciones históricas y los modelos pequeños de prueba cubren partes distintas de la tesis. [Tesis](../thesis/README.md) · [Protocolo de medición](protocol.md) · [Registro de evidencia](../../measurements/evidence.md)

## ¿Puede el compilador comprimir y ejecutar dos modelos densos?

Las dos compilaciones históricas de Qwen2.5 buscaron reducir 70 % el tamaño frente a los pesos FP16. Ambas quedaron dentro del límite nativo de +5 % de perplejidad sobre los textos evaluados en inglés e italiano. El prefill usó entradas de 512 tokens. Los tiempos incluyen el trabajo del compilador en cada prueba. [Evidencia de modelos densos](../../measurements/evidence.md#dense-models) · [Flujo del compilador](../compiler/pipeline.md)

| Modelo | Pesos | ΔPPL nativa EN / IT | Prefill | Decode | Compilación |
|---|---:|---|---:|---:|---:|
| Qwen2.5-0.5B-Instruct | 296 MB | +3,26 % / +3,72 % | 2.691 tok/s | 259 tok/s | 24 min |
| Qwen2.5-1.5B-Instruct | 926 MB | +1,24 % / +2,85 % | 555 tok/s | 98 tok/s | 83 min |

Para el 0.5B, el candidato en C llegó a +3,28 % EN y +3,19 % IT. La brecha NLL reportada entre el ejecutable y C fue de 0,0052 nats/token. La concordancia con el candidato en C mide fidelidad de la implementación. La columna de perplejidad nativa mide degradación frente al checkpoint. Los tiempos cubren checkpoints distintos y corresponden a observaciones individuales.

## ¿Dónde cambia la ventaja entre CPU y GPU?

Una prueba aparte con el 0.5B residente y carga variable comparó q70 de 296 MB con Q4_K_M de Ollama de 397 MB. Con propuestas especulativas desactivadas, el decode de q70 en CPU llegó a 185–230 tok/s frente a unos 168–172 para Ollama GPU. El decode Metal de q70 llegó a 138 tok/s.

En otra carga de ocho prompts, el modo greedy con propuestas especulativas llegó a 280 tok/s. El rendimiento especulativo depende de la aceptación y la secuencia generada. [Comparación con el modelo residente](../../measurements/evidence.md#resident-prefill-and-ollama) · [Herramienta de comparación](../../../tools/bench_compare.py)

| Tokens del prompt | Prefill q70 SME, tok/s | Prefill q70 Metal, tok/s | Prefill Ollama GPU, tok/s | q70 SME / Metal / NEON, mJ/token de entrada |
|---:|---:|---:|---:|---|
| 128 | 2.312 | 2.026 | 2.125 | 2,6 / 3,1 / 12,2 |
| 512 | 2.617 | 2.862 | 3.104 | 2,7 / 4,5 / 15,2 |
| 1.024 | 2.510 | 2.953 | 3.204 | 3,0 / 4,9 / 18,2 |

SME lideró a 128 tokens. Ollama GPU lideró a 512 y 1.024. Las columnas de energía cubren el proceso y la GPU de q70. En esta campaña, la perplejidad nativa de q70 subió +4,13 % EN y +4,23 % IT. Falta medir la calidad de Ollama sobre los mismos tokens. [Contadores de energía](../hardware/memory-and-energy.md)

## ¿Cómo influyen los expertos residentes y los bucles aprendidos?

El Qwen3-30B-A3B de precisiones mixtas y 12,61 GB, antes del ajuste al equipo, logró 147–186 tok/s en prefill EN de 1.024 tokens y 29,0–29,7 tok/s en decode EN con continuación impuesta, con un presupuesto de 6 GiB para expertos. Los cinco paneles nativos de decode pasaron. El prefill de código llegó a +5,23 % de perplejidad, frente al límite de +5 %. La calificación requiere las dos modalidades. [Evidencia de modelos con expertos](../../measurements/evidence.md#routed-weights-and-trained-loops)

Otra prueba con Qwen3-30B-A3B uniforme a 4 bits (15,50 GB de expertos y 846,6 MB de ejecutable) varió el presupuesto de expertos en el orden 6/8/10/10/8/6 GiB, mientras la carga del sistema oscilaba entre 5 y 9,6. Con un prompt de 1.024 tokens y 256 tokens suministrados de continuación, el decode EN pasó de 20,1–20,2 tok/s a 6 GiB a 29,3–33,1 a 8 GiB.

A 10 GiB cayó a 10,6–13,4 con esa carga concurrente. Ese presupuesto dio 99,4 % de aciertos de expertos, con presión sobre las páginas mapeadas. El ejecutable y la KV se suman al presupuesto de expertos. [Memoria de expertos](../compiler/weights/experts.md) · [Contexto y caché](../runtime/context-and-cache.md)

Inkling 2 Mini hace 48 aplicaciones por token con 24 capas almacenadas. La compilación uniforme a 4 bits de 13,99 GB midió 21,5–27,4 tok/s en prefill a 1.024 tokens y 5,96 EN / 6,69 IT tok/s en decode greedy sin propuestas, con 6 GiB de expertos y carga concurrente. La brecha nativa/C de +0,0055 nats/token cubrió ocho filas EN/IT de 128 predicciones.

La compilación histórica a precisión mixta de 10,90 GB partió de 26 tokens de entrada y generó 127 en greedy, sin propuestas y con `MODEL_MEMORY=8`. Logró 14,5 tok/s, con 49,3 ms en fases de los trabajadores y 19,4 ms de trabajo serial por token.

Las mediciones de la compilación uniforme y de la histórica a precisión mixta usan distintos prompts, configuraciones de memoria y cargas. El ejecutable conservado de 10,91 GB tiene su propia evaluación sobre textos reservados. [Evaluación completa](../../measurements/evidence.md#full-held-out-inkling-gate) · [Contadores del perfil](../../../runtime/native.c)

## Compilación de Inkling real con tope de 4 GiB

Esta campaña usó cuatro trabajadores del compilador, un hilo BLAS, 12.800 tokens de calibración y un presupuesto de 10,9 mil millones de bytes para los pesos. La referencia usó el checkpoint publicado, decodificado a partir de sus formatos. Tomó 1 h 32 min 20 s para 320 filas de evaluación y 34 min 28 s para 90 filas de búsqueda.

Se reutilizó la tabla de sensibilidad. El monitor de RSS detuvo dos intentos cerca de 4.000 MiB. El primero conservó 20 de 24 capas calibradas y el segundo conservó las 24. [Evidencia con memoria limitada](../../measurements/evidence.md#compilation-with-constrained-memory) · [Criterios de reanudación](../../roadmap/compiler.md#cmp-memory)

La ejecución reanudada cargó las 24 capas en 162,74 s, evaluó las 90 filas del candidato en C en 26 min 44 s con un pico RSS de 1,80 GiB, hizo lowering en 31,91 s y el primer enlace en 10,3 s.

Los pesos principales y los expertos después del lowering sumaban 10.899.679.488 bytes. El ejecutable inicial con expertos ocupó 10.907.837.344 bytes. Los tiempos cubren las etapas de la reanudación. Los tamaños distinguen el presupuesto de pesos del total distribuible.

| Búsqueda, 9.198 predicciones por grupo | EN | IT | Código | Matemática | Razonamiento |
|---|---:|---:|---:|---:|---:|
| NLL del checkpoint, nats/token | 2,168016 | 2,383075 | 1,028545 | 1,051392 | 1,547802 |
| NLL del candidato en C, nats/token | 2,193731 | 2,422514 | 1,082381 | 1,065706 | 1,544760 |
| ΔPPL | +2,605 % | +4,023 % | +5,531 % | +1,442 % | −0,304 % |
| KL (primeros 16 de la referencia + masa restante), nats/token | 0,030510 | 0,044794 | 0,045970 | 0,016482 | 0,015006 |

El código pasa de +5 % en la búsqueda en C. La tabla cubre el candidato previo a la evaluación nativa. El registro nativo describe la concordancia con C y la cobertura del contraste con el checkpoint. [Evaluación nativa](../../roadmap/inkling.md#ink-gate)

En la búsqueda nativa, la perplejidad aumentó un 5,46% en código. La diferencia máxima entre el ejecutable y la evaluación en C fue de 0,0016 nat/token. En cinco filas reservadas, el mayor aumento entre dominios fue de 3,133% en prefill y 3,001% en decode. En una prueba de chat aparte con selección greedy y 3 GiB, el primer token llegó a los 2,659 s y los 31 siguientes se generaron a 4,64 tok/s. El modelo agotó los 32 tokens durante el razonamiento, antes de emitir una respuesta visible. [Resultados por dominio y condiciones de la prueba](../../measurements/evidence.md#native-scores-and-free-generation-under-the-memory-cap)

## ¿Cómo le fue al ejecutable de Inkling conservado con los textos reservados?

El ejecutable original de 10,91 GB pasó la evaluación en los cinco dominios y en ambos modos. El prefill evaluó 64 filas por dominio. El decode siguió los tokens del texto de referencia uno por uno sobre las mismas primeras 16 filas. Cada fila aporta 511 predicciones. Se hicieron 204.400 evaluaciones sobre 163.520 posiciones distintas. El pico de RSS observado en el grupo fue de 7,14 GiB con un límite de 8 GiB. Las mediciones del ejecutable reenlazado se presentan por separado. [Protocolo e identidad del ejecutable](../../measurements/evidence.md#full-held-out-inkling-gate)

| Cambio de perplejidad frente al checkpoint | EN | IT | Código | Matemática | Razonamiento |
|---|---:|---:|---:|---:|---:|
| Prefill | +1,432% | +3,916% | +4,285% | +0,620% | −0,319% |
| Decode | +0,552% | +3,796% | +4,600% | +0,849% | −0,577% |

El límite de +5% se aplica a las estimaciones puntuales. Los límites superiores unilaterales al 95% en código fueron +5,043% para prefill y +6,978% para decode. En las mismas primeras 16 filas de código, el prefill quedó en +4,383% y el decode en +4,600% frente al checkpoint. En esas filas, el decode tuvo 0,207% más perplejidad que el prefill. [Datos de cada fila](../../measurements/inkling-gate.json)

## ¿Qué ocurrió al probar Inkling con llama.cpp bajo un tope de 8 GiB?

En Apple M4, C2Si y llama.cpp con el GGUF Omko IQ2_XXS completaron una solicitud por CPU cada uno. Ambos recibieron los mismos 64 identificadores de entrada de Wikipedia y generaron 32 tokens en modo greedy. Los identificadores generados fueron distintos. El primer token llegó en 1,62 s y 5,23 s, respectivamente. Los otros 31 tardaron 1,74 s y 2,44 s. Al cargar llama.cpp por segunda vez, el RSS muestreado del árbol de procesos llegó a 8.206,9 MiB. El guardián detuvo el proceso y se omitió el prompt de código. La prueba quedó sin un bloque ABBA completo. Falta comparar la calidad de las dos cuantizaciones bajo el mismo protocolo. [Tiempos, memoria y energía](../../measurements/evidence.md#inkling-external-memory-stop)

## ¿Pudo Ollama procesar el mismo prompt de Inkling dentro del presupuesto de memoria?

En un Apple M4 con 16 GiB, Ollama 0.40.21 registró el GGUF Omko IQ2_XXS de 10,15 GB en un almacén aislado. Una solicitud real a `/api/generate` inició el proceso de inferencia. La prueba prevista usaba 64 tokens de entrada, 32 de salida y un contexto de 2.048 tokens. Los tres intentos se detuvieron durante el arranque, antes de devolver el primer token.

| Configuración en CPU | Resultado | Pico de RSS / memoria física del grupo |
|---|---|---:|
| Reorganización de pesos predeterminada | macOS detectó presión de memoria durante la carga. El motor había solicitado un búfer de 5.003 MiB para reorganizar los pesos. | 7,73 / 4,32 GiB |
| Reorganización desactivada, lote de 64 | Los tensores se cargaron. Al crear el contexto, la inicialización de Metal devolvió HTTP 500 incluso con cero capas en la GPU. | 7,46 / 0,37 GiB |
| Reorganización desactivada, lote de 64, GPU excluida y transferencia de KV desactivada | Durante el mapeo de los pesos, el grupo superó el umbral preventivo de RSS de 7,5 GiB. El límite externo era de 8 GiB. | 7,53 / 0,36 GiB |

No se observaron nuevas escrituras en swap. La presión volvió a su nivel normal y se cerraron todos los procesos de la prueba. El registro confirma que Ollama reconoce la arquitectura. Para comparar velocidad, energía y calidad hace falta completar una solicitud. En dos pruebas anteriores con las mismas entradas y 6 GiB, C2Si alcanzó 25,87 tok/s en prefill y 11,43 en decode con el texto de Wiki, y 21,61 y 7,97 con el de código. El cálculo del decode abarca los 31 pasos posteriores al primer token. [Mediciones de arranque y tiempos nativos](../../measurements/inkling-ollama-comparison.json)

## ¿Qué comprobaron las pruebas pequeñas?

- **Reutilización en el compilador.** Una prueba emparejada de tiny Inkling con objetivo de 3 MB, dos trabajadores, un hilo BLAS y referencia de evaluación ya en caché tomó 127,74 s en frío y 39,25 s en caliente. La evaluación y las pruebas de rendimiento corrieron en ambos casos. Coincidieron por SHA-256 el ejecutable final, los expertos y los archivos de lowering, con estadísticas de evaluación idénticas. La comparación cubre un modelo de prueba y condiciones de caché emparejadas. [Requisitos de las cachés](../../roadmap/compiler.md#cmp-cache)
- **Puntuación acotada y evaluación completa.** Una prueba integrada aparte de tiny duró 89,97 s con la referencia en caché. Otra con referencia recién calculada duró 108,05 s. Ambas usaron el mismo objetivo y límite de trabajadores, con pesos idénticos. La prueba integrada pasó los cinco paneles con 64 filas de prefill y 16 de decode por grupo, con brecha máxima nativa/C de 0,003369 nats/token. Los tiempos incluyen varias etapas y corresponden a un modelo de prueba. [Evidencia de pruebas pequeñas](../../measurements/evidence.md#small-fixtures-and-targeted-comparisons)
- **Offload parcial a GPU.** En tiny Inkling con cinco grupos de operaciones en GPU, las puntuaciones por fila coincidieron en formatos KV 0, 4 y 5 con un presupuesto de un byte para expertos. A 512 tokens las medianas emparejadas fueron 35,24 ms en CPU y 150,83 ms en híbrido. A 1.037 tokens fueron 70,45 y 297,41 ms. El tiempo total incluye el despacho al dispositivo y la sincronización. [Prueba híbrida](../../../tests/check_hybrid.py) · [Calificación del prefill](../../roadmap/inkling.md#ink-prefill)
- **Límite de la ventana deslizante.** Las filas nativas de tiny con 509–512 tokens se repitieron idénticas 20 veces con uno y cuatro hilos solicitados. Una prueba aparte de tiles de 252–255 posiciones concordó con el oráculo FP32 dentro de 2e−5. Las pruebas cubren el borde del anillo y los límites de la memoria de trabajo. [Prueba de regresión del anillo](../../../tests/test_sme_ring.c)

## ¿Dónde perdió una optimización?

Sustituir capas adyacentes de Qwen2.5-0.5B por pares compartidos elevó la perplejidad 81 % en inglés y 217 % en italiano después de dos millones de tokens de destilación. Las factorizaciones probadas también perdieron frente a la cuantización por matriz con igual cantidad de bytes. El checkpoint de la comparación se entrenó con capas independientes. El bucle aprendido de Inkling reutiliza pesos desde el modelo original. [Transformaciones de pesos](../../design/weight-transforms.md)

En el ANE del M4, un producto de matrices con 256 posiciones llegó a 11,8 TFLOP/s equivalentes con pesos int8 por canal. Los formatos probados con grupos de 64 valores corrieron en CPU. La medición califica un operador y una distribución de pesos. [Pruebas Core ML](../../../bench/ane/) · [Resultados de investigación](../research/README.md)

---

[Índice](../README.md) · [Anterior · Protocolo de medición](protocol.md) · [Siguiente · Preguntas de investigación](../research/README.md)

## Comparación breve del runtime con los mismos pesos

El enlace del runtime tomó 13,73 s con los pesos originales de la compilación. Con 4 GiB y cuatro hilos de CPU, el prefill de 16 tokens desde cero alcanzó unos 11 tok/s. En una continuación fija de 16 pasos, el kernel Q4 generado registró 5,19 tok/s frente a 5,18 con el kernel genérico. El encadenamiento de los controladores alcanzó 4,43 tok/s frente a 5,10 con la opción desactivada. Las sumas de verificación coincidieron. [Mediciones y condiciones](../../measurements/evidence.md#retained-inkling-runtime-comparisons)

## ¿Cómo afecta el límite de RAM a Inkling?

Con los mismos 16 tokens de entrada y 16 pasos de continuación, el ejecutable conservado del M4 alcanzó 5,19 tok/s con 4 GiB, 8,96 con 6 GiB y 15,02 con 8 GiB durante la decodificación. La espera por los pesos de los expertos pasó de 2,30 a 0,32 segundos. El desensamblado muestra dónde se solicitan esos datos y dónde espera el hilo de cálculo. [Instrucciones, contadores y reproducción](inkling-runtime.md)

## ¿Cómo se compara el certificado de Qwen4-Mixed-16G con puntuaciones de terceros?

El certificado evaluó la compilación sobre subconjuntos con semilla (1729, prompt de chat, razonamiento desactivado, 8 GiB). Una ejecución estándar usó 100 ejemplos de GSM8K, 100 de IFEval y 140 de MMLU-Pro. Una ejecución extendida posterior se detuvo tras GSM8K e IFEval: MMLU-Pro perdió unas tres horas de trabajo y no existe un certificado público. La muestra estándar está contenida en la extendida. No existe una ejecución BF16 sobre los mismos ejemplos, así que toda comparación del certificado es `NO_REFERENCE`. El original de 106 GB no corre en este Mac.

| Benchmark | Estándar (n) | Extendido (n) | Original BF16, terceros | Mismo modelo a 4 bits, terceros |
|---|---|---|---|---|
| GSM8K strict | 97,0% (91,5–99,0), 100 | 96,2% (94,1–97,6), 500 | 93,3, 95,3, 97,2 | 96,9–97,1 |
| IFEval prompt-strict | 80,0% (71,1–86,7), 100 | 79,9% (76,3–83,0), 541 | 77,4, 79,3, 79,9 | no encontrado |
| MMLU-Pro | 75,7% (69,3–82,1), 140 | interrumpido | 73,2, 78,2, 81,9 | no encontrado |

Los valores de terceros provienen de fichas de la comunidad y mensajes de foros que difieren en harness, shots, límite de tokens y muestra, de modo que indican un rango y no una base. Los únicos pares comparables son GSM8K sobre 1.319 ejemplos: 97,19% BF16 frente a 97,12% NVFP4 y 96,89% INT4. [Valores y fuentes](../../measurements/qwen4-certificate-vs-third-party-m4.json)

Las tres puntuaciones están dentro del rango publicado para el original. GSM8K con 500 ejemplos queda 1,0 puntos bajo el 97,2% del BF16 en el conjunto completo, con un intervalo que lo incluye. Los intervalos no descartan una pérdida de unos tres puntos en GSM8K, cuatro en IFEval o nueve en MMLU-Pro (esto último con la muestra estándar pequeña). La medición directa contra el original es la puerta numérica: la perplejidad varía de -0,2% a +3,2% en cinco dominios, dentro del límite del 5%, con KL 0,04–0,12 nat y acuerdo top-1 del 82–93%. [Certificación](certification.md)
