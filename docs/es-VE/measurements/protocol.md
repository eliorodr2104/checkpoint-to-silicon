# Cómo medir un modelo compilado

[English](../../en/measurements/protocol.md) · [Italiano](../../it/measurements/protocol.md) · **Español VE**

[Certificar un modelo compilado](certification.md)

Supongamos que el ejecutable obtiene una puntuación peor que el checkpoint. ¿Se debe a los coeficientes guardados, a la ejecución nativa o a las entradas de la prueba? Las comparaciones siguientes mantienen fija una parte a la vez para poder interpretar cada diferencia.

## Las tres ejecuciones que se comparan

```mermaid
flowchart TD
    W["Checkpoint publicado"] --> R["Referencia sobre los mismos ID"]
    W --> C["Candidato numérico calibrado en C"]
    C --> B["Ejecutable nativo enlazado"]
    C --> F["Mismas filas de búsqueda: fidelidad nativa/C"]
    B --> F
    R --> Q["Prefill y decode reservados: pérdida de calidad"]
    B --> Q
```

## Preparar la comparación

Declara la hipótesis y la referencia antes de medir. Para comparar cuantizaciones, fija el checkpoint, las entradas de calibración y evaluación, el vocabulario efectivo y un objetivo de tamaño o calidad. Para comparar kernels, fija los pesos, las secuencias de tokens y el modo de salida.

Entre motores, registra también el formato de pesos de cada uno y la calidad sobre los mismos tokens. Anota la revisión, el equipo, las herramientas, las opciones exactas, el límite de hilos, la carga de fondo y el presupuesto de memoria. Identifica la escala del checkpoint y las entradas sintéticas.

Empareja las pruebas usando los mismos prompts, límites de salida y estado de caché. Registra el calentamiento por separado. El orden A–B–B–A ayuda a compensar la deriva en tiempo y energía. Acompaña el resumen con repeticiones, unidades y dispersión o rango. Conserva los intentos fallidos y las cargas con resultados desfavorables. [Tesis](../thesis/README.md) · [Pruebas del runtime](../../../src/eval/bench.c)

## Medir calidad y fidelidad de la implementación

La log-verosimilitud negativa media del siguiente token (NLL) se mide en nats sobre los mismos tokens objetivo. La perplejidad es `exp(NLL media)`. El cambio relativo es `100 × (exp(NLL_candidato − NLL_referencia) − 1)`. El límite usual de +5 % equivale a unos +0,04879 nats/token.

Reporta cada idioma y panel de tarea evaluado. La KL resume cuánto se mueven las probabilidades. En estos paneles usa los tokens más probables de la referencia y una sola categoría para la masa restante. La concordancia top-1 cuenta las posiciones donde coincide el token más probable.

| Etapa | Referencia y resultado que se registra |
|---|---|
| Sensibilidad | Compara un cambio local con el checkpoint usando entradas fijas. Indica qué matriz, capa o expertos cambian y el error observado. |
| Búsqueda en C | Evalúa el candidato cuantizado en los tres paneles de búsqueda. La búsqueda habitual en MoE usa cinco grupos (inglés, italiano, código, matemáticas y razonamiento), cada uno con seis filas de 512 tokens en cada una de las tres particiones, para 90 filas y 45.990 predicciones. La búsqueda orienta la elección de formatos. |
| Concordancia nativa/C | Evalúa los mismos tokens de búsqueda con el ejecutable final. Reporta la máxima brecha absoluta de NLL media entre los grupos evaluados frente al límite de 0,025 nats/token. Conserva el resultado en C aunque falle este control. |
| Evaluación nativa completa | Compara el ejecutable con el checkpoint en textos reservados. La evaluación usual usa 64 filas para prefill y 16 para decode paso a paso, de 512 tokens por grupo evaluado. Reporta cada modalidad con las diferencias emparejadas por fila y su incertidumbre. |
| Verificación breve | Indica qué filas nativas se evaluaron, por qué se difirió la evaluación completa y qué criterios siguen pendientes. Una entrada de 512 tokens por cada uno de los cinco grupos del MoE da 2.555 predicciones por modalidad. |

La evaluación depende de la partición de los textos, la máscara del vocabulario y la configuración de prefill y decode. Registra los cuatro elementos y conserva el reporte original. La sensibilidad y la concordancia nativa/C tienen umbrales distintos al de calidad frente al checkpoint. [Código de evaluación](../../../src/eval/eval.c) · [Prueba de regresión](../../../tests/test_gate.c) · [Verificaciones breves](../../roadmap/compiler.md#cmp-sample)

Para conservar la referencia del checkpoint original, ejecuta `c2si gate-teacher MODEL_DIR OUT --gate-rows DIR --memory 4`. El archivo guarda los ID en orden, la suma de las pérdidas y la cantidad de predicciones de cada fila y los logaritmos de las probabilidades de los 16 tokens más probables en cada dominio evaluado. Registra su SHA-256 junto con la identidad del checkpoint. Guarda el archivo con los datos de evaluación porque contiene los ID de los textos reservados. El comando mide la referencia original. Para un candidato compilado con los datos de procedencia del gate, usa `c2si gate --teacher TEACHER_SHA:/ruta/absoluta BINARY --candidate-report REPORT_SHA:/ruta/absoluta`. Sustituye los dos SHA-256 por los que registraste al crear los archivos. El evaluador comprueba el ejecutable, los archivos de pesos y la máscara de logits contra el informe. Luego evalúa por dominio 64 filas en prefill y las primeras 16 en decodificación token por token. Prepara clones privados en el mismo volumen APFS que el binario. Para los informes anteriores se necesita el gate ordinario con el checkpoint original.

## Medir trabajo y energía por fase

| Carga | Qué registrar |
|---|---|
| Prefill desde cero | Tokens de entrada recibidos, reutilizados y calculados desde cero, unidad de ejecución y tiempo transcurrido. Indica si incluye carga, mapeo o creación de la pipeline. Divide los tokens recién calculados entre el tiempo de prefill. |
| Decode con continuación impuesta | Longitud del prompt, continuación suministrada, ejecución por paso o por bloque y número efectivo de predicciones. `bench` usa una continuación suministrada. |
| Generación libre | Tokens de salida, tiempo después del prompt, modo greedy o parámetros de muestreo, condición de parada, propuestas y aceptación. Cambiar la continuación puede alterar el trabajo y el enrutamiento hacia expertos. |
| Servicio residente | Secuencia fija de solicitudes, estado de reutilización, ocupación de caché, presupuesto de slots y prefijo de expertos, bytes y rondas de lectura, y tiempo de arranque en frío cuando corresponda. |

Mide la energía sobre el mismo intervalo que el tiempo de ejecución. Reporta joules y mJ/token con el denominador de cada fase. Indica si estaban disponibles la energía del proceso (`ri_energy_nj`), de GPU mediante IOReport y las mediciones del sistema. Los canales de GPU incluyen cualquier otra actividad en el dispositivo. Presenta por separado CPU sola, CPU más GPU y lecturas del sistema. [Fases del runtime](../runtime/decode-and-prefill.md) · [Contadores de memoria y energía](../hardware/memory-and-energy.md)

## Registrar disco, memoria y tiempo de compilación

Anota los bytes del checkpoint, el bloque principal de pesos después de lowering, el ejecutable, el archivo de expertos y el total que se distribuye. Usa MB/GB decimales para archivos y MiB/GiB binarios para memoria.

Registra el límite configurado, el grupo de procesos, el intervalo de muestreo, los picos observados de RSS y huella física, y si el monitor detuvo la compilación. Separa KV, residencia de expertos y memoria de trabajo cuando haya datos. Cuenta aparte los bytes mapeados y el espacio temporal en disco. [Contexto y residencia](../runtime/context-and-cache.md)

Compara compilaciones con el mismo punto de entrada y reporta los tiempos disponibles de referencia, sensibilidad, calibración, búsqueda en C, lowering, enlace, ajuste y evaluación nativa. Enumera las cachés reutilizadas, incluyendo el estado previo del referente para la evaluación completa y las capas recuperadas.

Compara los hashes de los pesos, los resultados nativos y el hash del ejecutable cuando el enlace se haga bajo condiciones comparables. El tiempo de una reanudación cubre las etapas pendientes en su estado específico de caché y memoria. [Flujo del compilador](../compiler/pipeline.md) · [Protocolo de caché](../../roadmap/compiler.md#cmp-cache) · [Resultados medidos](results.md)

---

[Índice](../README.md) · [Anterior · Memoria y energía](../hardware/memory-and-energy.md) · [Siguiente · Resultados](results.md)
