# Matriz de compatibilidad

[English](../../en/support/matrix.md) · [Italiano](../../it/support/matrix.md) · **Español VE**

La receta identifica los tensores del checkpoint y arma las operaciones. La referencia en C las ejecuta para calibrar y evaluar. El lowering genera el plan nativo, el driver de ejecución y los operandos empaquetados. La existencia de una receta, la prueba de un kernel aislado y la validación del modelo completo tienen alcances distintos. Empieza por `build/c2si inspect MODEL_DIR`. Para un ejecutable ya compilado, `"$BIN" info` muestra sus capacidades. [Recetas](../../../src/frontend/recipes.c) · [Lowering](../../../src/lower/lower.c) · [Capacidades nativas](../../../runtime/native.c)

| Modelo o tecnología | Receta y referencia en C | Lowering y pruebas nativas |
| --- | --- | --- |
| Qwen2 / Qwen2.5 denso | Receta Qwen2 y referencia para modelos densos. | Pruebas de enlace y Metal con tiny Qwen2. Compilaciones y validaciones nativas históricas con Qwen2.5-0.5B-Instruct y 1.5B-Instruct. |
| Qwen3 denso | Receta Qwen3 con normalización de Q y K cuando está presente. | Pruebas de funcionalidad con tiny Qwen3. El driver Metal para modelos densos rechaza las normalizaciones de Q y K. |
| Qwen3 MoE | Receta Qwen3 MoE y referencia con selección de expertos. | Pruebas de calidad y del runtime con tiny. El Qwen3-30B-A3B completo ejecutó lectura de expertos bajo demanda. La compilación medida pasó los cinco paneles de decodificación. El panel de código del prefill excedió el límite. |
| Inkling 2 Mini | Receta con bucle, residuales por bloque, atención global y local, convolución y selección de expertos con sigmoide. La referencia lee los operandos NVFP4 y MXFP8 de los expertos del checkpoint. | Driver general de CPU con archivo auxiliar de expertos empaquetados. Las pruebas tiny cubren fidelidad, contexto y operaciones selectivas en Metal. La compilación uniforme del modelo real tiene una comparación corta entre nativo y C. El ejecutable original de precisión mixta de 10,91 GB pasó la evaluación independiente en los cinco dominios y ambos modos. El ejecutable reenlazado con los mismos pesos tiene sus propias pruebas de paridad. [Resultados de la evaluación](../../measurements/evidence.md#full-held-out-inkling-gate) |
| Llama, Mistral, Qwen2 MoE, Mixtral | Recetas de configuración y tensores y operaciones de referencia compartidas para las formas compatibles. | El lowering común cubre las composiciones compatibles. La página de mediciones identifica las pruebas hechas con checkpoints completos. |
| Decoder de texto Qwen4 | La referencia en C combina DeltaNet, atención con compuerta, hiperconexiones, expertos enrutados y compartidos, y lectura de filas PLE por hash. | En el checkpoint sintético de cuatro capas, la diferencia máxima en los 8 × 320 logits de prefill fue de 1,04 × 10⁻⁷ frente a la referencia del proveedor. La misma prueba también corre como ejecutable nativo con pesos de precisión mixta. Queda pendiente la validación con los pesos reales. |

La prueba guarda los pesos BF16 en dos archivos. PyTorch 2.15.0 y Transformers 5.26.0 usan esos valores y calculan la referencia en FP32 en la CPU. El programa registra los logits del prefill, los del decode con caché y el estado después de cada capa. La referencia en C de C2Si vuelve a calcular cada prefijo causal. La diferencia máxima frente al decode con caché del proveedor fue de 1,79 × 10⁻⁷. [PyTorch](../../../tools/make_tiny_qwen4.py) · [C2Si](../../../tests/check_bound_text_reference.py)

Después de compilar y enlazar el núcleo, los expertos y la tabla PLE, el ejecutable procesó el prompt e hizo decode incremental. En la secuencia de ocho tokens eligió el mismo token que la referencia en C con los pesos cuantizados en las ocho posiciones. Con los pesos BF16 del proveedor coincidió en seis. En las siete predicciones, la NLL aumentó 0,00698 nat por token frente al proveedor. Al repetir una solicitud con otro sufijo se obtuvieron los mismos tokens greedy que al iniciar un proceso nuevo. Queda pendiente medir la velocidad y la RAM del modelo de 35B. [Resultados de la prueba nativa](../../measurements/qwen4-tiny-native.json)

Una prueba separada con límite de 512 posiciones completó la búsqueda del comando normal de compilación. El ejecutable nativo y la referencia en C con los mismos pesos empaquetados evaluaron 90 filas sintéticas de cinco dominios. La comparación separada entre prefill y decode token por token superó la tolerancia de la prueba. Quedan pendientes la evaluación independiente y la prueba con el modelo real de 35B. [Comparación de compilación](../../measurements/qwen4-tiny-compile.json)

### Qué checkpoint usar

Los archivos safetensors de la versión FP8 oficial ocupan 60,17 GB. Los expertos se guardan en matrices separadas con escalas FP32 por bloque. La tabla de n-gramas contiene filas FP8 con una escala BF16. La ruta de texto actual lee expertos apilados y filas de la tabla en BF16. La primera compilación del 35B usa esa fuente también como referencia para medir la pérdida de calidad. [Qwen FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/96ea0a8503cae69ab63ba4710bce595e50d2998e)

La versión experimental de 9B de la comunidad es un GGUF de 3,27 GB con 48 expertos por capa y una tabla de n-gramas reducida. El IQ2_XS de Bartowski conserva el modelo grande, incluye MTP y ocupa 23,59 GB. Ambos usan un formato de entrada distinto al del compilador. Los pesos previstos para el perfil de texto de C2Si suman alrededor de 60,57 GB antes de la alineación final del núcleo. Incluso al comprimir todos los expertos, la tabla BF16 seguiría ocupando 41,04 GB. Para evaluar una tabla más compacta hay que comparar el tamaño de todos los archivos y la calidad en datos independientes. [9B preview](https://huggingface.co/AGofficial/Qwen4-9b-Preview) · [IQ2_XS](https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF)

La descarga del checkpoint publicado ocupa 113,68 GB. Para el decoder de texto con las proyecciones y los expertos a cuatro bits, se estiman 2,25 GB para el núcleo, 17,28 GB para los expertos enrutados y 41,04 GB para la tabla PLE en BF16 con su índice. Durante el lowering, los pesos recién cuantizados y los archivos de salida ocupan espacio al mismo tiempo. Si se usa un solo volumen APFS, se estiman 208,65 GB libres antes de la descarga, con 15 GB de margen para el sistema. El cálculo usa los encabezados de los 33 archivos. [Cálculo del espacio](../../measurements/qwen4-storage-plan.json)

El compilador puede leer una sola vez cada uno de los 33 archivos de pesos BF16. Para el primer modelo de texto a cuatro bits, los tensores que necesita cada capa dan una estimación de 102,78 GB libres en disco al inicio y 113,65 GB de transferencias. Con 98,29 GB libres se pueden volver a descargar los archivos del decodificador, lo que lleva el total transferido a 188,89 GB. Ambas estimaciones incluyen 15 GB para el sistema y 2 GB para los archivos de trabajo. El pico real depende de cómo se asigne el espacio en disco y de las descargas que haya que repetir. [Estimación de la compilación por capas](../../measurements/qwen4-storage-plan.json)

[Pruebas de funcionalidad](../../../tests/features.sh) · [MoE tiny](../../../tests/test_moe_native.c) · [Inkling tiny](../../../tests/test_inkling_native.c) · [Pruebas de tecnologías](../../../tests/test_tech.c) · [Checkpoints medidos](../measurements/results.md) · [Plan para Qwen4](../../roadmap/models.md#model-qwen4)

## Qué puede hacer el binario

| Función | Condiciones |
| --- | --- |
| Generación y análisis | `generate` decodifica de forma greedy o con muestreo. `serve` se mantiene cargado para solicitudes greedy o de benchmark. `score` y `logits` reciben identificadores de tokens para evaluar. |
| Contexto y reutilización | `info` indica los formatos de KV posicional. Inkling con bucles también guarda búferes locales FP16 y estado de convolución por aplicación. El reúso del prompt depende del estado conservado, el punto de reinicio y el backend. |
| Propuestas de tokens | La búsqueda en el prompt funciona en CPU sin un checkpoint adicional. DSpark requiere un binario Inkling compatible, el readout BF16 original, el archivo MTP y KV FP16. Las pruebas tiny cubren la verificación y la recuperación. Faltan pruebas de paridad y velocidad con los pesos reales. |
| Backends | CPU y NEON son la ruta común. SME requiere hardware y formas compatibles. El prefill completo o repartido con Metal queda para planes densos compatibles. El modo híbrido de Metal es opcional, delega operaciones puntuales y mantiene el estado en la CPU. Las pruebas de ANE son aisladas. |
| Integración con agentes | Un programa local puede invocar la CLI o intercambiar solicitudes y respuestas con `serve` mediante los flujos estándar. El cliente Python aplica el tokenizador y la plantilla de chat. HTTP, MCP y la ejecución de herramientas quedan fuera de esta interfaz. |

[Protocolo del runtime](../interfaces/cli-and-chat.md) · [Contexto y caché](../runtime/context-and-cache.md) · [Unidades de ejecución](../hardware/execution-units.md) · [Pruebas de DSpark](../../../tests/test_inkling_native.c)

## ¿Qué recorrido exige una composición nueva?

`model_open` abre los metadatos y los tensores. Dentro de `compose`, `recipe_of` busca la receta del tipo declarado, `make_op` construye operaciones parametrizadas y los vínculos asocian los nombres de los tensores a sus funciones. `check_op` comprueba las dimensiones y restricciones. Reconocer el tipo es solo el primer paso: las dimensiones de un tensor todavía pueden impedir que se use esa composición. [Lectura del checkpoint](../../../src/frontend/model.c#L250) · [Composición y controles](../../../src/frontend/compose.c#L244)

La referencia debe poder ejecutar las operaciones y el compilador debe poder traducirlas a un programa. `lower_general_kind` distingue las composiciones con bucles o residuales particulares de la ruta habitual. Por separado, `emit_gpu_rule` comprueba si el plan admite una ruta Metal.

Por eso un checkpoint puede producir un ejecutable para CPU y tener una cobertura distinta en GPU. Al declarar compatibilidad conviene identificar el punto que alcanzó la prueba y el checkpoint que se usó. [Selección de la ruta](../../../src/lower/lower.c#L589) · [Regla de GPU](../../../src/lower/lower.c#L287) · [Caso de Inkling](../thesis/inkling.md)

---

[Índice](../README.md) · [Anterior · Preguntas de investigación](../research/README.md) · [Siguiente · CLI y chat](../interfaces/cli-and-chat.md)
