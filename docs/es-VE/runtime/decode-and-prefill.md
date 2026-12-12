# Prefill y decodificación

[English](../../en/runtime/decode-and-prefill.md) · [Italiano](../../it/runtime/decode-and-prefill.md) · **Español VE**

El binario generado recibe identificadores de tokens. Ante una solicitud de generación, `run_tokens` procesa el prompt y obtiene los logits con los que escoge el **primer** token nuevo. En la decodificación ese token vuelve a entrar al modelo para obtener los logits del siguiente.

El driver de CPU generado, `block_step`, sirve para ambas fases. Recibe la cantidad de tokens `T`, la posición inicial y si se necesitan logits para todas las entradas o solo para la última. [Ciclo de la solicitud](../../../runtime/native.c#L4003) · [Cómo se genera el driver](../compiler/pipeline.md)

## El prefill prepara el estado

`prefill` puede usar el driver denso de Metal en una solicitud compatible o repartirla entre CPU y GPU. En CPU, divide la entrada en bloques de hasta `BLOCK` tokens. El driver de Qwen convierte los identificadores en embeddings y recorre las capas en orden para cada bloque. En `attention_layer`, la proyección compartida calcula Q/K/V a partir de la misma entrada y `kv_store` guarda K y V. La causalidad limita las posiciones que cada query puede consultar. Para generar, se piden logits después del último token del prompt. En Inkling, la lista de aplicaciones también actualiza los búferes circulares de atención local y el historial de convolución. [Prefill](../../../runtime/native.c#L3450) · [Atención de Qwen](../../../runtime/tech/attention.c#L681) · [Estado y formatos](context-and-cache.md)

Con varios tokens, cada pasada puede usar un panel de pesos para varias posiciones. Las proyecciones compatibles pueden usar SME según la forma, la alineación y la precisión. La atención sigue consultando el contexto previo. La selección de expertos determina cuántos tokens llegan a cada uno. Aun con un prompt largo, un experto puede recibir pocos tokens. [Rutas de los kernels](../hardware/assembly-and-c.md) · [Bloque de expertos](../../../runtime/tech/moe.c#L308)

Una capa DeltaNet con compuerta conserva una matriz de estado de un token al siguiente. Con `MODEL_DELTANET_DIRECT_TOKENS=N`, el runtime actualiza esa matriz token por token en bloques de prefill de hasta N tokens, en el mismo orden que en la decodificación. En bloques más largos usa el cálculo por bloques. Las dos formas calculan la misma recurrencia, pero agrupan de manera distinta las operaciones de punto flotante. El umbral predeterminado es 1. Para elegirlo conviene medir con el ancho de las cabezas y las longitudes de bloque que se usarán en producción. [Comparación de las dos formas](../../measurements/qwen4-tiny-compile.json)

## Interruptores del prefill, apagados por defecto

Cada uno se mide contra el predeterminado con `tools/final_test.sh`; los que suman en otro orden pueden cambiar los últimos bits de las activaciones, y rara vez un token cercano a un empate, los demás solo cambian los tiempos: `--steps link,check` compara los primeros tokens tras un prompt de 512 tokens y `--steps link,kernels` ejecuta el perfil y el brazo de prefill en orden ABBA.

- `MODEL_SME_HYPER=1`: los tres productos BF16 de cada lectura de hyper-connection (down e inject sobre la misma entrada, luego up) usan productos externos FP32 en SME en pasadas de `SME_TOKENS` tokens o más, con los pesos ensanchados exactamente, en lugar de los productos NEON. Las matrices se dividen bien en bloques: down tiene 256 filas por 8.192 columnas (ocho paneles de 32 filas) y up tiene 8.192 filas por 256 columnas. La decodificación no cambia. [Driver](../../../runtime/tech/hyper_driver.c) · [Producto BF16 en SME](../../../runtime/tech/bf16.c)
- `MODEL_SME_BALANCE=1`: en las últimas unidades de una fase de prefill en SME (paneles de expertos y densos fusionados, productos BF16), un hilo trabajador cuyas unidades corren más de 1,5 veces más lento que las del hilo más rápido, y cuya próxima unidad terminaría después de que los demás pudieran cerrar el resto al ritmo que ha tenido la fase, les deja esas unidades. El hilo principal nunca se retira, así que cada unidad se ejecuta igual. Los resultados son idénticos; solo debería cambiar la espera del hilo principal al final de cada fase (`tail` en el perfil de kernels). [Pool](../../../runtime/native.c) · [Prueba](../../../tests/test_pool_balance.c)
- `MODEL_SME_EXPERT_TOKENS=N`: un experto que recibe N tokens o más en un bloque de prefill toma el camino SME (predeterminado 0: `MODEL_SME_TOKENS`, 32). El tile SME mide 32 tokens de ancho, así que un experto con 16 tokens paga 32 en SME frente al camino NEON por grupos que reúne a los expertos pequeños; si conviene lo dice `tools/final_test.sh` (`--steps link,check,kernels`, brazo `x`). Los productos SME y NEON suman en otro orden, por eso cambian los últimos bits. [MoE](../../../runtime/tech/moe.c) · [Prueba](../../../tests/test_sme_expert.c)
- `MODEL_ELEMENTWISE=0` (el único interruptor de aquí que viene encendido): apaga el pool para los pasos elementwise del prefill, así que el acarreo de las hyper-connections (expand, norm, mid, read, write), la convolución, las compuertas y la norma con compuerta de DeltaNet, y el reunir y sumar las filas de tokens de cada experto SME, corren solo en el hilo principal, y el scan de DeltaNet tiene una unidad por hilo en lugar de una por cabeza de valor. Cada uno de esos pasos trabaja sobre tokens independientes (la convolución sobre canales independientes), por eso el predeterminado da los mismos bits que este interruptor; sirve para medir `linear_prep`, `hyper_mix` y `linear_core` antes y después (`--steps link,kernels`, brazo `e`) y para descartar el pool si un resultado parece errado. Los pasos de menos de 16 tokens, y la decodificación, siempre corren en el principal. [Pool](../../../runtime/native.c) · [Hyper](../../../runtime/tech/hyper_driver.c) · [DeltaNet](../../../runtime/tech/deltanet_driver.c) · [Prueba](../../../tests/test_hyper_native.c)

## La decodificación ejecuta el mismo programa token por token

Con las propuestas desactivadas, el ciclo de generación en CPU suele invocar el mismo forward con `T=1`. Las posiciones avanzan. La caché KV y la convolución recuperan el estado producido por los tokens anteriores. Las proyecciones densas vuelven a leer los pesos empaquetados. Algunas proyecciones cortas y parte de la atención se quedan en el hilo principal para evitar una ronda de sincronización. Las fases mayores usan el grupo de hilos.

La CPU usa principalmente productos NEON para decodificar. La atención con claves int8 compatibles todavía puede calcular sus puntajes en SME. En compilaciones densas elegibles, también se puede elegir explícitamente Metal para decodificar. La decisión para prefill de varios tokens es independiente. [Selección de proyecciones](../../../runtime/native.c#L2150) · [Puntajes int8 con SME](../../../runtime/tech/sme_attention.c) · [Unidades de ejecución](../hardware/execution-units.md)

## Inkling desde el enrutador hasta la salida de los expertos

1. El driver general llama a `moe_block` en cada aplicación de MoE. Para un token, `route_token` obtiene los logits del enrutador y `moe_select` escoge los expertos. Inkling ordena 128 puntajes sigmoides más un sesgo de selección. Para sus ocho expertos elegidos, normaliza y escala **los puntajes sin sesgo**. Un Qwen MoE convencional usa el softmax de su receta. [Llamada generada](../../../src/lower/general.c#L547) · [Selección](../../../runtime/tech/moe.c#L21)
2. El runtime cuenta y agrupa los tokens por experto. Los expertos más usados pueden estar en el prefijo mapeado del archivo auxiliar. Fuera del prefijo, `issue_experts` consulta las ranuras reutilizables e inicia las lecturas faltantes. Los kernels esperan a que se carguen las ranuras que usan. Al decodificar un solo token, se puede usar el enrutador de la siguiente aplicación para estimar qué conviene leer por adelantado. Ese cálculo afecta la residencia. La selección real se hace con las activaciones de la aplicación siguiente. [Lectura de expertos](../../../runtime/native.c#L2676) · [Lectura anticipada](../../../runtime/tech/moe.c)
3. Cada experto calcula gate y up, los combina y aplica la proyección down. La activación habitual es `SiLU(gate) × up`. Inkling también aplica los límites suaves configurados a gate y up. El runtime suma cada salida de down multiplicada por el peso de la selección, en orden de identificador del experto. En prefill, muchos tokens en el mismo grupo pueden alcanzar el umbral SME de ese experto. Al decodificar, la selección, la espera y el cálculo se repiten en cada aplicación. Inkling 2 Mini tiene 24 capas almacenadas y 48 aplicaciones por token. Guardar una sola copia de un experto ahorra bytes. Una nueva visita igual cuesta cálculo y puede exigir una lectura. [Aritmética y planificación MoE](../../../runtime/tech/moe.c#L308) · [Mediciones con Inkling](../../measurements/evidence.md)

Con todos los expertos elegidos habilitados, la lectura bajo demanda cambia de dónde vienen los operandos. `MODEL_SKIP` activa un modo aproximado de decodificación que puede omitir un experto fuera de memoria con peso bajo y volver a normalizar los demás. La poda y el ternario son decisiones de compilación distintas. [Asignación de expertos](../compiler/weights/experts.md) · [Presupuesto del runtime](context-and-cache.md)

## ¿Cuál experto conviene leer ahora?

El compilador sabe cuándo el programa volverá a una capa almacenada. En Inkling las doce capas centrales se recorren tres veces por token. Al volver a una capa, un experto que siga en RAM puede aprovecharse de nuevo. La selección concreta depende de las activaciones que reciba el enrutador en esa visita.

Con `MODEL_EXPERT_SCHEDULER=1`, el entorno de ejecución estima la duración de la lectura y cuánto trabajo puede adelantar antes de necesitar los pesos. Si leer un experto toma 3 ms y el cálculo permite adelantar 1 ms, incluso una predicción perfecta solo puede ahorrar 1 ms de espera. La decisión también toma en cuenta el costo de desalojar a un experto que podría hacer falta pronto. Las lecturas que el cálculo ya necesita tienen prioridad. Una lectura en curso todavía puede competir por el ancho de banda.

La tabla que genera el compilador vincula cada operación de enrutamiento con su grupo de pesos y con la próxima visita a ese grupo, incluso en el token siguiente. `"$BIN" info` muestra `expert_schedule_available`. Durante la decodificación se mide el tiempo entre visitas y se registra con qué frecuencia el candidato de cada posición aparece entre los expertos que realmente selecciona el enrutador. El registro distingue las predicciones del enrutador de las basadas en el historial. Dos expertos del mismo tamaño pueden recibir estimaciones de confianza distintas. [Generación de la tabla](../../../src/lower/expert_schedule.c) · [Decisión y evaluación](../../../runtime/tech/moe.c)

Cada lectura candidata compite con el experto que ocupa el espacio en caché. El entorno de ejecución pondera el tiempo que puede solapar con el cálculo por la probabilidad de usar al experto. Descuenta el costo de una transferencia inútil, la parte que podría terminar después del consumo previsto y el costo estimado de volver a cargar al experto desalojado. Un saldo positivo permite considerar la lectura. Una solicitud urgente todavía puede impedirla. La posición de la próxima visita a una capa compartida se conoce al compilar. El momento de la visita y los expertos seleccionados son estimaciones.

La comparación usa un solo ejecutable generado con el nuevo calendario. `IDS` contiene una fila de tokens en el formato nativo con el prompt y una continuación fija. `PROMPT` indica la longitud del prompt en tokens. Por cada bloque ABBA el informe muestra la diferencia en milisegundos de espera por paso de decodificación. Conviene leerla junto con el tiempo total de decodificación, los bytes leídos y la suma de comprobación de los logits. [ABBA](../../../tools/bench_ablation.py) · [RUN-EXPERT-SCHEDULER](../../roadmap/runtime.md#run-expert-scheduler)

```sh
python3 tools/bench_compare.py ablate --baseline "$BIN" --experts "$BIN.experts" \
  --mode teacher-forced --input "$IDS" --prompt "$PROMPT" --threads 2 --memory 4G \
  --control MODEL_EXPERT_SCHEDULER=0 --change MODEL_EXPERT_SCHEDULER=1
```

La política experimental se aplica a la decodificación exacta de un token por paso cuando hay una tabla de visitas compatible y espacios disponibles para cargar expertos. Puede iniciar una lectura especulativa a la vez. `expert_scheduler.considered` cuenta los candidatos evaluados que requieren una lectura, `read_bytes` los bytes de las lecturas especulativas iniciadas y `cancelled_for_demand` las lecturas retiradas de la cola al llegar una solicitud del cálculo. `decode_experts.wait_ms` mide la espera del hilo principal por **todas** las lecturas de expertos. La continuación debe ser lo bastante larga para volver a encontrar expertos ausentes de la caché. Si la política activa nunca toma una decisión, la comparación indica que falta evidencia.

## Solicitudes, propuestas y medición

`serve` mantiene abierto el proceso y puede reutilizar un prefijo guardado para solicitudes compatibles. El identificador nuevo se escoge de forma greedy o por muestreo. La decodificación especulativa puede proponer tokens mediante una búsqueda en el prompt o usar DSpark en una compilación Inkling compatible con `MODEL_MTP_DIR=DIR` y KV FP16 (`MODEL_KV=0`). El modelo principal verifica las propuestas juntas en una sola pasada. La velocidad depende del costo de proponer, las lecturas de expertos y cuántos tokens acepta el modelo principal. `MODEL_DRAFT=0` da una base de generación de un token por paso. [Ciclo de verificación](../../../runtime/native.c#L4003) · [Estado de DSpark](../../../runtime/tech/mtp.c)

Configura `BIN` con el ejecutable compilado. Esta prueba corta procesa cuatro tokens de prompt y pasa dos tokens suministrados por la decodificación. La entrada y el backend quedan fijos para comparar cambios numéricos o de rendimiento.

**Cómo leer la entrada.** El primer número, `6`, indica que le siguen seis ID.

```sh
"$BIN" info
printf '6 11 12 13 14 15 16\n' |
  MODEL_KV=0 MODEL_PREFILL=neon MODEL_DECODE=cpu "$BIN" bench 4
```

Lee `prefill_ms`, `decode_ms`, `decode_steps` y `reused_tokens` en `METRICS`. El `bench` común usa la continuación suministrada y un prompt nuevo. Usa generación con `serve` para evaluar reutilización y aceptación de propuestas, por separado de las pruebas con continuación impuesta. `MODEL_PROFILE=detail` agrega los tiempos de las fases de CPU en stderr. En el perfil registrado con Inkling real, los 68,7 ms por token se repartieron entre 49,3 ms en el grupo de hilos y 19,4 ms entre fases.

El perfil atribuyó a las operaciones unos 2,56 GB de tráfico de pesos por token. La prueba usó decodificación greedy, propuestas desactivadas y `MODEL_MEMORY=8` después de un prompt de 26 tokens. Los bytes leídos y el tiempo serial importan incluso con una unidad matricial rápida. [Protocolo de medición](../measurements/protocol.md) · [Mediciones con Inkling](../../measurements/evidence.md)

---

[Índice](../README.md) · [Anterior · Reutilización de matrices](../compiler/weights/matrix-reuse.md) · [Siguiente · Contexto y caché](context-and-cache.md)
