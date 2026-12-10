# Del checkpoint al ejecutable

[English](../../en/compiler/pipeline.md) · [Italiano](../../it/compiler/pipeline.md) · **Español VE**

C2Si especializa la **representación del checkpoint** y el **programa que lo ejecuta**. La cuantización decide qué coeficientes conservar y en qué formato. El lowering escribe en C la secuencia de operaciones, las dimensiones y la ubicación de los operandos. Las herramientas del sistema compilan ese C junto con los kernels del runtime. El ejemplo sigue la primera proyección query de Qwen2.5-0.5B-Instruct por este recorrido.

## 1. Asociar los tensores con las operaciones

Este checkpoint declara `model_type=qwen2`, 24 capas almacenadas, un ancho de 896 y 14 cabezas query con dos cabezas KV, todas de 64 elementos. La matriz `model.layers.0.self_attn.q_proj.weight` tiene 896 filas y 896 columnas. Las matrices de claves y valores tienen 128 filas cada una.

El embedding y la proyección de salida comparten pesos. Puedes inspeccionar esta estructura antes de calibrar. La prueba del modelo verifica sus formas, el formato BF16 del checkpoint y los pesos compartidos de salida. [Prueba del checkpoint](../../../tests/test_model.c) · [Recetas](../../../src/frontend/recipes.c)

`main` llama a `compile_model`, que entrega el checkpoint a `model_open`. El lector mapea los safetensors en modo de solo lectura y `compose` encuentra la receta `qwen2`. El patrón de nombres asocia la matriz con `SLOT_Q` de la operación `attn`. La composición resultante contiene las operaciones con sus tipos y las aplicaciones de capas en orden. Un bloque Qwen ejecuta normalización, atención, escritura residual, normalización, feed-forward y otra escritura. En Inkling, la lista puede volver a la misma capa con los mismos pesos y un estado distinto para atención o convolución. [CLI](../../../src/main.c) · [Compilador](../../../src/compile.c#L592) · [Lector](../../../src/frontend/model.c#L250) · [Composición](../../../src/frontend/compose.c#L318)

El importador identifica la receta del checkpoint antes de abrir los tensores. Lee la configuración una sola vez y reutiliza ese objeto para construir el grafo. La receta declara la disposición de los pesos y la regla de normalización de los pesos top-k del enrutador. Tanto la referencia como los operadores generados usan esa misma regla. Una familia nueva todavía necesita una receta para los aspectos que no se pueden deducir de la forma de los tensores.

### Verificar una capa de referencia a partir de los archivos de pesos

Un checkpoint puede repartir los pesos de una capa entre varios archivos. Para el decodificador de texto que ejecuta una vez cada capa almacenada, `c2si apply-layer --deps` lee la configuración, el índice y los encabezados verificados de los archivos. A partir del grafo determina qué tensores necesita. `c2si extract-shard` copia los bytes de esos tensores desde cada archivo de origen verificado y registra el SHA-256 del archivo y el del fragmento resultante. En esta etapa los valores conservan su tipo y sus dimensiones originales.

`apply-layer` recibe tanto los ID de los tokens como el estado residual de entrada en FP32. Una capa con embeddings por capa (PLE) usa los ID para buscar filas adicionales en su tabla. La salida es el estado que recibe la siguiente capa. En el modelo de prueba, los pesos de la segunda capa estaban repartidos entre dos archivos. Tras retirar los originales del directorio de prueba, los 16.384 bytes de salida correspondientes a ocho tokens coincidieron con la referencia del checkpoint completo.

Para evaluar la calidad, el embedding procesa los primeros siete ID de una fila de ocho. El octavo es el último token que se intenta predecir. Si cambia solo ese token, cambia la huella de la fila y el estado de entrada se mantiene idéntico. En esas siete posiciones, la primera capa produjo los mismos 14.336 bytes que la referencia del checkpoint completo. Los mismos ID y tokens objetivo acompañan al estado residual por las capas siguientes. [Formatos y comandos](../../spec.md) · [Prueba de comparación](../../../tests/check_layer_source.py)

Una segunda prueba siguió las mismas siete posiciones desde el embedding hasta la cuarta y última capa del modelo pequeño. Cada capa verificó el registro de la etapa anterior con `--after`. Los cuatro estados coincidieron byte por byte con los del checkpoint completo. La verificación también detectó un cambio en el último token que se intentaba predecir, aunque el embedding conservaba los mismos valores.

El `readout` final combina los flujos residuales y aplica la proyección de salida para evaluar el siguiente token. Usa los pesos que indica el grafo y la misma función de cálculo de `c2si score`. En tres filas del modelo pequeño, las pérdidas por fila y los aciertos del token más probable coincidieron en las 21 predicciones. Otra prueba comparó bit por bit los ID de los tokens más probables y los logaritmos de sus probabilidades. [Prueba del readout](../../../tests/test_bound_carry.c)

Una capa PLE puede leer las filas BF16 desde el mismo archivo de tablas que usa el ejecutable nativo. La implementación de referencia comprueba el índice con un registro vinculado al checkpoint de origen. Luego verifica cada bloque antes de convertir sus valores a FP32. En una prueba con dos capas y 37 tokens, cada capa leyó 98.304 bytes de su tabla de 148.480 bytes. Los 75.776 bytes del estado de salida coincidieron con la referencia en ambas capas. El contador mide los bytes lógicos solicitados e incluye las lecturas repetidas cuando grupos sucesivos de tokens usan el mismo bloque. [Pruebas de lectura y de corrupción de datos](../../../tests/check_layer_ple.py)

El compilador puede crear este archivo con `c2si export-ple` abriendo un solo archivo de pesos de origen a la vez. Copia los bytes BF16 a su posición definitiva antes de cerrar cada archivo. En la lectura final comprueba cada tramo contra los datos de origen y completa el índice de bloques. En la prueba con el modelo pequeño se entregaron los archivos en orden inverso y el resultado fue idéntico al de la exportación con todo el checkpoint abierto.

De forma predeterminada `lower-stages` clona la tabla BF16. `--ple-bits 4|6|8` reescribe todas las filas con una sola anchura. `--ple-bits mixed:BITS[:GROUP_ROWS[:MINWIDTH]]` elige una anchura para cada grupo de GROUP_ROWS filas consecutivas (4.096 de forma predeterminada). MINWIDTH es la anchura más baja que se ofrece: `4` de forma predeterminada, o bien `3` o `ternary`. También se ofrecen todas las anchuras superiores hasta INT8, en el orden ternaria, INT3, INT4, INT6, INT8. Una fila INT3 guarda una escala FP16 y muestras con signo de 3 bits, redondeadas al más cercano con empates al par. Una fila ternaria guarda una escala FP16 y, por cada muestra, uno de tres valores (menos la escala, cero o la escala), cinco muestras por byte, unos 1,6 bits por valor. El compilador elige la escala de una fila ternaria con cuatro pasadas que promedian los módulos por encima de la mitad de la escala. BITS es el número medio de bits almacenados por valor de la tabla que puede usar el archivo terminado, contando escalas, relleno de los grupos y mapa de anchuras, pero no el índice de bloques. Para cada fila el compilador mide el error de reconstrucción a cada anchura ofrecida a partir de los valores BF16 originales. La fila pesa las veces que las filas de calibración la tocan a través del hash, más uno, de modo que una fila nunca tocada igual cuenta. `--ple-ids SHA256:/IDS` entrega esas filas. Sin esa opción todas las filas pesan igual. Todos los grupos parten de la anchura más baja ofrecida. El compilador ordena las posibles subidas de anchura por error ponderado eliminado por byte, con empates por capa y grupo, y las aplica hasta que la siguiente superaría el presupuesto. Con las mismas entradas el plan y los bytes son idénticos, un presupuesto mayor nunca da un error ponderado mayor y un presupuesto por debajo del tamaño con todos los grupos en la anchura más baja falla con un mensaje que indica ese tamaño. BITS solo puede ser menor que 4 si se ofrece INT3 o ternaria. Cada capa empieza con un mapa de anchuras y guarda cada grupo en bloques completos a su anchura, así que el lector nativo sigue leyendo un bloque autenticado por fila. Las tablas escritas con una sola anchura y las mixtas que solo usan INT4, INT6 e INT8 no cambian. `apply-layer --ple-preview-mixed BITS[:GROUP_ROWS[:MINWIDTH]]` repite la búsqueda empaquetada con las filas que escribiría el mismo planificador cuando todas las filas pesan igual. Ningún checkpoint real ha producido una tabla mixta y no existe ninguna medición de calidad de las filas INT3 o ternarias con datos reales, por lo que su tamaño y su efecto en las predicciones no están medidos. [Prueba de la tabla mixta](../../../tests/test_ple_mixed.c)

### ¿Qué activaciones recibe la capa siguiente?

La evaluación del checkpoint y la calibración de pesos pasan tensores distintos por el mismo límite entre capas. Para evaluar una secuencia de ocho IDs, la referencia procesa siete posiciones y usa el octavo ID como objetivo de la última predicción. Para calibrar una capa, `quantize-layer` procesa las ocho posiciones. El calibrador habitual ajusta las proyecciones, empaqueta sus códigos y usa esos pesos para calcular el estado residual siguiente. Sustituir ese estado por el que producen los pesos originales cambiaría los datos de calibración de la capa siguiente.

Con el checkpoint de prueba del proveedor, tres secuencias de ocho IDs pasaron por el embedding y cuatro capas. Los códigos de cada matriz coincidieron byte por byte con los del calibrador habitual. También coincidieron los estados residuales FP32 entre capas y la cantidad de asignaciones a cada experto. La prueba incluye distintos anchos de bits para las proyecciones recurrentes y para los expertos. La etapa de mayor tamaño escribió 163.840 bytes de códigos. El archivo de códigos del calibrador habitual ocupó 688.128 bytes. Para calcular el uso de disco en producción también hay que contar los fragmentos, las activaciones y los archivos temporales.

Para reanudar el proceso se entrega el registro de la etapa anterior junto con su SHA-256. El registro identifica los fragmentos, el plan de anchos de bits, la secuencia de IDs, los criterios de calibración, los ajustes de la referencia y el estado de entrada. El compilador publica juntos los códigos, el nuevo estado y el registro después de verificarlos. La proyección final al vocabulario requiere una entrada distinta. El calibrador habitual estima el segundo momento a partir de las activaciones del checkpoint original en todas las posiciones de calibración. Para reproducirlo, `apply-layer --calibrate` procesa las secuencias completas con los pesos originales y `quantize-layer head` verifica y usa el último estado. En la prueba con tres secuencias, ese estado de 49.152 bytes produjo exactamente los mismos códigos que el calibrador habitual, en un archivo alineado de 32.768 bytes. El registro indica el intervalo exacto que corresponde copiar al preparar los pesos para el ejecutable. [Calibración por etapas](../../../src/quant/layer_stage.c) · [Prueba byte por byte](../../../tests/check_layer_quant.py)

### Cambiar la precisión de un modelo compilado por etapas

Se pueden comparar dos planes de bits antes de descargar fragmentos de pesos o iniciar la calibración.

```sh
c2si lower-stages "$layout" "$manifest_sha" --plan-reuse "$old_sha:$old_plan" "$new_sha:$new_plan"
```

`reuse_decoder_prefix_layers` cuenta las capas consecutivas que se pueden reutilizar desde la capa cero. Si cambia la precisión de un experto de la capa 12, se conservan las primeras 12 capas. Se ejecuta `quantize-layer` en la capa 12 con el registro guardado de la capa 11 y se usa cada registro nuevo para la siguiente capa. La cuantización de una capa modifica el estado residual y puede cambiar los expertos que se seleccionan más adelante. Si solo cambia la precisión de la proyección final, se conserva todo el decodificador y se vuelve a ajustar esa proyección con su estado BF16.

A `lower-stages --bits` se le entregan, en orden, los registros guardados y los nuevos. También se puede reanudar la evaluación con `apply-layer --packed` desde el estado guardado en ese mismo punto si coinciden las secuencias de evaluación, la máscara y los ajustes de PLE. Se vuelven a evaluar las capas afectadas y la proyección final. El plan indica la compatibilidad de las precisiones. Para reutilizar los archivos, el compilador también verifica el origen, el productor, los parámetros de calibración, las secuencias y la integridad de los datos. Los registros antiguos sin un hash del prefijo requieren el mismo hash del plan completo.

## 2. Ajustar los datos antes de generar código

El compilador tokeniza los corpus locales y mide el checkpoint original en filas reservadas para la validación. Otras filas guían la búsqueda y las de calibración muestran las activaciones que entran a cada proyección. Para Qwen denso, la sensibilidad estima el efecto de elegir entre 3 y 6 bits por matriz. `allocate_widths` usa esas estimaciones para repartir el presupuesto de espacio.

`--bits FILE` puede indicar los anchos directamente. La búsqueda densa guiada por calidad puede ensayar varios planes. Para MoE se requiere un objetivo de tamaño o un plan explícito, con la opción de asignar anchos por experto. [Decisiones del compilador](../../../src/compile.c) · [Evaluación](../../../src/eval/eval.c) · [Precisión mixta](weights/mixed-precision.md) · [Expertos](weights/experts.md)

`quantize_model` reúne los segundos momentos de las entradas y pasa el efecto de los pesos ya cuantizados a la calibración de las siguientes capas. Para la matriz query, el formato compacto rota las filas, escoge códigos enteros con GPTQ y ajusta escalas y desplazamientos. El runtime aplica la rotación correspondiente a cada activación nueva. La sensibilidad, la elección de ancho y el ajuste de la matriz se resuelven al compilar porque ya se dispone del checkpoint y los datos de calibración. Luego, `quality_score` ejecuta el candidato cuantizado en C sobre las filas de búsqueda. [Calibración](../../../src/quant/calibrate.c#L1486) · [GPTQ y corrección](../../../src/quant/quant.c) · [Puntuación](../../../src/eval/eval.c#L158)

## 3. Escribir el driver y ubicar los operandos

`lower` agrega la matriz query empaquetada a `weights.bin` y registra su ancho y desplazamiento en bytes en la tabla de la capa. `schedule.h` contiene constantes como `MODEL_WIDTH`, `MODEL_HEAD_WIDTH` y `OPERAND_BYTES`, junto con tablas de operandos, datos de rotación, el plan de lecturas anticipadas y las capacidades disponibles. `write_forward` escribe C en `forward.h` según el orden de las operaciones. Genera un bucle para el bloque denso repetido y llama a las funciones compartidas `norm_tokens`, `attention_layer` y `ffn_layer`. La normalización siguiente puede aplicar la escritura residual. El esquema omite los argumentos generados. [Lowering denso](../../../src/lower/lower.c#L591) · [Generación del forward](../../../src/lower/lower.c#L405)

```text
block_step
  per_token(step_embed)
  por cada capa
    norm_tokens
    attention_layer -> quant_multiply_many(Q, K, V)
    norm_tokens
    ffn_layer
  norm_tokens
  readout_rows, si se pidieron logits
```

El generador fija el orden de operaciones durante la compilación. Los kernels compartidos reciben los operandos y las dimensiones del programa generado y eligen el trabajo según la cantidad de tokens, la posición y el formato. Para Inkling, `lower_general` genera llamadas por tipo de bloque y una tabla `model_run` con la fila de pesos y el índice de estado de cada aplicación.

Los expertos ocupan bloques alineados de `weights.bin.experts`, ordenados para favorecer su permanencia en memoria. [Lowering general](../../../src/lower/general.c#L261) · [Escritura de expertos](../../../src/lower/lower.c#L108) · [Ensamblador y C](../hardware/assembly-and-c.md)

### Cómo una matriz pasa a ser un operando y su forma se convierte en código

Consideremos una proyección afín Q4 de 2.304 columnas. Los códigos de cuatro bits, las escalas ajustadas y los desplazamientos quedan en los datos de pesos. Con `MODELC_EMIT_Q4=1`, el C generado fija el ancho de los grupos, la distancia entre bloques y las direcciones relativas de las lecturas. Clang traduce las funciones intrínsecas en instrucciones como `USDOT`. Durante el decode, la CPU lee los coeficientes y los multiplica por la activación del token en curso. Varias matrices del mismo formato y ancho pueden llamar a esa función con desplazamientos distintos. Los pesos ternarios y las entradas con un plano residual siguen sus propias rutas. [Generación Q4](../../../src/lower/quant_emit.h) · [Comparación en el modelo real](../../measurements/evidence.md#retained-inkling-runtime-comparisons)

El compilador analiza el grafo antes de asignar memoria. Tres controladores con entradas independientes pueden agruparse en una llamada. Si el segundo lee la salida del primero, tiene que esperar a que esté disponible. Con `MODELC_MEMORY_PLAN=1`, el compilador identifica la última operación que lee cada fila temporal y puede reutilizar ese espacio más adelante. La caché KV y el estado del bucle viven más tiempo. En tiny Inkling, el conjunto de búferes temporales pasó de 16 a 13 con los mismos logits en el prompt y los mismos tokens greedy después de retroceder en el contexto. [Transformaciones del grafo](../../../src/lower/block_plan.c) · [Duración de los búferes](../../roadmap/compiler.md#cmp-memory-plan)

## 4. Enlazar, medir y verificar el binario

`runtime_link` pone los encabezados generados a disposición de Apple Clang para compilar `runtime/native.c` para macOS arm64. Los pesos principales quedan como datos de solo lectura en la sección Mach-O `__MODEL,__weights`. Una compilación compatible con Metal también incluye la biblioteca de shaders en `__TEXT,__metallib`. Con `--target host`, después del primer enlace, `tune` mide las opciones compatibles, como el número de hilos y las condiciones para cambiar de backend. El compilador incorpora los ajustes al plan y vuelve a enlazar. Un destino con nombre usa los valores de su perfil. La validación nativa sigue corriendo en la máquina local y requiere hardware compatible. Al atender una solicitud se pueden seleccionar backend, caché y modo de decodificación dentro de las capacidades del ejecutable. [Enlazador](../../../src/emit/link.c#L93) · [Ajuste local](../../../src/lower/tune.c#L1424) · [Fases del runtime](../runtime/decode-and-prefill.md)

Configura `MODELC_TMPDIR` con una carpeta existente para los archivos temporales de C2Si. Las herramientas de Apple conservan el `TMPDIR` heredado. Si `xcrun --find metal` devuelve un ejecutable que no inicia el compilador, configura `MODELC_METAL` con la ruta absoluta de un compilador Metal instalado y verificado. El archivo offline usa las herramientas de la misma cadena de compilación. La caché de ajuste verifica el contenido de la biblioteca que se pasa al enlazador. Es posible reutilizar los ajustes con los mismos bytes aunque cambie la carpeta temporal o la ruta del compilador. [Enlazador](../../../src/emit/link.c) · [Caché de ajuste](../../../src/lower/tune.c)

El puntaje nativo de búsqueda comprueba el acuerdo con el candidato en C. La validación nativa compara el procesamiento del prompt y la decodificación token por token con el checkpoint original. Revisa el código de salida y el informe JSON. Si el binario concuerda con el candidato en C, puede quedar en disco aunque falle la prueba de calidad.

Si la diferencia supera el límite de fidelidad, el compilador lo elimina. Las compilaciones densas medidas usaron paneles de evaluación separados. [Verificaciones](../../../src/compile.c#L869) · [Protocolo de medición](../measurements/protocol.md) · [Resultados medidos](../measurements/results.md)

## Inspeccionar los archivos generados

Ejecuta el ejemplo desde la raíz del repositorio cuando estén disponibles el compilador, el checkpoint y los corpus. `build/qwen-lowered` debe ser un directorio nuevo.

```sh
MODEL_DIR=data/models/qwen2.5-0.5b-instruct
build/c2si inspect "$MODEL_DIR"
build/c2si compile "$MODEL_DIR" -o build/qwen --target host --reduction 70 \
  --corpora data/corpora --keep-build build/qwen-lowered
build/qwen info
```

| Archivo | Qué contiene |
|---|---|
| `schedule.h` y `forward.h` | Constantes del modelo y del destino, desplazamientos, formatos y llamadas generadas. Se conservan con `--keep-build`. |
| `weights.bin` | Matrices empaquetadas y operandos auxiliares, como sesgos y parámetros de normalización. El archivo excluye los búferes de trabajo del compilador y el contenedor safetensors original. |
| `build/qwen` | Instrucciones nativas y pesos principales mapeados. Un MoE requiere además `OUTPUT.experts`. Los comandos que reciben identificadores cargan el modelo compilado sin el checkpoint principal. |
| `build/qwen.json` y copias del tokenizador | Anchos, resultados de calidad, hashes, ajustes y medidas disponibles. Si el binario concuerda con el candidato en C, se copian al lado los archivos disponibles de tokenización y plantilla. El chat requiere el tokenizador y los metadatos correspondientes. |

`build/c2si link build/qwen-lowered/schedule.h build/qwen-lowered/weights.bin build/qwen-relinked` reutiliza los operandos ajustados para cambiar solo el runtime. Otro checkpoint u otra elección de precisión requieren trabajo nuevo del compilador. El proceso nativo sigue asignando o ampliando el estado que depende de la solicitud, como la caché KV y las ranuras de expertos. [CLI y chat](../interfaces/cli-and-chat.md) · [Contexto y caché](../runtime/context-and-cache.md) · [Opciones de compilación](../../spec.md)

---

[Índice](../README.md) · [Anterior · La capa 8 de Inkling](../thesis/inkling.md) · [Siguiente · Precisión mixta](weights/mixed-precision.md)

## ¿Qué reproduce el lowering a partir de la caché?

En M4, C2Si reutilizó el plan de anchos y la caché completa de calibración de Inkling, regeneró los encabezados y enlazó un ejecutable nuevo. Los pesos del núcleo y de los expertos conservaron las huellas SHA-256 de la compilación original de 10,91 GB. El modelo mantuvo sus 48 visitas. Al compartir datos de solo lectura entre visitas repetidas, el compilador pasó de 48 a 36 filas almacenadas en la tabla de asociaciones. El lowering que usa solo la caché tardó 195,63 s, de los cuales 118,2 s se atribuyeron a leer la caché. Tras validar los registros, el proceso omitió 7.903.641.600 bytes de activaciones de calibración guardadas. El enlace tomó 18,85 s, incluidos 6,8 s en la fase del enlazador. El límite de compilación era de 4 GiB y el máximo de RSS muestreado fue de 1.949,58 MiB durante el enlace. Los tiempos cubren ambos comandos completos con esa caché. [Mediciones por fase](../../measurements/evidence.md#second-lowering-from-the-inkling-calibration-cache)

Se compararon el binario reenlazado con los encabezados guardados (A) y el binario con los encabezados nuevos (B). El código máquina en `__TEXT,__text` pasó de 557.932 a 470.480 bytes. La sección inicializada en cero `__bss` subió de 242.031.960 a 250.420.584 bytes, y `__common` se mantuvo en cero. El ejecutable quedó 82.016 bytes más pequeño. Esas cifras describen el paquete. Otra prueba a 6 GiB midió los búferes asignados por el runtime. En B, la asignación del compilador redujo el grupo de 15 a 14 búferes de filas (135 → 126 MiB), tanto con llamadas directas como con el intérprete. Entre A y B el grupo pasó de 144 a 126 MiB. El pico RSS del grupo de procesos al comparar los paquetes fue de 5.417,45 MiB. [Mach-O, encabezados y contadores de memoria](../../measurements/inkling-lowering-qualification.json)

Ambos binarios reprodujeron cinco filas archivadas de prefill y cinco de decode paso a paso del ejecutable original. La prueba completa de calidad corresponde al original. Con la misma continuación corta, ambos paquetes y las cuatro combinaciones de despacho y asignación obtuvieron las mismas sumas de comprobación de los logits. En los dos bloques ABBA, B tardó 76,11 y 20,45 ms más en prefill. En decode la diferencia cambió de signo (+8,69 y −6,04 ms). Los tiempos de decode de la matriz de cuatro bloques también variaron. La prueba confirma código máquina más pequeño, menos búferes asignados y paridad para estas entradas. Quedan por medir solicitudes largas y consumo de energía. Tras comprobar las copias retenidas, el controlador borró archivos temporales que sumaban 10.899.949.699 bytes lógicos. [Prueba de calidad](../../measurements/inkling-gate.json) · [Matriz y comparación de paquetes](../../measurements/evidence.md#second-lowering-from-the-inkling-calibration-cache)
