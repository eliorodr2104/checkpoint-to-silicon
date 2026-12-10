# ¿Qué expertos usan menos bits?

[English](../../../en/compiler/weights/experts.md) · [Italiano](../../../it/compiler/weights/experts.md) · **Español VE**

Cada experto contiene las proyecciones gate, up y down. El enrutador decide cuándo usar ese grupo. La compresión puede cambiar tanto lo que calcula cada experto como el conjunto de expertos que interviene en la salida. Inkling permite observar ambos efectos.

## ¿Qué pesos sirven de referencia?

Inkling 2 Mini publica los expertos de 20 capas en NVFP4 y los de cuatro en MXFP8. `nvfp4_widen` multiplica cada código E2M1 por la escala E4M3 de su grupo de 16 coeficientes y por un factor del experto (`amax / denominador`). `mxfp8_widen` multiplica los valores E4M3 por `2^(byte_escala − 127)` en grupos de 32. `stacked_expert` separa las filas intercaladas de gate y up y lee down aparte.

El punto de partida son los coeficientes publicados después de decodificarlos. La referencia C habitual usa activaciones en punto flotante. Las medidas de calidad se comparan con esa ejecución del checkpoint publicado. [Decodificador de origen](../../../../src/frontend/nvfp4.c) · [Referencia C](../../../../src/reference/inkling.c) · [Precisión mixta](mixed-precision.md)

## ¿Qué miden el enrutamiento y la calibración?

Inkling selecciona ocho de 128 expertos en cada aplicación de MoE. En un MoE convencional con expertos por demanda, `weighted_moment` usa las entradas enviadas al experto. Pondera cada una con su contribución del enrutamiento elevada a un exponente (1 por defecto). `shrink` combina la estimación con un promedio común (4.096 tokens por defecto). Gate y up reciben la entrada del enrutador.

Down usa el resultado intermedio con la compuerta aplicada. En Inkling, las visitas a una misma capa almacenada comparten el momento de entrada para gate y up. Down se ajusta con la identidad como momento. Esas estadísticas ayudan a ajustar las tres matrices a la precisión elegida. [Ajuste de expertos por demanda](../../../../src/quant/experts.c#L69) · [Ajuste de expertos en el ciclo](../../../../src/quant/calibrate.c#L1056)

Por separado, la sensibilidad estima un costo por experto y precisión. Un coeficiente por capa relaciona el error ponderado en la salida con la divergencia KL de un conjunto reservado. La KL mide cuánto difieren las distribuciones de tokens. `unit_options` entrega ese costo estimado y el tamaño redondeado a 16 KiB al asignador.

Un experto poco frecuente puede conservar más bits si es sensible. En la asignación automática de MoE el cabezal y la tabla de entrada separada compiten a 3 o 4 bits. Las demás proyecciones cuantizadas ajenas a los expertos usan 4 bits. [Costos y requisitos](../../../../src/analysis/moe.c#L69) · [Protocolo de medición](../../measurements/protocol.md)

## ¿Cómo se protege un dominio con el mismo presupuesto?

Con `--domain-alloc on`, una nueva medición de sensibilidad MoE acumula por separado el error cuadrático de salida de cada precisión candidata para inglés, italiano, código, matemáticas y razonamiento. Si se conserva el experto, cada token contribuye en proporción al cuadrado de su peso de enrutamiento. Para evaluar la poda se compara la mezcla original con la que resulta al incorporar al experto de reemplazo. Inkling suma los aportes de todas las visitas al mismo experto almacenado. El cálculo aprovecha las salidas ya disponibles para medir la sensibilidad global.

Si un dominio activó pocas veces a un experto, su estimación local es incierta. El asignador la combina con la estimación global y le da a esta última el peso de ocho asignaciones previas. Prueba después un plan de precisiones por dominio, mantiene fijos los pesos del núcleo y respeta el presupuesto inicial de las matrices. Solo conserva un cambio si baja el costo previsto para el dominio más afectado. Con una tabla anterior que carece de mediciones compatibles, usa la frecuencia de enrutamiento como aproximación. El plan indica cuántas precisiones tienen mediciones. La búsqueda y la evaluación independiente de perplejidad en el ejecutable permiten verificar si la mejora prevista se refleja en el modelo completo. [Asignador](../../../../src/analysis/moe.c) · [Prueba con el mismo número de bytes](../../../../tests/test_domain_alloc.c)

## ¿Puede reanudarse una medición interrumpida?

Con `--sensitivity FILE`, `bits` o `compile` sobre un MoE con enrutamiento mide una capa a la vez. Imprime una línea por capa con las capas hechas, el tiempo transcurrido y una estimación del tiempo restante, y una línea al comenzar el pase de referencia, el recorrido de capas y las pruebas de calidad. Cuando termina una capa, el compilador escribe en `FILE.partial/` los errores de sus expertos, los pares de proyecciones, los conteos de enrutamiento y las tablas por dominio, junto con los códigos guardados para las pruebas. Cada archivo se escribe con un nombre temporal y luego se renombra. Cada uno lleva una clave construida con los hashes del checkpoint, la versión de la tabla, las filas de calibración, el peso y el prior, y los ajustes que cambian los números (reajuste del enrutador, precisiones bajas, proyecciones, ancla de cuatro bits, etiquetas de dominio). Los tokens principales del maestro sobre las filas de control se guardan igual.

Tras una detención, el mismo comando restaura cada capa cuyos archivos resulten válidos. Repite el acarreo en precisión completa a través de esas capas sin medirlas y mide las demás. Un archivo con otra clave, dañado o truncado se ignora y su capa se mide de nuevo. La medición de una capa lee solo ese acarreo y sus propios tokens, así que ninguna capa depende de cómo se cuantizó otra, y la tabla, el archivo auxiliar y el plan salen idénticos byte a byte a los de una ejecución sin interrupciones. El directorio se borra cuando se escribe la tabla.

La repetición sigue ejecutando los expertos en precisión completa de las capas restauradas, y las pruebas de calidad posteriores al recorrido siempre se repiten. Las composiciones en bucle (Inkling) miden una capa almacenada en varias visitas y no guardan resultados parciales. `MODELC_TEST_STOP_AFTER_LAYER=N` termina el proceso después de guardar la capa N; existe solo para la regresión. [Resultados parciales](../../../../src/analysis/moe.c) · [Regresión de reanudación](../../../../tests/check_bits_resume.py)

## ¿Cuándo se pueden elegir P0 y T1?

`MODELC_MOE_LOW` vale `0` por defecto. `1` ofrece P0, `2` ofrece T1 y `3` ofrece ambos. Cada opción necesita una estimación de sensibilidad. Las posiciones del orden de frecuencia empiezan en cero y se basan en cuántas veces el enrutador de referencia eligió a cada experto de la capa. Si hay empate, se ordenan por ID. El asignador decide entre las precisiones disponibles según el presupuesto. [Configuración de compilación](../../../../src/compile.c#L106) · [Asignación](../../../../src/analysis/moe.c#L80)

| Formato | Requisitos automáticos y representación en el runtime |
| --- | --- |
| 2/3/4 bits | Las opciones habituales usan la misma precisión en gate, up y down de un experto. |
| P0, poda | Protege de la poda automática las posiciones `0..K−1`. El experto podado carece de bloque de pesos y su entrada es `{0, 0}`. El enrutador lo excluye antes del top-K. Inkling usa el sesgo para elegir y después normaliza los puntajes sigmoid sin sesgo de los elegidos y les aplica la escala de enrutamiento. |
| T1, ternario | Se ofrece después del prefijo residente estimado. Con el valor predeterminado de 3 GiB de `MODELC_MOE_PREFIX`, 24 capas de Inkling y 3.244.032 bytes por experto alineado de 3 bits, se puede usar desde `floor(3 GiB / (24 × 3.244.032 B)) = 41`. El archivo guarda códigos de tres valores. Al leerlos del nivel frío, se expanden a códigos de 2 bits para el cálculo. |

Ese prefijo es una estimación para el plan de bits. `write_experts` ordena los bloques restantes según las selecciones del candidato durante la calibración y alterna las capas por cada puesto del orden de frecuencia. El presupuesto durante la ejecución determina qué bloques permanecen en memoria.

`MODEL_SKIP` aplica una política aproximada diferente para las selecciones que no están en memoria. Una tabla `experts` explícita puede elegir formatos directamente. Debe conservar suficientes expertos para el top-K de cada capa. [Disposición de los pesos](../../../../src/lower/lower.c#L95) · [Enrutamiento nativo](../../../../runtime/tech/moe.c) · [Lectura del nivel frío](../../../../runtime/native.c#L2526)

## ¿Cómo cabe un bloque ternario en el archivo?

Los códigos T1 `0`, `1` y `2` representan `−s`, `0` y `+s`, con `s` igual a la unidad de fila por el byte de escala del grupo. Con `s = 0,125`, los códigos `0, 2, 1, 0, 2` significan `−0,125, +0,125, 0, −0,125, +0,125`. En base tres forman el número 65. `t1_pack` guarda `ceil(256 × 65 / 243) = 69` para esos cinco dígitos ternarios, tal como los espera el decodificador vectorial. [Codificación de los dígitos ternarios](../../../../src/quant/quant.c#L1260)

Un grupo de 4 × 64 coeficientes usa 52 bytes de dígitos ternarios y cuatro de escalas. Las cuatro unidades de fila en FP16 suman 8 bytes una sola vez por bloque. El lector recupera los bytes de cero con el valor fijo `2` y expande los códigos al grupo habitual de 72 bytes de 2 bits. [Empaquetado y decodificación escalar](../../../../src/quant/quant.c#L1248) · [Decodificador nativo](../../../../runtime/native.c#L2329) · [Prueba de ida y vuelta](../../../../tests/test_moe_small.c)

## ¿Qué eligió la compilación de Inkling de 10,91 GB?

El plan conservado de la compilación de 4 GiB, antes del ajuste final en el equipo, emitió **237 P0**, **267 T1**, **233 a 2 bits**, **952 a 3 bits** y **1.383 a 4 bits**. Son 3.072 posiciones de experto en las capas almacenadas, con 2.835 sin podar. El archivo de expertos ocupa 9.951.903.744 bytes. Los pesos principales y los de los expertos suman 10.899.679.488 bytes.

El primer ejecutable enlazado y el archivo de expertos suman 10.907.837.344 bytes. La compilación ofreció ambas precisiones bajas, reutilizó la sensibilidad y dejó desactivado el reajuste del enrutador. [Mediciones de compilación](../../../measurements/evidence.md#compilation-with-constrained-memory) · [Transformación de pesos](../../../design/weight-transforms.md)

Para una compilación conservada con `--keep-build DIR`, cuenta los bits en `schedule.h`. Cada par tiene la forma `{offset, bits}` y el valor `0` cuenta una posición podada. El informe de una compilación terminada también contiene `expert_width_counts` y `experts` por capa. [Generación del plan](../../../../src/lower/lower.c#L162) · [Generación del informe](../../../../src/compile.c#L434)

```sh
python3 - DIR/schedule.h <<'PY'
from collections import Counter
from pathlib import Path
import re
import sys

text = Path(sys.argv[1]).read_text()
table = text.split('model_experts[MODEL_LAYERS][MODEL_EXPERTS] = {', 1)[1].split('};', 1)[0]
widths = map(int, re.findall(r'\{\s*\d+\s*,\s*(\d+)\s*\}', table))
print(dict(sorted(Counter(widths).items())))
PY
```

En una prueba anterior de la capa 8 real, el cuarto de expertos menos usados dio una KL de aproximadamente 0,0027 con 2 bits, 0,0028 con T1 y 0,0038 con P0. El conteo de arriba sí corresponde a un candidato completo.

En sus 90 filas de búsqueda C, la perplejidad de código subió 5,531%, por encima del umbral de 5%. La calidad de prefill y decode nativos del modelo completo tiene un gate aparte. [Prueba por capa y resultados de compilación](../../../measurements/evidence.md) · [Estado del gate nativo](../../../roadmap/inkling.md#ink-gate)

## ¿Qué cambia al reajustar el enrutador?

El MoE convencional por demanda lo activa por defecto. Inkling permite activarlo con `MODELC_MOE_REFIT=1`. El ajuste empareja activaciones cuantizadas del candidato con los logits del enrutador de referencia y calcula un solo enrutador compartido por capa mediante regresión ridge. El lowering guarda el enrutador ajustado en BF16 y conserva el sesgo de selección aparte. La compilación de 4 GiB usó el enrutador del checkpoint. [Ajuste y objetivos](../../../../src/quant/calibrate.c) · [Regresión del enrutador](../../../../src/quant/experts.c) · [Lowering](../../../../src/lower/general.c#L91)

En el modelo pequeño de ancho 64, redondear a FP16 la lectura nativa del embedding reprodujo los 24.064 valores de la referencia C. Con entradas idénticas, la primera normalización RMS ponderada difirió como máximo en 7,15×10⁻⁷. La primera proyección Q coincidió bit a bit con un recálculo escalar de los productos enteros y los planos residuales nativos. Las 111 diferencias entre 6.016 asignaciones reaparecieron al pasarle al enrutador C las dos entradas distintas producidas antes de esa operación. Con la misma entrada se eligieron los mismos expertos. El redondeo acercó a cero la diferencia media de NLL, pero elevó la mediana de la diferencia absoluta por fila de 0,003751 a 0,006844 nat/token, por encima del criterio de 0,002. Se mantiene la lectura nativa original. [Lectura en C](../../../../src/quant/quant.c) · [Lectura nativa](../../../../runtime/native.c) · [Reproducción del enrutamiento](../../../../tests/test_inkling_native.c)

## ¿Un experto puede usar dos precisiones?

En un experto con compuerta, gate y up proyectan la misma entrada. El runtime combina sus resultados antes de aplicar la proyección down. La versión 1 del formato conserva el mismo ancho afín para gate y up y permite asignarle otro a down. Con `{"gate":3,"up":3,"down":4}` cada peso de down recibe un bit adicional. El plan declara `"expert_projection_version":1`. Los expertos uniformes conservan el descriptor escalar. El cargador revisa los tensores de los expertos en la composición. Acepta tanto gate y up apilados en los formatos compatibles como tres matrices alineadas y separadas con un enrutador softmax. En este último caso, el evaluador C encuentra down después de dos matrices comprimidas con el ancho de gate y la descomprime con su propio ancho. Un experto mixto se ejecuta en NEON o SME, cada matriz con su propio ancho, y no usa la ruta Metal. Los demás conservan los backends compatibles. [Formato](../../../../runtime/expert_format.h) · [Ejemplo](../../../../tests/fixtures/tiny-inkling2-projection.json)

El bloque de pesos contiene las tres proyecciones y está alineado a 16 KiB. Al cambiar un bit, el tamaño del archivo puede quedar igual o crecer una unidad completa de alineación. Las opciones `--domain-alloc candidates --projection-candidates on` de `c2si bits`, con un checkpoint y un presupuesto, proponen alternativas que ocupan los mismos bytes que el plan de referencia. La diferencia medida entre dos anchos escalares en un dominio indica *dónde probar* el cambio. Un segundo experto puede ceder un bit de down para compensar el aumento del primero. El efecto sobre la calidad de cada proyección se determina evaluando los candidatos. [Generación de candidatos](../../../../src/analysis/moe.c) · [Pruebas de dominio y alineación](../../../../tests/test_domain_alloc.c)

El asignador también puede elegir por sí mismo estas precisiones mixtas. Si el modelo acepta precisiones por proyección, ofrece doce opciones más por experto: gate y up con *a* bits y down con *b* bits, con *a* ≠ *b* entre 2, 3 y 4, y seis con una matriz ternaria, es decir, gate y up ternarios con down de 2, 3 o 4 bits, o gate y up de 2, 3 o 4 bits con down ternario. `MODELC_MOE_PROJECTION=0` las desactiva; solo vienen activas por defecto en los modelos que aceptan el formato versión 1. La medición de sensibilidad cuantiza cada matriz una vez por precisión. Luego repite el experto sobre los tokens enrutados para cada par, con esas matrices, con el mismo peso de enrutamiento al cuadrado y la misma separación por dominio. Eso añade doce productos de down por experto y ninguna cuantización nueva. Cada opción cuesta su error previsto y los bytes de su extensión alineada. Cuando se usan los errores por dominio, una opción mixta se ofrece para un experto solo si todos los dominios que lo activan tienen un error medido para ese par, y sigue valiendo la prueba habitual del dominio más afectado. La poda sigue siendo por experto completo. Un par ternario se ofrece en las mismas condiciones que el ternario de experto completo: `MODELC_MOE_LOW` lo permite y el experto no está entre los que conservaría el prefijo mapeado. El costo de los pares usa el momento de down del experto en precisión completa, igual que las precisiones escalares. El plan lista cada experto mixto en `projection_choices` con los bytes que ahorra frente a la precisión escalar más estrecha de igual error, su error frente a la precisión escalar más ancha de igual tamaño y su dominio peor. La tabla de pares se guarda en la caché de sensibilidad (versión 5) y en el archivo de errores por dominio. Los archivos anteriores se miden de nuevo. [Medición de los pares](../../../../src/quant/experts.c) · [Asignación y explicación](../../../../src/analysis/moe.c) · [Regresión](../../../../tests/test_domain_alloc.c)

Un plan con al menos una matriz ternaria lleva `"expert_projection_version": 2`; los planes sin ninguna se quedan en la versión 1 e idénticos byte a byte, y un plan versión 1 que nombre una proyección ternaria se rechaza. En el archivo de expertos una matriz ternaria se guarda en base 3, cinco dígitos ternarios por byte, y las otras matrices del mismo experto conservan su formato ordinario; cada extensión sigue alineada a 16 KiB. El runtime expande las matrices ternarias al formato de cálculo de dos bits dentro del slot, así que el slot se dimensiona para el experto expandido, y un experto con alguna matriz ternaria nunca cuenta en el prefijo mapeado. Estos expertos usan NEON o SME, no Metal. [Formato](../../../../runtime/expert_format.h) · [Lowering](../../../../src/lower/lower.c) · [Prueba de expansión](../../../../tests/test_expert_unpack.c)

El ejecutable verifica un registro de formato de 40 bytes en el mismo archivo del que lee los expertos. Si hay espacio de alineación disponible, el registro ocupa ese espacio. Si hace falta otra página de 16 KiB, se descarta la alternativa cuando excede el presupuesto acordado. El registro identifica el formato. El informe de compilación también guarda una huella independiente de todos los pesos.

En el modelo pequeño con bucle se modificaron ocho de 64 expertos y el archivo completo siguió ocupando 1.048.576 bytes. En NEON, los pesos residentes y los cargados bajo demanda dieron el mismo puntaje. En 376 predicciones sintéticas la diferencia con C fue de −0,018683 nat/token, o −0,003545 con los planos residuales de las activaciones. CPU+SME con la precisión predeterminada llegó a −0,019888, dentro del límite de 0,025; era −0,026496 cuando los expertos mixtos aún usaban NEON. Con operandos SME int8 y planos residuales la diferencia de SME pasó de −0,008219 a −0,023392, también dentro del límite. Estas pruebas verifican el formato, la selección del kernel y su cálculo. La aceptación del plan todavía requiere compararlo con el checkpoint en los cinco dominios independientes. [Prueba nativa](../../../../tests/test_table_native.c) · [CMP-DOMAIN-ALLOC](../../../roadmap/compiler.md#cmp-domain-alloc)

En la prueba pequeña de Qwen3 MoE, los 16 expertos usaron anchos distintos para gate/up y down. El archivo de expertos ocupó 786.432 bytes, incluida la alineación. La mayor diferencia de NLL entre C y el ejecutable en inglés e italiano fue de 0,000580 nat/token. El prefill y la decodificación paso a paso dieron el mismo puntaje sobre la misma secuencia. Los puntajes y los tokens generados en modo greedy coincidieron con tres presupuestos de memoria para los expertos. [Qwen3 MoE](../../../../tests/test_moe_native.c)

### ¿Qué ocurrió con el modelo Inkling completo?

C2Si redistribuyó bits entre las proyecciones de salida de dos expertos y volvió a calibrar los pesos de las capas siguientes. Ambos planes ocuparon 10.899.679.488 bytes en pesos empaquetados. En las 90 secuencias usadas para la selección, el nuevo plan redujo la perplejidad en código un 0,453% frente al plan escalar.

En una evaluación independiente con 64 secuencias de código de 512 tokens, la perplejidad durante el prefill aumentó un 4,827% con el plan escalar y un 5,053% con el nuevo plan frente al checkpoint publicado. El límite por dominio era del 5%. El plan escalar pasó las diez pruebas de dominio y modo de ejecución. El plan para código quedó descartado antes de comparar la velocidad de ambos. [Comparación durante la selección](../../../measurements/inkling-projection-search.json) · [Evaluación independiente](../../../measurements/inkling-projection-gate.json)

---

[Índice](../../README.md) · [Anterior · Precisión mixta](mixed-precision.md) · [Siguiente · Reutilización de matrices](matrix-reuse.md)
