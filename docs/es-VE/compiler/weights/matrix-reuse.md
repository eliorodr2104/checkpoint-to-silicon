# ¿Cuándo puede C2Si reutilizar una matriz?

[English](../../../en/compiler/weights/matrix-reuse.md) · [Italiano](../../../it/compiler/weights/matrix-reuse.md) · **Español VE**

Varias operaciones pueden leer la misma matriz almacenada. Sustituir dos matrices aprendidas por separado por una aproximación común es una intervención más profunda. Para ver la diferencia, conviene identificar primero qué comparte ya el checkpoint y luego examinar qué miden las pruebas estructurales.

## ¿Qué pesos compartidos ya llegan al ejecutable?

Cuando los pesos están ligados, la receta conecta la tabla de entrada y el cabezal de salida con el mismo tensor aprendido. El lowering les asigna un solo operando empaquetado. La tabla de entrada selecciona una fila y el cabezal proyecta el estado oculto contra las filas activas. Si `--languages en,it` reduce un cabezal separado, el lowering puede omitir las filas descartadas. Con pesos ligados, esas filas siguen disponibles para la tabla de entrada.

La prueba con el tokenizador de Inkling conservó 122.224 de 200.058 ID activos, entre ellos los 60 tokens especiales. Para medir tamaño y calidad hace falta compilar el modelo completo. [Vínculos de la receta](../../../../src/frontend/compose.c) · [Operando compartido](../../../../src/lower/general.c#L70) · [Lowering del cabezal](../../../../src/lower/lower.c#L553) · [Prueba del tokenizador](../../../measurements/evidence.md#small-fixtures-and-targeted-comparisons)

Inkling ya comparte pesos entre visitas. Su checkpoint almacena 24 capas y visita las capas 6–17 tres veces, para 48 aplicaciones por token. El código de ejecución hace referencia a los mismos pesos de la capa en cada visita. Cada visita conserva su lugar en el plan y su propio estado donde hace falta.

`--loop-passes` cambia el plan del candidato en los ciclos aprendidos compatibles. La referencia de calidad y de asignación de bits conserva el número original de pasadas. [Plan de aplicaciones](../../../../src/frontend/compose.c#L393) · [Configuración del candidato](../../../../src/compile.c#L534) · [Mediciones del checkpoint](../../../measurements/evidence.md#routed-weights-and-trained-loops)

El plan de ejecución también puede reutilizar una entrada o una copia transformada entre proyecciones. Las proyecciones agrupadas de atención conservan sus pesos aprendidos por separado. Cuando `--cache` recupera un segmento de calibración que sigue vigente, ahorra trabajo y emite los mismos pesos. En ambos casos las matrices entrenadas por separado siguen ocupando espacio. [Proyecciones de atención](../../../../runtime/tech/attention.c) · [Caché de calibración](../../../../src/quant/calibrate.c) · [Etapas del compilador](../pipeline.md)

## ¿Qué diferencia hay entre reutilizar una matriz y codificar su residuo?

`sensitivity_measure` prueba alternativas para matrices densas compatibles. La prueba de reutilización directa toma la matriz de la capa anterior que cumple la misma función y mide el error ponderado en la salida con las entradas de la capa actual. Así compara el costo estimado en KL por byte liberado con el de cambiar la precisión. Con `MODELC_SENSITIVITY_REPORT=1` el informe incluye esa relación como `shared_vs_bits`. [Prueba de reutilización](../../../../src/analysis/sensitivity.c#L151) · [Informe de reemplazos](../../../../src/compile.c#L367)

La prueba delta usa una base y un residuo. En `delta_ratio`, la base `B` es la matriz de la capa anterior para la misma función, ya decodificada a partir de la referencia cuantizada de 4 bits. Para cada fila, calcula un coeficiente `a` por mínimos cuadrados ponderados y lo redondea a FP16. Después cuantiza `W − aB` con la precisión de referencia y mide `aB + Q₄(W − aB)`. [Reconstrucción delta](../../../../src/analysis/sensitivity.c#L190)

La comparación usa la misma precisión para los coeficientes y deja fuera los dos bytes adicionales de escala por fila. Si `a` está cerca de cero, el residuo es casi `W` y el resultado puede empatar con la cuantización independiente sin aprovechar la base. [Prueba delta](../../../../src/analysis/sensitivity.c#L185)

## ¿Qué estima la prueba de bajo rango?

`low_rank_ratio` empieza con la cuantización real de menor precisión, 3 bits frente a una referencia de 4, y analiza el error `W − Q₃(W)`. Estima cuánto podría recuperar una corrección ideal de bajo rango en la métrica del momento de entrada a partir de la energía que queda en la cola de una SVD ponderada. Limita el rango al espacio liberado al bajar de 4 a 3 bits y cuenta dos factores FP16 a 2 bytes por elemento. Con una matriz densa de `1024 × 1024` se liberan 131.072 bytes de coeficientes, suficientes para rango 32 bajo ese cálculo. La prueba reporta la estimación. El grafo emitido conserva operandos cuantizados por separado. [Estimador de bajo rango](../../../../src/analysis/sensitivity.c#L232) · [Campos de sensibilidad](../../../../src/analysis/sensitivity.h)

En un estudio anterior con un modelo denso de 0,5 mil millones de parámetros, el mejor cociente de bajo rango fue **2,75×** el error de usar bits de forma habitual. En las proyecciones de valor, delta dio **entre 0,998× y 1,00×**, con coeficientes cercanos a cero para la base. Estos cocientes miden el error local de salida.

Los valores más bajos son mejores. La búsqueda C y el gate nativo son pruebas aparte. El código también mide eliminar una capa o podar parte de las neuronas FFN. En estas pruebas, el lowering conserva el grafo original. [Pruebas estructurales](../../../../src/analysis/sensitivity.c#L384) · [Informe y lowering](../../../../src/compile.c#L337)

## ¿C2Si aprendió nuevas formas de compartir pesos o fusionó expertos?

En un experimento anterior, las 24 capas de un modelo denso se emparejaron en 12 bloques compartidos, con estado por profundidad y correcciones de rango 32. El entrenamiento usó reconstrucción local y luego destilación a partir de las predicciones de referencia. Después de unos 2,05 millones de tokens de entrenamiento, la perplejidad seguía en **+81% en inglés y +217% en italiano** frente al original.

Ese fue un experimento de entrenamiento separado. `compile` usa los pesos compartidos del checkpoint, la calibración y el ajuste. En modelos densos, la opción `--reconstruct on` afina los encabezados y las ganancias de un bloque con los códigos fijos, y conserva el bloque como unidad independiente. [Reconstrucción densa](../../../../src/quant/block.c) · [Etapas del compilador](../pipeline.md)

El experimento de fusión compara las salidas de expertos para una muestra de tokens, alinea sus canales intermedios y mide el efecto de sustituir un experto por otro. El análisis vive en el código de expertos y en el programa de pruebas. El lowering sigue guardando por separado los bloques de los expertos que quedan.

La ruta P0 integrada retira un experto elegible y deja que el enrutador seleccione otro conjunto top-K. [Prueba de fusión](../../../../src/quant/experts.c#L589) · [Programa de pruebas](../../../../tests/test_moe_small.c) · [Requisitos y conteos de expertos](experts.md)

## Una reescritura que sí mueve un coeficiente

En una capa densa compatible, sea `u` la activación dividida por su raíz media cuadrática (RMS) y `g` la ganancia aprendida de cada canal. La siguiente proyección calcula `y = W (g ⊙ u)`. Multiplicar la columna `j` de `W` por `g[j]` da una matriz `W′` tal que `y = W′u` en aritmética exacta. Para la fila `[2, −1]`, las ganancias `[3, 0.5]` y la entrada normalizada `[1, 2]`, ambas formas dan 5. La fila transformada es `[6, −0.5]`.

En el código, `scale_columns` multiplica las columnas y `fold` deja las ganancias en uno. Todavía hay que dividir la activación de cada token por su RMS. La nueva fila tiene un rango distinto y el error al redondearla a pocos bits puede cambiar. `fold_norms` evalúa juntas las proyecciones que consumen la entrada (Q/K/V o gate/up) y acepta la reescritura cuando las estimaciones ponderadas de sensibilidad indican una mejora.

La asignación MoE habitual la omite porque el enrutador también usa la entrada normalizada. Aquí la información aprendida pasa de un operando numérico a otro antes del empaquetado. [Reescritura de columnas](../../../../src/reference/reference.c#L162) · [Decisión y proyecciones](../../../../src/compile.c#L222)

---

[Índice](../../README.md) · [Anterior · Asignación de expertos](experts.md) · [Siguiente · Prefill y decode](../../runtime/decode-and-prefill.md)
