# ¿Qué le pasa a un peso?

[English](../../../en/compiler/weights/mixed-precision.md) · [Italiano](../../../it/compiler/weights/mixed-precision.md) · **Español VE**

Sigamos una fila de salida de una proyección. El compilador tiene que decidir cuántos bits asignarle, cómo codificarla y cómo recuperará el runtime su aporte a un token. Son tres decisiones distintas.

## ¿Qué elige el compilador?

La receta identifica las matrices, los parámetros aprendidos más pequeños y los pesos compartidos del checkpoint. En un modelo denso, la asignación automática ofrece matrices compactas de 3, 4, 5 y 6 bits. En un MoE, normalmente ofrece 2, 3 o 4 bits para las tres proyecciones de un experto juntas.

Los 4 bits describen el código de un coeficiente. También ocupan espacio las escalas, los desplazamientos, los encabezados de fila, la alineación de los expertos y el ejecutable. [Recetas](../../../../src/frontend/recipes.c) · [Formatos empaquetados](../../../../src/quant/quant.h) · [Bits de los expertos](experts.md)

El análisis de sensibilidad de un modelo denso mide cómo cambia la predicción al sustituir una matriz sobre datos reservados. Puede estimar otras precisiones a partir de una referencia de 4 bits y del error ponderado de salida. El asignador combina el costo de calidad estimado con un precio por byte, sube el precio hasta ajustarse al presupuesto y gasta el espacio sobrante donde más mejora se obtiene por byte. [Sensibilidad y referencia de 4 bits](../../../../src/analysis/sensitivity.c#L307) · [Asignación](../../../../src/quant/quant.c#L1438)

`--bits` permite indicar las precisiones. El formato compacto admite 2, 3, 4, 5, 6 y 8 bits para dimensiones compatibles. `MODELC_TABLE=1` también ofrece tablas de 3 y 4 bits en la asignación automática densa. Los códigos de una matriz indexan una tabla de niveles aprendidos y cada fila multiplica esos niveles por su unidad FP16. [Informe y CLI](../../../../src/compile.c)

## ¿Cómo se ajusta una proyección?

1. **Recoge sus entradas.** `second_moment` calcula el promedio de los productos externos `H = promedio(x xᵀ)`. Para un error `e` en una fila, `e H eᵀ` da el error cuadrático medio de salida para esas entradas. En la calibración secuencial, las operaciones siguientes reciben la salida de los pesos ya cuantizados. Para el cabezal de salida se usan los estados ocultos finales de la referencia. Una tabla de entrada independiente usa la identidad como segundo momento porque sus entradas originales tienen un solo 1. Si ambas funciones comparten pesos, usan una sola matriz empaquetada. [Segundo momento](../../../../src/quant/quant.c#L1101) · [Calibración secuencial y cabezal](../../../../src/quant/calibrate.c) · [Reutilización de pesos](matrix-reuse.md)
2. **Cambia de base.** `rotation_make` crea una transformada de Hadamard normalizada, por bloques y con signos. El cuantizador rota las filas de los pesos y el momento de las entradas. El runtime transforma las entradas a las proyecciones de la misma manera. Con aritmética exacta, rotar ambos lados conserva el producto. Redondear los pesos rotados produce una aproximación distinta y reparte los coeficientes grandes dentro del bloque. [Rotación y preparación](../../../../src/quant/quant.c#L21) · [Proyecciones en el runtime](../../../../runtime/native.c)
3. **Elige los códigos y afina sus rejillas.** `gptq` usa el momento regularizado de las entradas para propagar el error de redondeo hacia las columnas pendientes. `repair` ajusta las escalas y los desplazamientos con los códigos enteros fijos y conserva el ajuste si reduce el error después de redondear los encabezados. La referencia C cuantizada decodifica, deshace la rotación de los pesos y redondea los valores a FP16. Los productos nativos leen los códigos empaquetados. [GPTQ y ajuste](../../../../src/quant/quant.c#L429) · [Decodificación de referencia](../../../../src/quant/quant.c#L738)

## ¿Cómo se recupera un número a partir de los bytes?

Cada grupo compacto abarca 64 columnas y el formato junta cuatro filas en un bloque. Cada fila tiene una unidad FP16 y cada grupo de esa fila tiene un byte de escala sin signo y un byte de cero con signo. `pack_matrix` guarda los encabezados y los códigos.

En la base rotada, el valor matemático es `(código − 0,5 × byte_cero) × (unidad_fp16_fila × byte_escala)`. Con unidad `1/64`, escala `8`, cero `3` y código `5`, resulta `(5 − 1,5) / 8 = 0,4375`. [Decodificación](../../../../src/quant/quant.c#L1215)

En un bloque de 4 bits, un grupo de cuatro filas contiene 128 bytes de códigos y 8 de encabezados. Las cuatro unidades FP16 añaden 8 bytes una sola vez, compartidos entre los grupos de columnas. [Empaquetado](../../../../src/quant/quant.c#L1141)

## ¿Qué deciden el plan de ejecución y las pruebas de calidad?

La asignación elige el formato y GPTQ lo ajusta a las entradas. El lowering registra los desplazamientos y formatos y genera el código del forward. El runtime puede elegir rutas compatibles de NEON, SME o Metal y la precisión de las entradas. Los coeficientes empaquetados quedan en la sección de datos de los pesos.

Los formatos KV y la precisión de las activaciones o la acumulación son independientes de los bits del coeficiente almacenado. [Lowering](../../../../src/lower/general.c) · [Etapas del compilador](../pipeline.md) · [Rutas de ejecución](../../runtime/decode-and-prefill.md)

En capas densas compatibles, la sensibilidad puede escoger incorporar las ganancias de RMSNorm en las proyecciones siguientes. Inkling conserva en BF16 las matrices del enrutador y los controladores, y en punto flotante las normas, el sesgo del enrutador y los coeficientes de convolución. Los ciclos aprendidos comparten los pesos de las visitas a una misma capa. Sustituir o factorizar matrices entre capas sigue en evaluación.

La búsqueda C evalúa el candidato. El gate nativo prueba el binario enlazado y reporta por separado la cobertura de prefill y decode. [Incorporación de ganancias](../../../../src/compile.c#L222) · [Representación de parámetros en Inkling](../../../../src/lower/general.c#L40) · [Reutilización y experimentos](matrix-reuse.md) · [Protocolo de medición](../../measurements/protocol.md) · [Notas técnicas](../../../design/weight-transforms.md)

---

[Índice](../../README.md) · [Anterior · La compilación](../pipeline.md) · [Siguiente · Asignación de expertos](experts.md)
