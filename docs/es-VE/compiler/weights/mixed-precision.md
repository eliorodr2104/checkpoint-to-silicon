# Qué pasa con un peso

[English](../../../en/compiler/weights/mixed-precision.md) · [Italiano](../../../it/compiler/weights/mixed-precision.md) · **Español VE**

Un checkpoint contiene matrices, parámetros aprendidos de menor tamaño y una configuración. La receta identifica sus funciones. En un modelo denso, el asignador automático puede elegir 3, 4, 5 o 6 bits por matriz. Para un experto enrutado suele elegir 2, 3 o 4 bits para el conjunto de sus proyecciones. «4 bits» describe los coeficientes almacenados. Las escalas, los desplazamientos, el relleno, los demás parámetros y el ejecutable también ocupan espacio.

## El recorrido de una proyección

1. La calibración mide las entradas de la proyección. Un error en una dirección con mucha influencia sobre la salida puede pesar más que otro de magnitud similar.
2. En las matrices compatibles se rotan las filas de los pesos mediante una transformada de Hadamard por bloques con signos. Durante la inferencia se aplica la transformación correspondiente a la entrada. El cambio de base distribuye los coeficientes de gran magnitud antes del redondeo.
3. GPTQ elige códigos enteros pequeños y propaga el efecto del redondeo hacia las columnas pendientes. Con los códigos fijos, el compilador afina las escalas y los desplazamientos. En el formato compacto, cada grupo abarca 64 columnas y cuatro filas comparten un bloque. La rutina usa esas escalas y desplazamientos mientras calcula el producto.
4. El compilador registra dónde empieza el bloque y qué rutina puede leerlo. Si la tabla de entrada y la proyección de salida comparten pesos, también comparten la matriz empaquetada. Una tabla de entrada independiente usa una calibración adecuada para consultar filas por índice. Las matrices densas compatibles también pueden usar tablas de niveles aprendidos al activar `MODELC_TABLE=1`.

## Qué transformaciones llegan al ejecutable

Cuando la medición lo justifica, el compilador puede incorporar la ganancia de una RMSNorm densa en la siguiente proyección. En Inkling, los parámetros aprendidos del enrutador, la convolución y el control de conexiones residuales conservan representaciones propias en BF16 o en punto flotante. Las capas que el modelo aprendió a repetir se guardan una sola vez. La sustitución de matrices entre capas y la factorización de bajo rango con un residuo se han evaluado en pruebas de sensibilidad. La fusión general de expertos entrenados sigue siendo una propuesta de investigación. El plan de ejecución y el código que llama las operaciones se convierten en instrucciones. Los coeficientes empaquetados quedan en la sección de datos de los pesos.

[Cuantizador y formato](../../../../src/quant/quant.c) · [Calibración](../../../../src/quant/calibrate.c) · [Pruebas de sensibilidad](../../../../src/analysis/sensitivity.c) · [Formatos y transformación de pesos](../../../design/weight-transforms.md)
