# Unidades de ejecución

[English](../../en/hardware/execution-units.md) · [Italiano](../../it/hardware/execution-units.md) · **Español VE**

El binario compilado requiere Arm I8MM para la ruta cuantizada con `USDOT`. Escoge entre CPU y Metal según las operaciones y los formatos del plan generado, las capacidades del equipo y la forma de la solicitud. `"$BIN" info` muestra las capacidades del binario. [Inicio y selección de ruta](../../../runtime/native.c), [compatibilidad con GPU](../../../src/lower/lower.c)

| Unidad | Función en C2Si |
| --- | --- |
| CPU y NEON | Productos de matrices empaquetadas, decodificación, prefill corto y manejo del estado. Los núcleos de rendimiento y eficiencia participan mediante el grupo de hilos de trabajo. |
| SME2 | Kernels de matrices y atención en compilaciones y equipos compatibles. Al procesar varios tokens, los operandos se pueden reutilizar entre carriles. La forma de los bloques, la precisión y el costo de conversión influyen en la selección y en el rendimiento. |
| GPU y Metal | Prefill con capas completas en GPU o repartido entre CPU y GPU para planes densos compatibles. Otras compilaciones compatibles pueden activar el prefill híbrido para ciertas operaciones. La CPU mantiene el estado. |
| Apple Neural Engine (ANE) | Pruebas con Core ML en `bench/ane`. El ejecutable de inferencia usa CPU y Metal actualmente. |

[Kernels CPU y SME](../../../runtime/tech/sme_fused.c), [host Metal](../../../runtime/metal.m), [experimento ANE](../../../bench/ane/ane_formats.py)

En las pruebas registradas en M4, tiny Qwen2 ejecutó prefill en GPU y prefill repartido entre CPU y GPU. Tiny Inkling ejecutó varias operaciones híbridas. Con cinco operaciones delegadas y 512 tokens, las medianas fueron **35,24 ms en CPU** y **150,83 ms en modo híbrido**, con las mismas puntuaciones en las filas evaluadas. La medición incluye el envío del trabajo y la sincronización. Falta la comparación con Inkling a tamaño real. [Resultados híbridos](../../measurements/evidence.md)

La evaluación de ANE midió el equivalente a 11,8 TFLOP/s en un solo producto de matrices con Core ML, a 256 tokens y con pesos int8 por canal. Los formatos probados con grupos de 64 pasaron a CPU. Esa prueba mide la viabilidad de los formatos de pesos. Aún quedan por medir la decodificación, la atención y MoE de punta a punta. [Mediciones de ANE](../../measurements/evidence.md), [fuente de la prueba FFN](../../../bench/ane/ane_ffn.py)
