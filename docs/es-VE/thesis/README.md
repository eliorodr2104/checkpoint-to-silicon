# Un compilador para un modelo y una máquina

[English](../../en/thesis/README.md) · [Italiano](../../it/thesis/README.md) · **Español VE**

## Tesis

Para la inferencia de un solo flujo en Apple Silicon, el compilador puede hacer competitiva la generación en CPU al reducir el tráfico de pesos dentro de un límite de calidad medido. El prefill y la decodificación ejecutan el mismo modelo con formas distintas. La unidad de ejecución se elige según la carga y el checkpoint. La evaluación debe cubrir el tamaño de los archivos que se entregan, la latencia por fase, el error de predicción, la energía y el costo de producir el binario.

## Por qué ayuda especializar el binario

Un decodificador denso lee buena parte de sus pesos para producir un token. Dividir los bytes transferidos entre el ancho de banda sostenido da el tiempo de transferencia. La latencia completa también incluye la atención, la sincronización y las operaciones cortas. En el prefill, un bloque de tokens del prompt usa la misma matriz y reparte su costo de lectura. SME y Metal pueden aprovechar su capacidad de cálculo matricial, según el costo de preparar los operandos y sincronizar las tareas. En un MoE, las lecturas dependen del token, de cuáles expertos están en memoria y de cuántas veces los visita el plan. Un bucle entrenado guarda una copia de la matriz y ejecuta el producto en cada visita. [Fases del runtime](../runtime/decode-and-prefill.md) · [Selección de hardware](../hardware/execution-units.md) · [Contexto y residencia](../runtime/context-and-cache.md)

El compilador aprovecha esas diferencias en dos puntos. La calibración reserva más bits donde un error en los pesos afecta las predicciones. El lowering fija el orden de las operaciones, los formatos y las dimensiones para que los kernels compartidos trabajen con los formatos elegidos. Los coeficientes empaquetados y las instrucciones generadas cumplen funciones distintas. Como comprimir puede alterar las predicciones, se mide la calidad frente al checkpoint con tokens reservados. La comparación entre nativo y candidato en C verifica aparte que el binario implemente ese cálculo. [Proceso de compilación](../compiler/pipeline.md) · [Transformación de los pesos](../compiler/weights/mixed-precision.md) · [Protocolo de calidad](../measurements/protocol.md)

## Qué respalda la evidencia

En la comparación con Qwen2.5-0.5B en M4, la decodificación en CPU sin propuestas fue más rápida que la configuración de Ollama con GPU que se probó. Ollama fue más rápido en el prefill de 512 tokens. En la comparación de energía entre nuestros backends, SME consumió menos por token de entrada que Metal a ese largo. La compilación densa de 1.5B también pasó las pruebas de calidad nativas en inglés e italiano. Esto establece un punto de funcionamiento en la máquina usada. Todavía falta comparar con Ollama a la misma calidad en ambos tamaños. [Resultados medidos](../measurements/results.md) · [Contabilidad de energía](../hardware/memory-and-energy.md)

Los resultados con MoE reales delimitan la tesis. En la compilación medida, Qwen3-30B-A3B pasó los cinco paneles de decodificación y excedió el límite de código en prefill. Inkling muestra que el tamaño total en disco y el conjunto de trabajo pueden ser distintos. Las visitas repetidas del bucle también pueden encarecer un token aun con pesos compactos. La muestra nativa y la evaluación del candidato en C cubren partes distintas de la validación. Un modelo puede caber en el presupuesto de pesos y aun así superar el límite de un panel o tardar más por las lecturas de expertos. [Pruebas de modelos](../measurements/results.md) · [Asignación de expertos](../compiler/weights/experts.md) · [Límites de compatibilidad](../support/matrix.md)

## Capítulos

1. [Compilador y formatos](../compiler/pipeline.md) sigue el checkpoint desde la medición de referencia hasta el enlace. [Precisión mixta](../compiler/weights/mixed-precision.md) y [expertos](../compiler/weights/experts.md) explican cómo cambian los operandos.
2. [Fases del runtime](../runtime/decode-and-prefill.md), [caché](../runtime/context-and-cache.md), [unidades de ejecución](../hardware/execution-units.md) y [ensamblador y C](../hardware/assembly-and-c.md) conectan el plan generado con las operaciones que se ejecutan.
3. [Memoria y energía](../hardware/memory-and-energy.md), [protocolo](../measurements/protocol.md) y [resultados](../measurements/results.md) definen y presentan las mediciones. La [investigación](../research/README.md) expone los límites observados de los métodos probados.
