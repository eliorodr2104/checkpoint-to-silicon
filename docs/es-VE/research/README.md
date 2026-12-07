# Preguntas y resultados de investigación

[English](../../en/research/README.md) · [Italiano](../../it/research/README.md) · **Español VE**

Para medir los compromisos del compilador, primero fija la secuencia de entrada y el criterio de calidad. Luego identifica la etapa y el hardware. El capítulo de resultados presenta los números y su alcance. Los artículos publicados explican el método y las pruebas del proyecto muestran cómo funciona esta implementación. [Protocolo de medición](../measurements/protocol.md) · [Resultados medidos](../measurements/results.md) · [Evidencia detallada](../../measurements/evidence.md)

## ¿Cuánto error en los pesos puede absorber la calibración?

GPTQ usa estadísticas de calibración para propagar el efecto del redondeo a los coeficientes que quedan por ajustar. C2Si combina GPTQ con una asignación de anchos de bits y compara prefill y decodificación nativos con el checkpoint original. Las dos compilaciones densas de Qwen medidas pasaron las pruebas en inglés e italiano. Las opciones más agresivas para los expertos necesitan pruebas puntuales. En una capa de Inkling, el ternario fue competitivo con 2 bits en los expertos menos usados. La poda aumentó el error local. A escala completa, la compilación evaluada de Qwen3 MoE superó el límite de código en el prefill. Compartir más capas y usar factores FP16 también ahorró espacio en el modelo denso evaluado, con un aumento pronunciado de la perplejidad. [Artículo de GPTQ](https://arxiv.org/abs/2210.17323) · [Opciones para los expertos](../compiler/weights/experts.md) · [Resultados medidos](../measurements/results.md) · [Evidencia detallada](../../measurements/evidence.md)

## ¿Qué hardware conviene en cada fase?

En la comparación con Qwen denso, la CPU tuvo ventaja en la decodificación y la GPU en el prefill largo. En tiny Inkling, las operaciones escogidas para Metal igualaron los puntajes de la ruta equivalente en CPU en las filas probadas. El envío del trabajo y la sincronización hicieron más lenta la ruta híbrida. La prueba aparte con Core ML ejecutó int8 por canal en ANE. Los formatos probados con grupos de 64 pasaron a la CPU. Esas pruebas muestran qué operaciones se ejecutaron. La comparación con el modelo completo también debe contar el movimiento de datos y la energía de ambos canales medidos. [Unidades de ejecución](../hardware/execution-units.md) · [Energía](../hardware/memory-and-energy.md) · [Prueba híbrida](../../../tests/check_hybrid.py) · [Prueba de ANE](../../../bench/ane/ane_formats.py)

## ¿Cómo cambia la memoria cuando crece el contexto?

El artículo de KIVI explica por qué las claves y los valores cuantizados pueden usar formatos distintos. C2Si usa claves int8 agrupadas en sus formatos de caché posicional y ventanas FP16 aparte para la atención local. Las pruebas de reinicio muestran otro costo de comprimir. Los límites de los grupos compactos y las ventanas sobrescritas restringen desde dónde se puede retomar. Una solicitud repetida puede aprovechar ese trabajo mientras se conserve el estado correspondiente. En MoE, el contexto comparte la RAM con los expertos. Los bytes leídos del archivo y los contadores de memoria virtual muestran costos de latencia distintos. [Artículo de KIVI](https://arxiv.org/abs/2402.02750) · [Contexto y reutilización](../runtime/context-and-cache.md) · [Pruebas nativas](../../../tests/features.sh)

## ¿Cuándo ahorran trabajo las propuestas?

La decodificación especulativa hace que el modelo principal verifique varios tokens propuestos. La búsqueda en el prompt aprovecha el texto repetido y funciona sin un checkpoint adicional. En una carga MoE real, verificar una propuesta más larga puede activar más expertos y cambiar cuánto tiempo se dedica a cálculo y lecturas. Las pruebas tiny de DSpark cubren aceptación, rechazo y recuperación con pesos sintéticos. Falta medir la aceptación y la velocidad de punta a punta con pesos reales del modelo de propuestas y texto que no se repita. [Artículo de decodificación especulativa](https://arxiv.org/abs/2211.17192) · [Verificación en el runtime](../runtime/decode-and-prefill.md) · [Prueba nativa de Inkling](../../../tests/test_inkling_native.c)

## ¿Cuánto trabajo se puede reutilizar entre compilaciones?

La calibración depende de las salidas de las operaciones ajustadas previamente. Los segmentos compatibles en caché restauran los códigos empaquetados y el estado de las activaciones al final de cada segmento. Las pruebas tiny verificaron que el candidato se conserva al retomar. Durante la compilación real de Inkling con memoria limitada se recuperaron las 24 capas calibradas. Con la caché fría todavía hay que pagar el costo de referencia, sensibilidad, calibración y verificación nativa que haga falta. Cada medición debe indicar qué etapa cubre y cómo quedó la calidad. [Proceso de compilación](../compiler/pipeline.md) · [Caché de calibración](../../../src/quant/calibrate.c) · [Evidencia detallada](../../measurements/evidence.md)

## ¿Qué relación tiene con otros compiladores?

MLC LLM compila una biblioteca para el modelo y para un destino como Metal. Llamafile permite distribuir la inferencia en un solo archivo. En Apple Silicon, C2Si plantea una pregunta experimental más concreta: ¿cómo cambian la latencia, la energía y el error de predicción al combinar la precisión calibrada de los pesos, un plan específico del modelo y la selección de la unidad de cómputo? La comparación numérica disponible aquí usa Ollama con las cargas de trabajo indicadas en el M4. [MLC LLM](https://github.com/mlc-ai/mlc-llm/blob/main/docs/compilation/compile_models.rst) · [llamafile](https://github.com/mozilla-ai/llamafile)
