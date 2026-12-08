# Preguntas y resultados de investigación

[English](../../en/research/README.md) · [Italiano](../../it/research/README.md) · **Español VE**

Los experimentos preguntan qué ahorros se mantienen cuando el checkpoint original pasa a un ejecutable más pequeño en Apple Silicon. Para leer un resultado, identifica qué cambió, qué se mantuvo fijo y qué observación pondría en duda la conclusión. El error de una proyección, el acuerdo entre nativo y C, la perplejidad sobre datos reservados y el tiempo total responden preguntas distintas. [Tesis](../thesis/README.md) · [Protocolo de medición](../measurements/protocol.md) · [Evidencia detallada](../../measurements/evidence.md)

## ¿Cuánto error en los pesos puede absorber la calibración?

GPTQ usa estadísticas de calibración para propagar el efecto del redondeo a los coeficientes que quedan por ajustar. C2Si asigna los anchos con estimaciones de sensibilidad y valida el candidato nativo con paneles reservados. Las dos compilaciones densas de Qwen medidas pasaron las pruebas en inglés e italiano. En el cuarto de expertos menos usados de una capa de Inkling, el ternario y 2 bits dieron un KL parecido.

La poda aumentó el error. El Qwen3 MoE completo evaluado superó el límite de código en el prefill. Un resultado prometedor en una capa necesita un candidato completo con el mismo presupuesto de bytes empaquetados y pruebas nativas en todos los paneles aplicables. [Artículo de GPTQ](https://arxiv.org/abs/2210.17323) · [Opciones para los expertos](../compiler/weights/experts.md) · [Resultados de los modelos](../measurements/results.md)

Las pruebas estructurales responden una pregunta más concreta. `structure_measure` pone en cero las proyecciones de salida de atención y de down para simular que se salta una capa. En otra prueba pone en cero los canales FFN más débiles según su magnitud ponderada por las activaciones. Se mide la divergencia de salida con las formas originales de la referencia. `structure_ratios` compara el KL estimado por byte ahorrado con el de quitar un bit al plan actual. [Prueba estructural](../../../src/analysis/sensitivity.c#L384)

Las pruebas de rango bajo y delta usan una relación entre errores locales de proyección con otro denominador. La estimación de rango bajo cuenta dos factores FP16 dentro de los bytes ahorrados y mide la cola de los valores singulares del residuo. La prueba delta cuantiza el residuo. La comparación final también debe sumar los dos bytes de escala por fila. [Estimación de rango bajo](../../../src/analysis/sensitivity.c#L239) · [Prueba delta](../../../src/analysis/sensitivity.c#L190) · [Relaciones del informe](../../../src/compile.c#L341)

La cantidad total de pesos por sí sola no indica cuánta calibración hace falta. Un segundo momento calculado con 4.096 observaciones tiene rango máximo 4.096 antes del amortiguamiento, por debajo de las 4.864 dimensiones de la entrada de down en Qwen2.5-0.5B. En la medición registrada, el error de esa proyección en datos reservados fue entre 1,8 y 5,7 veces el de calibración. [Selección de filas de calibración](../../../src/compile.c#L36)

Un experto solo ve los tokens que recibe. Un bucle entrenado puede aportar varias visitas a los mismos pesos. Dividir los tokens entre el total de parámetros oculta ambos efectos. Ajustar códigos o una corrección pequeña tiene requisitos de datos distintos a volver a entrenar capas para compartir pesos.

Las pruebas medidas de compartir capas y factorizar el modelo denso perdieron a los mismos bytes. Un cambio estructural tendría evidencia a favor si el binario resultante superara al plan de precisión mixta del mismo tamaño en filas independientes. [Calibración por aplicación](../../../src/quant/calibrate.c) · [Resultados estructurales](../../measurements/evidence.md#what-did-not-transfer-to-the-runtime)

## ¿En qué se va el tiempo cuando Inkling vuelve a ejecutar una capa?

oMLX mantiene los expertos en espacios de memoria que puede reutilizar en las siguientes visitas a la misma capa. En una prueba con un M4 Pro, conservar la mitad de los expertos en RAM permitió procesar una entrada de 14.800 tokens. Con la entrada corta, la generación bajó de 48,4 a 20,4 tokens/s. Son cifras de la rama experimental del autor. En un M4 Air con todos los expertos de Mini en RAM, streamlx redujo en 44% los lanzamientos de kernels y la velocidad de generación pasó de 17,81 a 18,61 tokens/s. [Caché de oMLX](https://github.com/jundot/omlx/pull/5657) · [Fusiones medidas por streamlx](https://github.com/srcterm/streamlx/pull/20)

En C2Si se pueden evaluar por separado el acceso a los pesos y el costo del cálculo. Con los mismos pesos y las mismas decisiones del enrutador, medimos cuántos bytes solicita cada visita y cuánto tiempo pasa el token esperando. Para evaluar una representación de menor tamaño, fijamos el límite de memoria y comparamos sus predicciones con el modelo original en los cinco dominios. Al medir una fusión conservamos los mismos pesos, caché y tokens. [Implementaciones y condiciones de las pruebas, en inglés](../../en/research/loop-serving.md) · [Mediciones locales](../../measurements/inkling-loop.json)

En el M4, con tres pasadas, una entrada de 1.024 tokens y un límite de 4 GiB, la decodificación pasó cerca del 79 % del tiempo esperando los pesos de los expertos. También fusionamos la convolución que sigue al bloque MLP con la suma residual. En 154 pasos sintéticos coincidieron todos los bytes de la salida y del historial. En ocho mediciones alternadas, la mediana fue de 1,396 µs con las dos operaciones actuales y de 1,446 µs con la operación fusionada. El próximo experimento se centra en mantener en RAM los expertos seleccionados varias veces. [Contadores nativos y mediciones de la fusión](../../measurements/inkling-loop.json)

## ¿Qué hardware conviene en cada fase?

En la carga densa de Qwen que se probó, la CPU tuvo ventaja en decodificación y la GPU en parte del prefill. En tiny Inkling, la prueba híbrida compara puntajes por fila con formatos KV fijos y revisa los envíos y tiempos reales de Metal. Las operaciones seleccionadas dieron los mismos puntajes que la ruta equivalente en CPU en las filas probadas. La ruta combinada tardó más al sumar el envío y las esperas.

Un kernel más rápido o un puntaje equivalente aporta evidencia de una operación. La mejora de punta a punta requiere menos tiempo con entradas y calidad comparables. Al comparar energía también cuentan ambos canales medidos. [Unidades de ejecución](../hardware/execution-units.md) · [Prueba híbrida](../../../tests/check_hybrid.py) · [Contabilidad de energía](../hardware/memory-and-energy.md)

Las pruebas de Core ML colocan operaciones densas sintéticas en un programa Core ML. El resultado int8 por canal corresponde a un solo producto matricial con 256 posiciones. La prueba de formatos usa una secuencia de FFN sintéticos y consulta en el plan de cómputo la unidad preferida para sus convoluciones. Los formatos probados con grupos de 64 pasaron a la CPU.

Un producto compatible demuestra una forma y una disposición de datos. Para medir inferencia en ANE hace falta conocer dónde se ejecuta y cuánto tarda el resto del grafo, incluida la atención, el estado, la selección de expertos y la sincronización. El runtime nativo de C2Si usa CPU y Metal. [Prueba de formatos de Core ML](../../../bench/ane/ane_formats.py#L46) · [Evidencia de ANE](../../measurements/evidence.md#what-did-not-transfer-to-the-runtime)

## ¿Cómo cambia la memoria cuando crece el contexto?

El artículo de KIVI cuantiza las claves por canal y los valores por token con un esquema asimétrico de 2 bits. C2Si retoma esa separación de formatos con aritmética propia. `kivi_pack` usa claves int8 simétricas, con una escala por canal para todo un grupo completo de 128 posiciones por defecto. El formato 4 conserva la caché FP16 y añade estos códigos por encima del umbral configurado. El formato 5 guarda claves completas y valores en int8, con escalas por fila para los valores y las claves recientes en un búfer circular FP16.

Los búferes aparte de atención local siguen siendo FP16. Las cifras del artículo corresponden a su implementación. Aquí el formato 4 puede aumentar la memoria residente aunque la lectura de códigos acelere la decodificación. [Artículo de KIVI](https://arxiv.org/abs/2402.02750) · [Empaquetado de claves](../../../runtime/native.c#L673) · [Escritura del formato compacto](../../../runtime/native.c#L714) · [Contexto y caché](../runtime/context-and-cache.md)

Al retroceder se puede caer en un grupo parcial o fuera de una ventana que siga guardada. `restart_position` revisa desde dónde se puede retomar. Las pruebas comparan los identificadores greedy de solicitudes repetidas y reiniciadas con los de solicitudes nuevas en varios formatos KV. Una diferencia con los mismos ajustes invalidaría ese reúso, aun si fuera más rápido.

En contexto largo se deben comparar la pérdida nativa, el tiempo y la memoria mapeada o residente frente a FP16. Los bytes leídos de expertos y los eventos de memoria virtual ayudan a ver si parte del costo se trasladó a las lecturas. [Cálculo del reinicio](../../../runtime/native.c#L2998) · [Prueba nativa de retroceso](../../../tests/test_inkling_native.c#L139) · [Protocolo de memoria](../measurements/protocol.md)

## ¿Cuándo ahorran trabajo las propuestas?

La búsqueda en el prompt copia la continuación de una aparición anterior del mismo sufijo de identificadores. En la prueba con un prompt repetido se requiere aceptar al menos una propuesta y obtener los mismos identificadores greedy que al generar sin propuestas. La prueba sintética de DSpark usa un archivo auxiliar BF16 controlado para comprobar propuestas aceptadas y rechazadas, dos solicitudes a `serve` y la recuperación cuando falta el archivo.

Esas pruebas cubren la verificación del modelo principal y la recuperación del estado. Falta medir la velocidad del modelo de propuestas oficial con texto variado. [Artículo de decodificación especulativa](https://arxiv.org/abs/2211.17192) · [Búsqueda en el prompt](../../../runtime/native.c#L3195) · [Prueba con prompt repetido](../../../tests/test_inkling_native.c#L348) · [Prueba de DSpark](../../../tests/test_dspark_schema.py#L110)

La herramienta de reproducción estima el punto de equilibrio a partir del costo de verificar y una aceptación supuesta. La velocidad real también incluye el trabajo de proponer, los sufijos rechazados y los expertos que lee un bloque de verificación más largo. Con los pesos reales de DSpark, primero compara los identificadores greedy con `MODEL_DRAFT=0`.

Luego mide los tokens aceptados y el tiempo total de decodificación con entradas no repetidas y el mismo presupuesto de memoria. Una propuesta válida puede no ahorrar tiempo si esos costos superan el trabajo evitado. [Reproducción y modelo de costos](../../../tools/replay.py) · [Elección de profundidad](../../../runtime/native.c#L3256) · [Verificación en el runtime](../runtime/decode-and-prefill.md)

## ¿Cuánto trabajo se puede reutilizar entre compilaciones?

La calibración depende del estado que dejan las operaciones ya cuantizadas. Un segmento compatible de la caché recupera los códigos empaquetados y el estado de activaciones resultante. La comparación tiny comprobó el candidato recuperado. La compilación real de Inkling con memoria limitada restauró las 24 capas calibradas antes de la búsqueda en C. El tiempo de reanudación mide el trabajo restante.

La equivalencia con una compilación en frío se puede comprobar comparando archivos de pesos y puntajes con las mismas entradas y opciones. Para comparar tiempos en frío también hay que indicar el trabajo de referencia, sensibilidad, calibración, ajuste local y validación que se hizo en cada caso. [Caché de calibración](../../../src/quant/calibrate.c) · [Proceso de compilación](../compiler/pipeline.md) · [Mediciones en frío y al retomar](../../measurements/evidence.md#compilation-with-constrained-memory)

## ¿Qué relación tiene con otros compiladores?

MLC LLM compila una biblioteca para el modelo y un destino como Metal. Llamafile permite distribuir la inferencia en un solo archivo. En Apple Silicon, C2Si estudia el efecto combinado de la precisión calibrada, el plan específico del modelo y la unidad de cómputo sobre la latencia, la energía y el error de predicción.

La comparación numérica con Ollama cubre las cargas M4 indicadas. Todavía falta comprobar la calidad de Ollama con los mismos tokens reservados. [MLC LLM](https://github.com/mlc-ai/mlc-llm/blob/main/docs/compilation/compile_models.rst) · [Llamafile](https://github.com/mozilla-ai/llamafile) · [Carga medida](../measurements/results.md)

---

[Índice](../README.md) · [Anterior · Resultados](../measurements/results.md) · [Siguiente · Modelos compatibles](../support/matrix.md)
