# ¿Cuándo conviene compilar un modelo para una Mac?

[English](../../en/thesis/README.md) · [Italiano](../../it/thesis/README.md) · **Español VE** · [Índice del manual](../README.md)

Pensemos en una aplicación que incluye un modelo de lenguaje. En cada solicitud cambian las palabras de entrada. La cantidad de cabezas de atención, las dimensiones de las proyecciones y los coeficientes aprendidos siguen siendo los mismos. **¿Qué decisiones podemos tomar antes de la primera solicitud y cómo comprobamos que valió la pena?** Esta es la pregunta que guía la tesis.

C2Si interviene en dos puntos. Cambia la representación numérica de los pesos para reducir los bytes que se almacenan y leen. Luego genera un programa para la composición del modelo, con el orden de las operaciones, sus dimensiones y la disposición de los datos ya definidos.

El primer cambio puede alterar las predicciones. El segundo puede introducir un error de implementación incluso si los pesos son los previstos. Para identificar la causa hacen falta dos comparaciones. [De la configuración al ejecutable](../compiler/pipeline.md) · [Cómo comparar tres ejecuciones](../measurements/protocol.md)

## 1. ¿Por qué empezar por un token?

En una proyección densa, el decode multiplica una matriz por el vector del token nuevo. Cuando los pesos se leen de memoria, pasar de cuatro bits a tres reduce la parte de la transferencia que corresponde a los códigos.

Todavía hay que leer las escalas, preparar la activación, calcular el producto y entregar el resultado a la siguiente operación. En una Mac con memoria unificada, la CPU y la GPU acceden a la misma memoria física. El costo de alimentar cada unidad puede ser muy distinto.

En una compilación anterior de Inkling con precisión mixta, el perfil atribuía unos 2,56 GB de pesos a cada token. Un paso duraba 68,7 ms: 49,3 dentro de las fases de los hilos de trabajo y 19,4 entre fases. Dividir 2,56 GB entre 0,0687 s da unos 37 GB/s de tráfico estimado durante el paso.

Acelerar un producto concreto solo puede recuperar su parte de esos 49,3 ms. Así se entiende por qué una multiplicación rápida en una prueba aislada puede predecir mal la velocidad del chat. [Perfil y condiciones](../../measurements/evidence.md#routed-weights-and-trained-loops)

Durante el **prefill** ya se conocen todos los tokens de entrada. Las proyecciones pueden procesar varias filas a la vez y reutilizar los pesos antes de pasar a la siguiente matriz. Cobran importancia la ocupación de los bloques, la preparación de los operandos, el envío del trabajo y la sincronización. En el mismo M4 conviene medir por separado el tiempo hasta el primer token y el intervalo entre tokens generados. [Entrada y generación](../runtime/decode-and-prefill.md) · [Instrucciones que ejecutan los productos](../hardware/assembly-and-c.md)

## 2. ¿Qué se puede eliminar del checkpoint?

| Decisión | Qué cambia en el modelo distribuido | Cómo se comprueba |
|---|---|---|
| Reducir la precisión de una matriz | Los valores aprendidos se representan con códigos y escalas ordenados para el kernel que los lee. | Medir el error en las direcciones observadas en las activaciones y luego evaluar las predicciones sobre texto reservado. |
| Usar pesos ternarios o podar un experto | El ternario conserva tres niveles. La poda elimina el bloque de pesos y cambia qué expertos pueden recibir el token. | Medir el daño local y el efecto conjunto de todas las decisiones en el modelo completo. |
| Reutilizar una matriz | Las operaciones que ya comparten pesos pueden apuntar a los mismos datos. Imponer ese vínculo entre operandos entrenados por separado cambia la función. | Comprobar que cada aplicación conserva su estado o medir el daño que produce la sustitución. |
| Generar la secuencia de cálculo | El programa contiene llamadas y referencias a los pesos. El enrutador sigue escogiendo expertos en función de la entrada. | Comparar el ejecutable y el candidato numérico con los mismos tokens. |

El [caso de Inkling](inkling.md) sigue tres de estas decisiones dentro de una misma capa. Los capítulos de [precisión mixta](../compiler/weights/mixed-precision.md), [expertos](../compiler/weights/experts.md) y [reutilización de matrices](../compiler/weights/matrix-reuse.md) explican cómo se toma cada decisión y qué se observa cuando falla.

## 3. ¿Qué experimentos respaldan la tesis?

**La CPU puede competir en decode.** Con Qwen2.5-0.5B residente en un M4 base y sin propuestas de tokens, q70 generó 185–230 tokens/s frente a unos 168–172 de Ollama en GPU. Los pesos q70 ocupaban 296 MB y el Q4_K_M de Ollama, 397 MB. La prueba compara dos configuraciones completas. Para atribuirle la diferencia al compilador en igualdad de calidad falta evaluar Ollama con los mismos paneles.

**El resultado cambia con la fase y la longitud de entrada.** Con 128 tokens, el prefill con SME alcanzó 2.312 tokens/s frente a 2.125 con Ollama en GPU. Con 512, las cifras fueron 2.617 y 3.104. En esa campaña SME consumió 2,7 mJ por token de entrada a 512 posiciones, frente a 4,5 con Metal en nuestro ejecutable. La comparación energética corresponde a esas dos rutas y a los canales medidos. [Resultados y condiciones](../measurements/results.md) · [Cómo interpretar los julios](../hardware/memory-and-energy.md)

**Cambiar de checkpoint pone a prueba la generalidad.** El mismo compilador produjo un Qwen2.5-1.5B de 926 MB. Con 512 tokens de entrada alcanzó 555 tokens/s en prefill y 98 en decode, con un aumento de perplejidad nativa de 1,24% en inglés y 2,85% en italiano respecto al checkpoint. El proceso de compilación y las verificaciones funcionaron con un segundo tamaño. Comparar la velocidad con Ollama para ese tamaño requiere otra medición.

La compilación de Qwen3-30B-A3B de 12,61 GB pasó los cinco paneles nativos de decode, pero el prefill de código llegó a +5,23%, por encima del límite de +5%. En Qwen2.5-0.5B, obligar a capas adyacentes a compartir pesos elevó la perplejidad en 81% en inglés y 217% en italiano, incluso después de la destilación ensayada. Ambos resultados permiten descartar versiones demasiado amplias de la tesis. [Registro experimental](../../measurements/evidence.md) · [Matrices compartidas y factorización](../compiler/weights/matrix-reuse.md)

## 4. ¿Cuándo se recupera el costo de compilar?

Una aplicación que usa el mismo modelo con frecuencia puede comparar el costo inicial con el tiempo ahorrado por solicitud. A igual calidad y carga, si el ahorro medido es positivo, el punto de equilibrio en solicitudes es aproximadamente `tiempo de compilación / tiempo ahorrado por solicitud`.

El denominador debe incluir prefill y decode en la proporción real de uso. Un editor que completa unas palabras tras un prefijo ya disponible y una aplicación que resume un documento nuevo cada vez tienen cargas distintas.

Cambiar los pesos o la composición requiere generar nuevos archivos. Un modelo de expertos también necesita el archivo que contiene sus pesos. Al crecer el contexto, algunos expertos pueden dejar de caber en memoria, lo que aumenta el costo de las lecturas. Los resultados publicados corresponden a la Mac probada y a las composiciones que el compilador puede reconstruir. [Contexto y residencia](../runtime/context-and-cache.md) · [Cobertura por modelo](../support/matrix.md)

**Sigue con el [caso de Inkling](inkling.md)** para ver qué ocupa espacio en el archivo, qué se convierte en C y qué comparación le falta al ejecutable.

---

[Índice](../README.md) · [Siguiente · La capa 8 de Inkling](inkling.md)
