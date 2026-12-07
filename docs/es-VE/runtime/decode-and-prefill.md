# Prefill y decodificación

[English](../../en/runtime/decode-and-prefill.md) · [Italiano](../../it/runtime/decode-and-prefill.md) · **Español VE**

El **prefill** procesa el prompt por bloques, construye el estado de atención y convolución y calcula los logits del primer token nuevo. La **decodificación** usa ese estado y agrega los tokens generados en orden. En `bench` la continuación viene en la entrada, así que dos backends procesan la misma secuencia aunque sus puntuaciones difieran. `serve` mantiene abiertos los pesos y el estado de la sesión entre solicitudes. [Runtime nativo](../../../runtime/native.c), [mapa del runtime](../../design/runtime.md)

## Cómo cambia el trabajo

- **Prefill.** Cada matriz se usa para varios tokens. Eso reparte el costo de leer los pesos y les da más trabajo a los bloques de SME o a los kernels compatibles de Metal. La atención, la conversión de operandos empaquetados, el enrutamiento de expertos y la proyección final también suman latencia. [Selección de SME](../../../runtime/native.c), [atención](../../../runtime/tech/attention.c), [shaders Metal](../../../runtime/prefill.metal)
- **Decodificación.** Un paso de un solo token suele usar kernels NEON para los productos de matrices y el grupo de hilos de trabajo. Cada paso accede a los pesos y al contexto de atención y carga los expertos que faltan. A esa escala se nota más el costo de repartir el trabajo, ejecutar proyecciones pequeñas y sincronizar. [Hilos y mediciones](../../../runtime/native.c), [enrutamiento de expertos](../../../runtime/tech/moe.c)
- **Verificación especulativa.** El modelo principal puede revisar varias propuestas en una pasada. La búsqueda en el prompt propone secuencias que ya aparecieron en el contexto. Una compilación compatible de Inkling puede usar el proponente DSpark con `MODEL_MTP_DIR=DIR` y `MODEL_KV=0`. El modelo principal verifica cada propuesta antes de aceptarla. `MODEL_DRAFT=0` permite comparar con un paso por token. [Generación y verificación](../../../runtime/native.c), [estado de DSpark](../../../runtime/tech/mtp.c)

## Cómo leer una prueba de rendimiento

Asigna a `BIN` la ruta de un ejecutable que ya tengas compilado. La entrada contiene cuatro tokens de prompt y dos tokens de continuación forzada.

```sh
"$BIN" info
printf '6 11 12 13 14 15 16\n' | MODEL_PREFILL=neon MODEL_DRAFT=0 "$BIN" bench 4
```

En `METRICS` revisa `prefill_ms`, `decode_ms`, `decode_steps` y `reused_tokens`. Esa solicitud corta comprueba el protocolo. Para comparar, conserva el binario, los ID, el formato de caché, la cantidad de hilos y el límite de memoria. Mide los prompts nuevos y los reutilizados por separado. `MODEL_PROFILE=detail` agrega los tiempos de las fases de decodificación en stderr. [Protocolo y perfil](../../../runtime/native.c), [control de la prueba](../../../src/eval/bench.c)

Los 68,7 ms por token de Inkling son de una medición histórica en M4, con un prompt de 26 tokens, 127 tokens generados y `MODEL_DRAFT=0 MODEL_MEMORY=8`. Alrededor de 49,3 ms se fueron en las fases del grupo de hilos y 19,4 ms entre fases. Los 2,56 GB de pesos leídos por token y el tiempo serial corresponden a esa prueba. Falta medir el mismo perfil en la compilación real actual. [Mediciones de Inkling](../../measurements/evidence.md)
