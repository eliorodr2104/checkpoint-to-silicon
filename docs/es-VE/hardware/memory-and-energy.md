# Memoria y energía

[English](../../en/hardware/memory-and-energy.md) · [Italiano](../../it/hardware/memory-and-energy.md) · **Español VE**

En Apple Silicon, la CPU, la GPU y los aceleradores comparten el sistema de memoria. El tamaño de los pesos almacenados, los bytes leídos por paso, las páginas residentes y el límite configurado miden costos distintos. La KV y la memoria de trabajo crecen con la solicitud. Los expertos también generan lecturas explícitas de archivos. [Fases del runtime](../runtime/decode-and-prefill.md) · [Contexto y caché](../runtime/context-and-cache.md)

## Cuatro presupuestos en partes distintas del flujo

| Configuración | Qué contabiliza |
|---|---|
| `--budget` del compilador | Pesos en bytes. En modelos con expertos incluye los pesos principales y el archivo de expertos. El compilador lo comprueba después del lowering. Registra aparte los bytes del ejecutable enlazado. |
| `--memory` del compilador | Presupuesto de trabajo en GiB. La calibración y evaluación de referencia pueden usar archivos temporales mapeados. Antes del trabajo nativo, el compilador descuenta su huella física y deja espacio para los buffers de solicitud. El ajuste puede repartir el resto entre candidatos activos. |
| `MODEL_MEMORY` del runtime | Presupuesto conjunto para la imagen del modelo, el estado fijo, la memoria de trabajo, la KV y los expertos. Un valor sin sufijo indica GiB. Con tope explícito, el runtime contabiliza las asignaciones activas y puede reducir la residencia de expertos a medida que crece la KV. |
| `MODEL_BUDGET` del runtime | Tope para expertos. Un valor sin sufijo indica bytes. Maneja el prefijo mapeado y los slots con el espacio que deje el presupuesto conjunto, si está activado. El enrutamiento requiere un mínimo de slots utilizables. |

[Control del presupuesto de pesos](../../../src/compile.c) · [Tope para procesos nativos](../../../src/eval/bench.c) · [Contabilidad del runtime](../../../runtime/native.c)

## Observar residencia y lecturas

`METRICS` muestra RSS actual, bytes comprimidos y huella física, pico RSS del proceso, capacidad KV y límite configurado. La RSS incluye las páginas de archivo residentes. La huella física sigue la contabilidad de tareas de macOS. La prueba Inkling con límite de 4 GiB usó un monitor externo del grupo para ambas medidas, porque la política de memoria del compilador y las páginas residentes de los procesos pueden divergir. Reporta la métrica, el intervalo de muestreo y si el monitor detuvo la prueba. [Compilación medida](../../measurements/evidence.md#compilation-with-constrained-memory) · [Métricas del runtime](../../../runtime/native.c)

El archivo de expertos comienza con un prefijo caliente mapeado. El runtime lee el resto bajo demanda con `pread` y `F_NOCACHE` en slots alineados. Registra aciertos de prefijo y slots, fallos, rondas, bytes de lecturas explícitas y tiempo de lectura por separado para prefill y decode.

La caché del sistema todavía puede atender lecturas. El contador de bytes mide la E/S explícita. Los ingresos de página y fallos menores tienen contadores aparte. `MODEL_PROFILE=1` agrega tiempos por fase y datos de memoria virtual del proceso. [Almacenamiento de expertos](../compiler/weights/experts.md) · [Niveles y perfil](../../../runtime/native.c)

## Comparar energía con el mismo trabajo

La prueba toma muestras de `ri_energy_nj` del PID de inferencia en los límites de la solicitud. La cifra del proceso cubre actividad de CPU y SME. Cuando se solicita y el canal está disponible, IOReport da la variación de energía de toda la GPU, con un intervalo para que se estabilice. Reporta los canales por separado.

`tools/energy.c` también puede leer canales del sistema para CPU, GPU, ANE y DRAM. La actividad concurrente afecta las lecturas del sistema y ciertos contadores se actualizan con retraso. La herramienta indica cuáles canales están disponibles y si se actualizaron los contadores relevantes. [Contabilidad de la prueba](../../../src/eval/bench.c) · [Herramienta de energía](../../../tools/energy.c)

Empareja cantidades de tokens de entrada y salida, reutilización, backend, calentamiento y carga de fondo. Los vatios promedio son joules divididos entre segundos transcurridos. La energía por token divide los joules entre los tokens de esa fase. La prueba de decode del compilador resta una solicitud de solo prefill con el mismo prompt y divide entre los pasos con continuación impuesta.

El dato histórico de **38,8 mJ/token** para decode Metal proviene del contador del proceso del lado CPU. Compáralo como medida del lado CPU. [Protocolo de medición](../measurements/protocol.md) · [Mediciones con el modelo residente](../../measurements/evidence.md#resident-prefill-and-ollama)

## Una comparación medida

Esta comparación histórica de Qwen2.5-0.5B en un M4 base incluye los canales del proceso y de la GPU reportados. A 512 tokens, la ruta de prefill más rápida consumió más energía por token. [Resultados medidos](../measurements/results.md)

| Carga | Ruta | Tokens/s | mJ/token |
|---|---|---:|---:|
| Decode | NEON | 235 | 56,7 |
| Decode | Metal | 128 | 64,9 |
| Prefill de 512 tokens | SME | 2.460 | 3,26 |
| Prefill de 512 tokens | Metal | 3.350 | 4,4–4,9 |

Para una prueba de memoria local, usa una línea fija en `tokens.txt` con el formato `COUNT ID ...` y tokens suficientes para las dos fases. Revisa `METRICS`. Los 2 GiB son un ejemplo para ejecutables que caben en ese tope.

```sh
MODEL_MEMORY=2G MODEL_PROFILE=1 "$BIN" bench 32 < tokens.txt
```

[Tesis](../thesis/README.md) · [Unidades de ejecución](execution-units.md) · [Registro de evidencia](../../measurements/evidence.md)

---

[Índice](../README.md) · [Anterior · Ensamblador y C](assembly-and-c.md) · [Siguiente · Protocolo de medición](../measurements/protocol.md)
