# Memoria y energía

[English](../../en/hardware/memory-and-energy.md) · [Italiano](../../it/hardware/memory-and-energy.md) · **Español VE**

En Apple Silicon, la CPU, la GPU y los aceleradores comparten el sistema de memoria. El tamaño de los pesos empaquetados, los bytes leídos por paso, la memoria residente y el límite configurado describen costos distintos. Los expertos en disco agregan operaciones explícitas de entrada y salida. Las asignaciones de KV y de trabajo cambian con la solicitud. El runtime las contabiliza en `MODEL_MEMORY`. `METRICS` muestra RSS, bytes comprimidos y el límite configurado. [Contabilidad de memoria](../../../runtime/native.c), [layout de la caché](../runtime/context-and-cache.md)

## Qué miden los contadores

- `MODEL_PROFILE=1` agrega tiempos y contadores de memoria virtual del proceso. En XNU, el campo de fallos mayores que se usa aquí cuenta las páginas traídas a memoria. Los fallos menores y las lecturas explícitas de expertos tienen contadores aparte. La memoria residente y comprimida, los fallos y los bytes leídos del archivo auxiliar responden a preguntas distintas. [Implementación de métricas](../../../runtime/native.c)
- La energía del proceso viene de `ri_energy_nj`. La de GPU viene del canal de todo el sistema en IOReport, cuando está disponible. Divide los julios medidos entre los tokens de esa fase para obtener energía por token. Esa cuenta cubre los canales del proceso y la GPU. El consumo en el tomacorriente y la energía por componente requieren sus propias mediciones. [Contabilidad de la prueba](../../../src/eval/bench.c), [herramienta de energía](../../../tools/energy.c)

## Una comparación medida

Estos resultados históricos corresponden a una compilación de Qwen2.5-0.5B en un M4 base. La energía incluye los canales del proceso y de la GPU registrados en esa prueba.

| Carga | Ruta | Tokens/s | mJ/token |
| --- | --- | ---: | ---: |
| Decodificación | NEON | 235 | 56,7 |
| Decodificación | Metal | 128 | 64,9 |
| Prefill de 512 tokens | SME | 2.460 | 3,26 |
| Prefill de 512 tokens | Metal | 3.350 | 4,4–4,9 |

En esa prueba, el prefill más rápido consumió más energía por token. El resultado depende de la carga, del backend y de la actividad del sistema. Para revisar la memoria localmente, prepara `tokens.txt` en formato `COUNT ID ...` con suficientes tokens para ambas fases y revisa `METRICS`.

```sh
MODEL_MEMORY=2G MODEL_PROFILE=1 "$BIN" bench 32 < tokens.txt
```

Los 2 GiB son un ejemplo para binarios que caben en ese límite. Al comparar, registra los prompts nuevos y reutilizados, el límite exacto y los canales de energía disponibles. [Resultados medidos en M4](../../measurements/evidence.md), [perfil del runtime](../../../runtime/native.c)
