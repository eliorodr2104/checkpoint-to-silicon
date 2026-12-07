# Contexto y caché

[English](../../en/runtime/context-and-cache.md) · [Italiano](../../it/runtime/context-and-cache.md) · **Español VE**

Cada aplicación de atención conserva las claves y los valores (KV) que necesitan los tokens posteriores. La caché KV posicional reserva espacio de direcciones y va haciendo residentes las páginas a medida que crece la secuencia. Inkling también tiene búferes circulares FP16 para la ventana deslizante y un historial aparte para la convolución. Las visitas a una misma capa comparten los pesos y conservan un estado por aplicación. [Crecimiento de KV](../../../runtime/native.c#L618), [driver de Inkling](../../../src/lower/general.c)

## Formatos de KV

| `MODEL_KV` | Claves y valores posicionales |
| --- | --- |
| `0` | Claves y valores FP16 |
| `1` / `2` | Filas int8 o E4M3, respectivamente |
| `3` | Claves int8 y valores FP16 |
| `4` | KIVI conserva FP16 y agrega claves int8 agrupadas para las lecturas compatibles a partir de `MODEL_KIVI_FROM` |
| `5` | El formato compacto usa códigos de clave agrupados, valores int8 y espacio de trabajo FP16 para las claves recientes |

El binario indica los formatos disponibles en la máscara `kv_formats` de `info`. Por ejemplo, el bit 5 indica el formato 5. La elección se aplica a la caché posicional. Los búferes de atención local de Inkling usan FP16. Al cerrar o reabrir un grupo cuantizado cambian las posiciones desde donde es posible retomar. [Formatos y retroceso](../../../runtime/native.c), [caché de atención](../../../runtime/tech/attention.c)

## Reutilización y residencia de expertos

`serve` puede reutilizar un prefijo común mientras conserve el estado necesario para retomarlo. Toma en cuenta las filas sobrescritas en los búferes circulares y los límites de los grupos de KV. Las solicitudes greedy idénticas y compatibles pueden reutilizar el límite del prompt ya confirmado. `MODEL_REUSE=0` permite comparar con un prefill desde cero. [Reutilización del prefijo](../../../runtime/native.c), [retroceso de KV](../../../runtime/native.c#L606)

El MoE también tiene una caché para los pesos de los expertos. El archivo auxiliar deja los expertos más usados en un prefijo mapeado y carga los demás en espacios reutilizables. `MODEL_MEMORY` cubre el núcleo, los búferes de trabajo, KV y los expertos dentro del proceso. `MODEL_BUDGET` limita el nivel de expertos sujeto al mínimo de espacios para un token. `METRICS` muestra reutilización, memoria residente y comprimida, aciertos de caché y bytes leídos de los expertos. [Residencia de expertos](../../../runtime/native.c#L2419), [estado y métricas](../../../runtime/native.c)

Este ejemplo envía dos solicitudes greedy idénticas al mismo servidor con KV FP16. `reused_tokens` indica cuánto se reutilizó en la segunda solicitud.

```sh
printf 'generate 2 4 11 12 13 14\ngenerate 2 4 11 12 13 14\n' |
  MODEL_KV=0 MODEL_PREFILL=neon MODEL_DRAFT=0 "$BIN" serve
```
