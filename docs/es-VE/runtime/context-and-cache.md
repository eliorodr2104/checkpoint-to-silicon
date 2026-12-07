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

El MoE también tiene una caché para los pesos de los expertos. El archivo auxiliar deja los expertos más usados en un prefijo mapeado y carga los demás en espacios reutilizables. `MODEL_MEMORY` cubre el núcleo, los búferes de trabajo, KV y los expertos dentro del proceso.

`MODEL_BUDGET` limita el nivel de expertos sujeto al mínimo de espacios para un token. `METRICS` muestra reutilización, memoria residente y comprimida, aciertos de caché y bytes leídos de los expertos. [Residencia de expertos](../../../runtime/native.c#L2419), [estado y métricas](../../../runtime/native.c)

Este ejemplo envía dos solicitudes greedy idénticas al mismo servidor con KV FP16. `reused_tokens` indica cuánto se reutilizó en la segunda solicitud.

```sh
printf 'generate 2 4 11 12 13 14\ngenerate 2 4 11 12 13 14\n' |
  MODEL_KV=0 MODEL_PREFILL=neon MODEL_DRAFT=0 "$BIN" serve
```

## Sigue dos turnos de chat dentro de `run_tokens`

En el primer turno el proceso recibe los ID de los tokens. Si no tiene historial reutilizable, `run_tokens` envía todo el prompt a `prefill`. La KV guarda las claves y los valores proyectados para cada posición y aplicación. Los pesos de esas proyecciones permanecen en el modelo y pueden servir para otros textos.

En el siguiente turno el cliente vuelve a construir toda la conversación. El runtime compara los ID con el historial conservado. El primer ID que cambia da solo un **límite superior** a la parte reutilizable. Para reanudar el cálculo todavía deben estar disponibles las filas de la ventana, el estado de la convolución y un punto compatible con el formato KV.

`restart_position` identifica una posición válida y `kv_rewind` actualiza la caché. El runtime llama a `prefill(model, ids + reused, prompt - reused, reused)` para procesar el sufijo necesario. La repetición exacta de un prompt tiene condiciones adicionales. [Comparación de ID y llamada a prefill](../../../runtime/native.c#L4030) · [Gestión de KV](../../../runtime/native.c#L606)

Si el segundo turno tarda mucho menos, revisa `reused_tokens` antes de atribuir la mejora a SME o a la precisión de los pesos. Para medir una entrada nueva hay que contar los tokens realmente procesados y mantener comparable la residencia de los expertos. La KV puede estar vacía mientras los pesos de los expertos siguen en memoria. [Solicitudes del cliente](../interfaces/cli-and-chat.md) · [Protocolo de medición](../measurements/protocol.md)

---

[Índice](../README.md) · [Anterior · Prefill y decode](decode-and-prefill.md) · [Siguiente · Unidades de ejecución](../hardware/execution-units.md)
