# Contexto y caché

[English](../../en/runtime/context-and-cache.md) · [Italiano](../../it/runtime/context-and-cache.md) · **Español VE**

Cada aplicación de atención conserva las claves y los valores (KV) que necesitan los tokens posteriores. La caché KV posicional reserva espacio de direcciones y va haciendo residentes las páginas a medida que crece la secuencia. Inkling también tiene búferes circulares FP16 para la ventana deslizante y un historial aparte para la convolución. Las visitas a una misma capa comparten los pesos y conservan un estado por aplicación. [Crecimiento de KV](../../../runtime/native.c#L618), [driver de Inkling](../../../src/lower/general.c)

De forma predeterminada Qwen4 guarda la KV posicional en memoria anónima. El índice disperso selecciona las posiciones anteriores que consulta la atención. Los decodificadores compatibles también admiten KV compacta en disco.

En Qwen4, el ID del token recién aceptado y los dos ID anteriores determinan 16 filas de la tabla de n-gramas. Sus direcciones están disponibles antes de la capa 0. La ruta predeterminada lee las filas en la capa 1. En los binarios compatibles con `MODEL_PLE_PREFETCH=1`, la decodificación de un token puede adelantar un lote de filas autenticadas mientras se ejecuta la capa 0. Antes de usarlas, el motor comprueba el token, la posición, la capa y las direcciones. Si hace falta, lee las filas bajo demanda. Para saber con certeza cuáles expertos se necesitan, hay que esperar al enrutador. Para conocer las páginas KV del historial, hace falta que el índice disperso evalúe la consulta actual. Cada lectura dispone de un margen distinto para ocultar la latencia. [Verificación de direcciones y mediciones de lecturas urgentes en M4](../../measurements/evidence.md#which-qwen4-reads-can-start-before-demand)

Con un presupuesto de 3 GiB en Qwen4 35B, la lectura anticipada alcanzó 5,21 tok/s y la lectura bajo demanda, 5,43 tok/s. Ninguno de los 16 lotes estaba listo cuando el modelo lo necesitó. El motor mantiene la lectura bajo demanda como opción predeterminada. [Comparación con los mismos pesos](../../measurements/evidence.md#fixed-weight-qwen4-35b-comparisons-on-m4)

## Contexto en disco con KV compacta

Los nuevos ejecutables indexados usan atención causal completa de forma predeterminada y conservan todo el historial KV. Usa `MODEL_QSA=1` para activar la selección dispersa. En `info`, `qsa_available` indica si el paquete ofrece la función, `qsa` muestra el modo activo y `qsa_default` da el valor predeterminado. Los ejecutables indexados anteriores requieren volver a enlazarse para obtener la opción. Hasta entonces el índice sigue activo. En los paquetes DeltaNet indexados, ambos ajustes usan de forma predeterminada el barrido directo en FP32.

La verificación durante la compilación sigue el modo de la referencia C. Una compilación solicitada con `--qsa-context` verifica el decodificador nativo con QSA activo y registra la elección en `native_qsa_scored`.

Cuando un decodificador admite el volcado compacto a disco (`kv_spill_available` con formato 5 y `kv5` entre sus formatos), `c2si chat` arranca con `disk5` si el decodificador retoma un chat solo desde un punto de control en disco (`disk5_turn_reuse`), o si la KV5 de todo el contexto no cabe en `MODEL_MEMORY`. En los demás casos deja la KV5 en RAM. Para mantenerla siempre en RAM inicia con `--no-kv-spill` o elige otro formato en KV cache dentro de `/experiments`, o define `MODEL_KV` en la shell. La profundidad del borrador y la ruta de pesos externos no cambian la selección de caché. El runtime abre el archivo temporal en la primera escritura y lo desvincula de inmediato, así que al salir no queda ningún archivo de volcado. Para elegirlo explícitamente abre `/experiments` y elige `disk5` en la opción KV cache, o inicia `c2si chat --kv-spill`. Puedes pasarle a `--kv-spill` un directorio existente para elegir el volumen del archivo temporal. En el ejecutable, `MODEL_KV_SPILL=/ruta/cache` selecciona el formato compacto KV5. El compilador identifica los estados KV posicionales a partir de las operaciones de atención del modelo. Cada visita que conserva un historial tiene sus propios grupos, incluso si comparte pesos con otras visitas. En Inkling se envían al disco los grupos fríos de los historiales globales. Las ventanas locales FP16 tienen tamaño fijo, permanecen en RAM y cuentan para el presupuesto de la caché en memoria. Un modelo que solo usa ventanas fijas o estados recurrentes carece de historial posicional que paginar. El campo `kv_spill_available` de `info` indica si el ejecutable instalado ofrece esta función.

Las **claves** recientes se guardan en un búfer circular FP16 de dos grupos. Al completar 128 posiciones, el kernel compacto convierte las claves del grupo a INT8 con una escala por canal. Los **valores** se guardan en INT8 desde el principio, con una escala por fila y cabeza KV. Para cada estado de atención, el motor guarda el grupo codificado completo con ambos conjuntos de escalas. Al recuperarlo del disco evita cuantizarlo de nuevo. La máscara dispersa determina qué grupos necesita consultar.

El búfer y los grupos en memoria crecen hasta **1 GiB** dentro del presupuesto total fijado con `/ram`. `MODEL_KV_SPILL_RAM` fija otro límite, y `c2si chat` lo hace cuando la KV de todo el contexto puede superar 1 GiB o el presupuesto. Una solicitud corta solo ocupa las páginas necesarias y las estructuras de control. Al desalojar el primer grupo modificado, el motor lo escribe en un archivo privado de la sesión. Con la atención completa lee los grupos fríos del estado siguiente mientras calculan las capas intermedias, y desaloja primero los que acaba de usar, que son los últimos que el ciclo de estados vuelve a necesitar. Con las máscaras dispersas de QSA los recupera bajo demanda y mantiene en memoria los que están en uso. Al reiniciar la sesión se elimina el archivo. El índice QSA, los búferes de trabajo, los expertos y el resto del modelo también consumen RAM. Las métricas nativas `METRICS.kv_spill` indican los bytes en la caché, los transferidos y el tiempo que las exploraciones de atención completa esperaron por las lecturas anticipadas (`wait_ms`, excluyendo lecturas síncronas bajo demanda; [mediciones](../../measurements/qwen4-disk5-scan-m4.md)). `/context` configura por separado el límite de tokens de la conversación.

En el decodificador Qwen4 35B, cada grupo ocupa 134.144 bytes (135.168 con el relleno hasta páginas completas del disco) en cada uno de los diez estados de atención. Los búferes FP16 de los diez estados ocupan en total 2,5 MiB del mismo presupuesto. Con 1 GiB caben 792 grupos completos en todos los estados, equivalentes a 101.376 posiciones. El cálculo parte de las dimensiones compiladas. El contexto utilizable y la latencia dependen también del índice, los expertos y la memoria disponible en el equipo. [Implementación y verificaciones](../../roadmap/models.md#ctx-spill)

En el Inkling de tres pasadas, los ocho historiales globales y las cuarenta ventanas locales FP16 requieren unos 697 MiB de datos KV5 con 32.768 posiciones. Con 1 GiB de caché en memoria, todo el historial cabe en RAM hasta el límite de contexto compilado. En esas condiciones es normal registrar cero lecturas del disco. La prueba tiny usa una cuota menor para forzar desalojos.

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

En los binarios nuevos que indican `disk5_aligned_replay`, el chat con disk5 y los borradores desactivados usa `MODEL_REUSE=aligned`. Guarda un solo punto de control privado en disco. Puede continuar desde un bloque completo del prefill o repetir una entrada idéntica de un bloque como máximo. Un cambio anterior al punto de control obliga a recalcular la entrada. La opción experimental `MODEL_REUSE=turn` permite continuar desde un bloque parcial. El cambio de agrupación de los tokens puede alterar la respuesta. Los binarios anteriores mantienen la configuración original.

Con `MODEL_REUSE=aligned`, puedes configurar `MODEL_ALIGNED_PREFIX=N` para guardar un segundo punto de control FP32 tras N ID. El segundo punto de control es opcional en el motor nativo. El chat usa `auto` incluso sin borradores cuando el binario anuncia `disk5_auto_prefix`. Requiere disk5, una entrada de un solo bloque, prefill en CPU NEON y recorrido directo de DeltaNet. En una CPU con SME el chat hace el prefill con SME, así que este punto de control solo se usa si lo inicias con `MODEL_PREFILL=neon` y, en una build sin QSA, donde el scan directo está apagado por defecto, `MODEL_DELTANET_DIRECT_TOKENS` igual al tamaño del bloque, 1024 en un modelo MoE y 256 en los demás. Compensa solo si cada turno añade unas pocas decenas de ID. Cada parte necesita al menos dos ID. El prefijo debe contener todos los grupos de claves que el prefill completo trata como cuantizados desde el inicio. Si cambia este límite o un ID del prefijo, se descarta la copia anterior. El primer prefill puede tardar más. Con `MODEL_DUMP_LOGITS` activo se vuelve a calcular la parte final incluso si se repite la entrada.

En binarios con DFlash integrado y `disk5_dflash_replay`, el chat ofrece `/draft dflash2`. Esta opción experimental requiere disk5. El chat usa `MODEL_REUSE=aligned MODEL_ALIGNED_PREFIX=auto` salvo que indiques otros valores. El motor escoge el último grupo KV completo que deja al menos dos tokens por procesar. Mantiene el corte anterior si sigue siendo compatible. Puedes indicar una cantidad de tokens o desactivar el segundo punto de control con `MODEL_ALIGNED_PREFIX=0`. Con `MODEL_REUSE=0` desactivas toda la reutilización.

Con disk5 en modelos de expertos compatibles, el chat procesa los expertos disponibles mientras terminan las otras lecturas (`MODEL_EXPERT_READY=1`). Al elegir DFlash se activan la ruta rápida, la KV de 16 bits del borrador, la recuperación del prefijo aceptado y la verificación compartida. En modelos de expertos se selecciona automáticamente el kernel de verificación. En binarios con `compact_greedy_q4`, el chat greedy calcula el máximo directamente en la cabeza Q4. DFlash puede seleccionar 16.384 filas cuando el binario anuncia `draft_shortlist`. El modelo principal verifica el vocabulario completo. Los ajustes explícitos tienen prioridad.

El modelo principal recupera el estado recurrente del punto de control. El borrador reutiliza las proyecciones confirmadas y las activaciones pendientes en memoria sin guardar otra copia en disco. Cada modelo conserva su propia caché KV. `dflash_reused_kv` cuenta las posiciones del borrador ya proyectadas y puede ser menor que `reused_tokens`. Si se supera la ventana del búfer circular, ambos modelos vuelven a procesar todo el prompt. La reutilización parcial de `MODEL_REUSE=turn` sigue desactivada con DFlash.

Con `MODEL_REUSE=turn`, `MODEL_TURN_PREFIX=N` guarda un punto de control adicional después de los primeros N tokens de una entrada más larga. Cuando la solicitud cambia después del prefijo común, el runtime verifica los ID y recupera el último punto de control válido. Si la entrada termina exactamente en N y solo coincide el punto del prefijo, se vuelve a calcular porque faltan los logits finales. Los dos puntos de control comparten los registros KV de disk5. `MODEL_TURN_FP16=1` reduce a la mitad la parte de DeltaNet en cada punto de control. Ambas opciones están desactivadas por defecto y pueden cambiar los ID generados. Dividir el prefill y guardar el punto adicional puede demorar la primera solicitud.

El MoE también tiene una caché para los pesos de los expertos. El archivo auxiliar está ordenado por uso en la calibración. Un presupuesto menor que el archivo se dedica por completo a los espacios reutilizables, que arrancan con los expertos más usados hasta un cuarto del presupuesto. Un presupuesto que cubre el archivo lo mapea completo. `MODEL_MEMORY` cubre el núcleo, los búferes de trabajo, KV y los expertos dentro del proceso.

`MODEL_BUDGET` limita el nivel de expertos sujeto al mínimo de espacios para un token. `METRICS` muestra reutilización, memoria residente y comprimida, aciertos de caché y bytes leídos de los expertos. [Residencia de expertos](../../../runtime/native.c#L2419), [estado y métricas](../../../runtime/native.c)

Tiene prioridad el número de slots medido al compilar para el mismo presupuesto. Con `MODEL_SLOTS=N` se escoge a mano, y la parte del presupuesto que no ocupan los slots pasa a ser un prefijo mapeado fijo ([mediciones](../../measurements/qwen4-expert-residency-m4.md)). `serve` bloquea los slots en memoria. Si el sistema rechaza parte del bloqueo, cerca de 9,8 GiB en un Mac de 16 GB, lo avisa y descarta los slots que no pudo bloquear. Para un paquete ordenado por frecuencia, `link-staged --expert-order SHA256:/ruta/absoluta` aplica a la copia de trabajo el perfil generado por `tools/draft_routes.py --expert-order FILE`. El runtime puede unir dos lecturas adyacentes con `MODEL_EXPERT_PAIR=1`.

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
