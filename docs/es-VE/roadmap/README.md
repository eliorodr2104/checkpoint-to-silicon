# Hoja de ruta de Checkpoint to Silicon (C2Si)

[English](../../en/roadmap/README.md) · [Italiano](../../it/roadmap/README.md) · **Español VE**

[Consultar por estado](../../roadmap/status.md) · [Resultados de las mediciones](../measurements/results.md)

El primer paso es terminar la compilación real de Inkling 2 Mini y comprobarla con el runtime nativo. Hay que medir el decode y el prefill en frío por separado, con la misma memoria y calidad. Si solo cambia el runtime, se reutilizan los archivos ya generados. Luego siguen el contexto largo, Qwen3-30B-A3B y la composición genérica de Qwen4.

Cada ficha incluye prioridad, dependencias, criterios de aceptación en español y pruebas. `Tiny` identifica lo verificado con un modelo pequeño de prueba. `Real` corresponde al checkpoint a la escala prevista. `Implemented` indica que el código está disponible. `Complete` cierra el trabajo descrito en la ficha. `Deferred` pasa las pruebas a una fase posterior. Los tiempos de compilación y las estimaciones de velocidad sirven para comparar.

## Inkling 2 Mini

- [Compilación en 4 GiB](../../roadmap/inkling.md#ink-build) · [Gate nativo](../../roadmap/inkling.md#ink-gate) · [Reajuste del router](../../roadmap/inkling.md#ink-refit)
- [Kernels de decode y sincronización](../../roadmap/inkling.md#ink-decode) · [Lectura anticipada y slots de expertos](../../roadmap/inkling.md#ink-prefetch)
- [Pesos de DSpark](../../roadmap/inkling.md#ink-mtp-data) · [Validación de DSpark](../../roadmap/inkling.md#ink-mtp)
- [Pasadas del bucle y bits por experto](../../roadmap/inkling.md#ink-loop) · [Cabezal para inglés e italiano](../../roadmap/inkling.md#ink-vocab)
- [Prefill en frío, reutilización de prefijos y Metal híbrido](../../roadmap/inkling.md#ink-prefill)

## Compilador y validación

- [Costo de compilación](../../roadmap/compiler.md#cmp-cost) · [Memoria del compilador](../../roadmap/compiler.md#cmp-memory)
- [Gate por muestreo y completo](../../roadmap/compiler.md#cmp-sample) · [Referencia en frío](../../roadmap/compiler.md#cmp-reference)
- [Ajuste de KV, SME y propuestas](../../roadmap/compiler.md#cmp-tune) · [Cachés y archivos reutilizables](../../roadmap/compiler.md#cmp-cache)
- [Sensibilidad MoE y calibración del bucle](../../roadmap/compiler.md#cmp-sens) · [Kernels del compilador y factorización por bloques](../../roadmap/compiler.md#cmp-audit)

## Confiabilidad y hardware

- [Atención SME con KV circular](../../roadmap/runtime.md#run-ring) · [Memoria total del runtime](../../roadmap/runtime.md#run-memory)
- [Archivos de prueba y puntajes de referencia](../../roadmap/runtime.md#run-tests) · [Arranque silencioso de serve](../../roadmap/runtime.md#run-log) · [Compatibilidad de herramientas](../../roadmap/runtime.md#run-tools)
- [Pipelines Metal sin conexión](../../roadmap/runtime.md#run-metal) · [Trabajo pendiente de SME](../../roadmap/runtime.md#run-sme) · [Kernels Metal](../../roadmap/runtime.md#run-gpu-kernels) · [Pesos para LUTI4 y ANE](../../roadmap/runtime.md#run-format)

## Contexto largo y próximos modelos

- [Bases de KV y YaRN](../../roadmap/models.md#ctx-base) · [Atención selectiva](../../roadmap/models.md#ctx-select) · [Traza de localidad](../../roadmap/models.md#ctx-trace) · [Nivel en SSD](../../roadmap/models.md#ctx-spill)
- [Lectura anticipada de KV](../../roadmap/models.md#ctx-prefetch) · [Opciones de contexto](../../roadmap/models.md#ctx-options) · [Validación de contexto largo](../../roadmap/models.md#ctx-qualify)
- [Qwen3-30B-A3B](../../roadmap/models.md#model-qwen3) · [Qwen4-35B-A3B genérico](../../roadmap/models.md#model-qwen4) · [Funciones opcionales para MoE y Qwen4](../../roadmap/models.md#model-options) · [Energía y comparaciones externas](../../roadmap/models.md#model-compare)

Los estados y las pruebas se actualizan en las [fichas compartidas](../../roadmap/README.md).

## Leer una ficha como una pregunta que se puede comprobar

Tomemos la [evaluación nativa de Inkling](../../roadmap/inkling.md#ink-gate). La búsqueda en C registró +5,531% de perplejidad en código para un candidato concreto. La [tabla de formatos emitidos](../../measurements/evidence.md#expert-widths-in-the-linked-inkling-build) identifica qué quedó en el archivo.

Falta determinar qué predice el ejecutable sobre textos reservados en prefill y decode. La respuesta corresponde a la ficha de evaluación, con el checkpoint, la configuración, las filas evaluadas y las diferencias medidas. Un kernel más rápido, un archivo más pequeño y una prueba tiny que concuerda con la referencia responden preguntas distintas. [Cómo evaluar el ejecutable](../measurements/protocol.md)

---

[Índice](../README.md) · [Anterior · CLI y chat](../interfaces/cli-and-chat.md)
