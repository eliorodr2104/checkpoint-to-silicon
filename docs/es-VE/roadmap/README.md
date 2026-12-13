# Hoja de ruta de Checkpoint to Silicon (C2Si)

[English](../../en/roadmap/README.md) · [Italiano](../../it/roadmap/README.md) · **Español VE**

[CMP-CERTIFY](../../roadmap/compiler.md#cmp-certify) · Certificar un modelo compilado

[Consultar por estado](../../roadmap/status.md) · [Resultados de las mediciones](../measurements/results.md) · [Todos los IDs de la revisión original, de P0 a P3](../../roadmap/README.md#architectural-review)

C2Si compiló por etapas el ejecutable de texto de Qwen4-35B-A3B y verificó una respuesta en la interfaz de terminal. Las mediciones nativas cortas cubren solicitudes de 64 y 256 tokens. Queda pendiente la evaluación independiente con la referencia BF16. [Prueba funcional del 35B](../../measurements/qwen4-standalone.json) · [Mediciones nativas](../../measurements/qwen4-native-3g.json)

Volver a medir Qwen3-30B-A3B requeriría recuperar su checkpoint y compilar de nuevo el ejecutable.

Cada ficha incluye prioridad, dependencias, criterios de aceptación en español y pruebas. `Tiny` identifica lo verificado con un modelo pequeño de prueba. `Real` corresponde al checkpoint a la escala prevista. `Implemented` indica que el código está disponible. `Complete` cierra el trabajo descrito en la ficha. `Deferred` pasa las pruebas a una fase posterior. Los tiempos de compilación y las estimaciones de velocidad sirven para comparar.

La vista por estado agrupa en **Pendiente de mediciones** las fichas que ya tienen una ruta de comparación. Cada ficha enlaza el código e indica qué prueba falta para validarlo.

## Próximas prioridades P0 de precisión mixta

Las primeras cuatro fichas implementan y validan los formatos en modelos pequeños. La quinta compila un candidato Qwen4 para compararlo con el ejecutable Q4 actual.

[CMP-PROJECTION-PRECISION](../../roadmap/compiler.md#cmp-projection-precision) → [CMP-TERNARY-FIT](../../roadmap/compiler.md#cmp-ternary-fit) → [CMP-TERNARY-KERNELS](../../roadmap/compiler.md#cmp-ternary-kernels) → [RUN-COMPACT-EXPERTS](../../roadmap/runtime.md#run-compact-experts) → [MODEL-QWEN4-MIXED](../../roadmap/models.md#model-qwen4-mixed)

## Cómo cambia el orden de trabajo con la revisión de arquitectura

El primer experimento parte de un solo checkpoint ya enlazado. Mide por separado el prefill con un prompt nuevo y el decode greedy. Conserva los pesos y repite las mismas entradas con 6 y 8 GiB de memoria del runtime. El límite de 4 GiB durante la compilación corresponde a otro proceso. Una referencia externa temprana da contexto. La calidad para publicar se comprueba en los cinco dominios reservados.

- **P0 · Atribuir las mejoras** · [MODEL-ABLATION · Comparaciones con pesos fijos](../../roadmap/models.md#model-ablation)
- **P1 · Asignar la precisión numérica** · [CMP-DOMAIN-ALLOC · Repartir los bits por dominio](../../roadmap/compiler.md#cmp-domain-alloc) · [CMP-COST-MODEL · Medir el costo de cada formato](../../roadmap/compiler.md#cmp-cost-model) · [CMP-PARETO · Comparar candidatos](../../roadmap/compiler.md#cmp-pareto)
- **P1 · Reducir las esperas en decode** · [RUN-EXPERT-LOCALITY · Trazar las transiciones del enrutador](../../roadmap/runtime.md#run-expert-locality) · [RUN-PERSISTENT-SCHED · Probar workers persistentes](../../roadmap/runtime.md#run-persistent-sched)
- [RUN-PREFETCH-BUDGET · Profundidad de prefetch fuera del intervalo de memoria medido](../../roadmap/runtime.md#run-prefetch-budget)
- [RUN-EXPERT-SCHEDULER · Estimar la espera evitable de cada lectura de expertos](../../roadmap/runtime.md#run-expert-scheduler)
- **P2 · Cambiar el cálculo generado** · [CMP-KERNEL-IR · Especializar los kernels costosos](../../roadmap/compiler.md#cmp-kernel-ir) · [CMP-PASS-PIPELINE · Verificar fusiones reutilizables](../../roadmap/compiler.md#cmp-pass-pipeline) · [CMP-MEMORY-PLAN · Reutilizar buffers temporales](../../roadmap/compiler.md#cmp-memory-plan)
- **P2 · Elegir un plan bajo presión** · [RUN-ADAPTIVE-PLAN · Elegir entre planes precompilados](../../roadmap/runtime.md#run-adaptive-plan)

El compilador especializa el código del forward, las constantes y la disposición de los datos. Las matrices comprimidas siguen en el ejecutable y en el archivo de expertos. En la comparación histórica del modelo denso, los 296 MB frente a 397 MB también reflejan diferencias de formato y configuración. Para aislar la generación de código se necesitan los mismos pesos y kernels. Si se ahorra tiempo por solicitud con calidad equivalente, divide el tiempo de compilación entre ese ahorro para estimar cuántas solicitudes hacen falta para amortizarlo. [Qwen2.5 / Ollama](../measurements/results.md)

Mantén fijos la partición del corpus y los IDs de los tokens en cada comparación. Una prueba pequeña puede justificar un prototipo. Para activarlo hacen falta resultados de calidad con datos reservados y mediciones de extremo a extremo al presupuesto establecido. Luego vienen el contexto largo, desde la selección de páginas hasta la traza y el SSD, y las demás composiciones Qwen.

## Inkling 2 Mini

- [Compilación en 4 GiB](../../roadmap/inkling.md#ink-build) · [Gate nativo](../../roadmap/inkling.md#ink-gate) · [Reajuste del router](../../roadmap/inkling.md#ink-refit)
- [Kernels de decode y sincronización](../../roadmap/inkling.md#ink-decode) · [Lectura anticipada y slots de expertos](../../roadmap/inkling.md#ink-prefetch)
- [Pesos de DSpark](../../roadmap/inkling.md#ink-mtp-data) · [Validación de DSpark](../../roadmap/inkling.md#ink-mtp)
- [Pasadas del bucle y bits por experto](../../roadmap/inkling.md#ink-loop) · [Cabezal para inglés e italiano](../../roadmap/inkling.md#ink-vocab)
- [Prefill en frío, reutilización de prefijos y Metal híbrido](../../roadmap/inkling.md#ink-prefill)

## Próximos trabajos sobre expertos y compilación

- Lectura anticipada y retención · [RUN-IO-DEADLINE](../../roadmap/runtime.md#run-io-deadline) · [RUN-LOOP-RETENTION](../../roadmap/runtime.md#run-loop-retention)
- Asignación de bits e interacción de errores · [CMP-ROBUST-ALLOC](../../roadmap/compiler.md#cmp-robust-alloc) · [CMP-ERROR-PROPAGATION](../../roadmap/compiler.md#cmp-error-propagation)
- Reutilización de compilaciones y costos medidos · [CMP-INCREMENTAL-SEARCH](../../roadmap/compiler.md#cmp-incremental-search) · [CMP-CLOSED-LOOP](../../roadmap/compiler.md#cmp-closed-loop)
- Borradores y funcionamiento prolongado · [CMP-DRAFT](../../roadmap/compiler.md#cmp-draft) · [RUN-IO-ENERGY](../../roadmap/runtime.md#run-io-energy) · [MODEL-SUSTAINED](../../roadmap/models.md#model-sustained)

## Compilador y validación

- [Costo de compilación](../../roadmap/compiler.md#cmp-cost) · [Memoria del compilador](../../roadmap/compiler.md#cmp-memory)
- [Gate por muestreo y completo](../../roadmap/compiler.md#cmp-sample) · [Referencia en frío](../../roadmap/compiler.md#cmp-reference)
- [Ajuste de KV, SME y propuestas](../../roadmap/compiler.md#cmp-tune) · [Cachés y archivos reutilizables](../../roadmap/compiler.md#cmp-cache)
- [Sensibilidad MoE y calibración del bucle](../../roadmap/compiler.md#cmp-sens) · [Kernels del compilador y factorización por bloques](../../roadmap/compiler.md#cmp-audit)

## Confiabilidad y hardware

- [Atención SME con KV circular](../../roadmap/runtime.md#run-ring) · [Memoria total del runtime](../../roadmap/runtime.md#run-memory)
- [Archivos de prueba y puntajes de referencia](../../roadmap/runtime.md#run-tests) · [Arranque silencioso de serve](../../roadmap/runtime.md#run-log) · [Compatibilidad de herramientas](../../roadmap/runtime.md#run-tools)
- [Pipelines Metal sin conexión](../../roadmap/runtime.md#run-metal) · [Trabajo pendiente de SME](../../roadmap/runtime.md#run-sme) · [Kernels Metal](../../roadmap/runtime.md#run-gpu-kernels) · [Experto compartido y lecturas hyper](../../roadmap/runtime.md#run-metal-branches) · [Pesos para LUTI4 y ANE](../../roadmap/runtime.md#run-format)

## Contexto largo y próximos modelos

- [Bases de KV y YaRN](../../roadmap/models.md#ctx-base) · [Atención selectiva](../../roadmap/models.md#ctx-select) · [Traza de localidad](../../roadmap/models.md#ctx-trace) · [P0 · Lectura desde SSD](../../roadmap/models.md#ctx-spill)
- [Lectura anticipada de KV](../../roadmap/models.md#ctx-prefetch) · [Opciones de contexto](../../roadmap/models.md#ctx-options) · [Validación de contexto largo](../../roadmap/models.md#ctx-qualify)
- [Qwen3-30B-A3B](../../roadmap/models.md#model-qwen3) · [Qwen4-35B-A3B genérico](../../roadmap/models.md#model-qwen4) · [Funciones opcionales para MoE y Qwen4](../../roadmap/models.md#model-options) · [Energía y comparaciones externas](../../roadmap/models.md#model-compare)
- [MODEL-LOOP-ADAPTER · Adaptadores de profundidad recurrente después de validar Qwen4](../../roadmap/models.md#model-loop-adapter)

Los estados y las pruebas se actualizan en las [fichas compartidas](../../roadmap/README.md).

## Leer una ficha como una pregunta que se puede comprobar

Tomemos la [evaluación nativa de Inkling](../../roadmap/inkling.md#ink-gate). La búsqueda en C registró +5,531% de perplejidad en código para un candidato concreto. La [tabla de formatos emitidos](../../measurements/evidence.md#expert-widths-in-the-linked-inkling-build) identifica qué quedó en el archivo.

Falta determinar qué predice el ejecutable sobre textos reservados en prefill y decode. La respuesta corresponde a la ficha de evaluación, con el checkpoint, la configuración, las filas evaluadas y las diferencias medidas. Un kernel más rápido, un archivo más pequeño y una prueba tiny que concuerda con la referencia responden preguntas distintas. [Cómo evaluar el ejecutable](../measurements/protocol.md)

---

[Índice](../README.md) · [Anterior · CLI y chat](../interfaces/cli-and-chat.md)
