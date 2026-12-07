# Checkpoint to Silicon — C2Si

[English](../en/README.md) · [Italiano](../it/README.md) · **Español VE**

*“See to see”* · Edición en Español VE

En una Mac con memoria unificada, ¿puede la CPU competir al generar tokens mientras se controlan el tamaño del modelo, el error de predicción y la energía? C2Si lee la configuración y los tensores del checkpoint, ajusta la precisión al modelo y genera un plan de ejecución nativo con los pesos empaquetados. En un modelo denso, el ejecutable incluye los pesos principales. Un modelo de mezcla de expertos añade un archivo que se lee por demanda. [Comienza por la tesis](thesis/README.md)

## Cómo leer el manual

**¿Es tu primera visita?** Empieza por [la tesis](thesis/README.md). Relaciona el costo de compilar con la ganancia durante el uso e identifica los experimentos en los que esa ventaja desaparece. Después [sigue la capa 8 de Inkling](thesis/inkling.md), desde un par de números en el encabezado generado hasta la lectura de un experto en la Mac.

| Parte | Pregunta | Capítulos en orden de lectura |
|---|---|---|
| I. Representar el modelo | ¿Qué decisiones pueden tomarse antes de recibir una entrada? | [Del checkpoint al ejecutable](compiler/pipeline.md) → [Ajustar una matriz](compiler/weights/mixed-precision.md) → [Asignar bits a los expertos](compiler/weights/experts.md) → [Compartir o sustituir una matriz](compiler/weights/matrix-reuse.md) |
| II. Ejecutar una solicitud | ¿En qué se invierten tiempo y memoria al procesar un token? | [Prefill y decode](runtime/decode-and-prefill.md) → [Contexto, KV y reutilización del prefijo](runtime/context-and-cache.md) → [Unidades de ejecución](hardware/execution-units.md) → [Ensamblador y C](hardware/assembly-and-c.md) → [Memoria y energía](hardware/memory-and-energy.md) |
| III. Poner a prueba la tesis | ¿Qué comparaciones permiten respaldarla? | [Protocolo](measurements/protocol.md) → [Resultados y comparación con Ollama](measurements/results.md) → [Decisiones de investigación](research/README.md) |
| IV. Usar o ampliar C2Si | ¿Qué composiciones e interfaces están disponibles? | [Modelos y tecnologías compatibles](support/matrix.md) → [CLI y chat](interfaces/cli-and-chat.md) → [Hoja de ruta y evidencias](roadmap/README.md) |

## Prueba el compilador en tu equipo

El nombre del repositorio es `checkpoint-to-silicon`. El comando del compilador es `build/c2si`. Los scripts existentes también pueden usar `build/modelc`. Desde la raíz del proyecto, en Apple Silicon con las herramientas de Apple instaladas, puedes inspeccionar un checkpoint local así:

```sh
make -j1
build/c2si inspect data/models/qwen2.5-0.5b-instruct
```

Para esta compilación densa, coloca el checkpoint y los corpus en inglés e italiano en las rutas del ejemplo. El cliente de chat requiere las dependencias de [requirements](../../tools/requirements.txt).

```sh
build/c2si compile data/models/qwen2.5-0.5b-instruct -o build/qwen \
  --target host --reduction 70 --corpora data/corpora
build/qwen info
python3 frontend/chat/run.py --binary build/qwen --model data/models/qwen2.5-0.5b-instruct --chat --metrics
```

## Qué muestran los resultados

En la comparación con Qwen 0.5B en M4, la CPU fue más rápida al decodificar y la GPU al procesar una entrada de 512 tokens. Las compilaciones densas de Qwen pasaron las pruebas nativas en inglés e italiano. Los resultados de Qwen3-30B-A3B e Inkling son parciales y usan protocolos distintos. [Resultados y condiciones](measurements/results.md)

Con una entrada de 29 tokens en italiano, Inkling generó los mismos 32 tokens con límites de RAM total de 4, 6 y 8 GiB. Las pruebas permiten distinguir el efecto de mantener más pesos en RAM del efecto de anticipar menos lecturas de expertos. [Velocidad de Inkling y lecturas de expertos](measurements/inkling-runtime.md)

## Estructura y pruebas

El compilador está en `src/`. El ajuste de los pesos está en `src/quant/` y `src/analysis/`. Los planes generados llaman las rutinas de `runtime/`. El cliente de chat está en `frontend/chat/`. `tests/` contiene pruebas de paridad e integración, `tools/` prepara y evalúa los datos y `bench/` aísla las rutinas. `make runtime-check` revisa la sintaxis del entorno de ejecución. `make test` y `make features` requieren sus checkpoints y datos de prueba locales. [Mapa de los archivos fuente](compiler/pipeline.md) · [Requisitos de compilación y prueba](../../README.md#tests)
