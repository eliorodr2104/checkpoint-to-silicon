# Checkpoint to Silicon — C2Si

[English](../en/README.md) · [Italiano](../it/README.md) · **Español VE**

*“See to see”* · Edición en Español VE

En una Mac con memoria unificada, ¿puede la CPU competir al generar tokens mientras se controlan el tamaño del modelo, el error de predicción y la energía? C2Si lee la configuración y los tensores del checkpoint, ajusta la precisión al modelo y genera un plan de ejecución nativo con los pesos empaquetados. En un modelo denso, el ejecutable incluye los pesos principales. Un modelo de mezcla de expertos añade un archivo que se lee por demanda. [Comienza por la tesis](thesis/README.md)

## Guía de lectura

- [Argumento y evidencia](thesis/README.md)
- [Cómo funciona la compilación](compiler/pipeline.md)
- [Precisión mixta y archivo de pesos](compiler/weights/mixed-precision.md)
- [Expertos ternarios y poda](compiler/weights/experts.md)
- [Prefill, decode y verificación de propuestas](runtime/decode-and-prefill.md)
- [Contexto, caché KV y reutilización del prefijo](runtime/context-and-cache.md)
- [Unidades de ejecución y criterios de selección](hardware/execution-units.md)
- [Instrucciones en ensamblador y funciones en C](hardware/assembly-and-c.md)
- [RAM, disco y energía](hardware/memory-and-energy.md)
- [Modelos y tecnologías compatibles](support/matrix.md)
- [CLI, protocolo de tokens y chat](interfaces/cli-and-chat.md)
- [Cómo medimos](measurements/protocol.md)
- [Resultados y comparación con Ollama](measurements/results.md)
- [Preguntas y resultados de investigación](research/README.md)
- [Hoja de ruta y trabajo terminado](roadmap/README.md)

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

## Estructura y pruebas

El compilador está en `src/`. El ajuste de los pesos está en `src/quant/` y `src/analysis/`. Los planes generados llaman las rutinas de `runtime/`. El cliente de chat está en `frontend/chat/`. `tests/` contiene pruebas de paridad e integración, `tools/` prepara y evalúa los datos y `bench/` aísla las rutinas. `make runtime-check` revisa la sintaxis del entorno de ejecución. `make test` y `make features` requieren sus checkpoints y datos de prueba locales. [Mapa de los archivos fuente](compiler/pipeline.md) · [Requisitos de compilación y prueba](../../README.md#tests)
