# CLI del compilador y chat

[English](../../en/interfaces/cli-and-chat.md) · [Italiano](../../it/interfaces/cli-and-chat.md) · **Español VE**

`build/c2si` lee el checkpoint y produce un ejecutable. El ejecutable recibe identificadores de tokens. El cliente de chat en Python traduce el texto a ese formato y convierte la salida de vuelta en texto. [CLI del compilador](../../../src/main.c) · [Entrada nativa](../../../runtime/native.c) · [Cliente de chat](../../../frontend/chat/run.py)

## Compilar un checkpoint

Ejecuta el ejemplo desde la raíz del repositorio cuando estén disponibles el compilador, el checkpoint y los corpus.

```sh
MODEL_DIR=data/models/qwen2.5-0.5b-instruct
build/c2si inspect "$MODEL_DIR"
build/c2si compile "$MODEL_DIR" -o build/qwen --target host --reduction 70 --corpora data/corpora
build/qwen info
```

Usa `build/c2si inspect "$MODEL_DIR" --metadata-only` para revisar los encabezados safetensors y, en checkpoints divididos, el índice de pesos. El comando detecta fragmentos faltantes, encabezados inválidos y archivos truncados antes de disponer de una receta. El resultado cubre el esquema del checkpoint y deja pendientes la ejecución y el lowering.

Si el checkpoint trae el tokenizador en una carpeta aparte, indica esa carpeta. Por ejemplo, `build/c2si tokenize "$MODEL_DIR/tokenizer-compat" --ordinary < input.txt` lee el `tokenizer.json` local y trata las cadenas de los tokens añadidos como texto ordinario. La exportación del tokenizador define los identificadores de control declarados. Verifica por separado la codificación de chat del proveedor.

Para un prompt ya formateado, usa `build/c2si tokenize TOKENIZER_DIR --segments segments.json`. El archivo contiene un arreglo de objetos con una cadena `text` y un booleano `control`. Usa `true` para los delimitadores confiables y `false` para el contenido del usuario. El tokenizador codifica cada segmento por separado y concatena los identificadores.

El comando también acepta `--segments -` para leer el JSON desde la entrada estándar. Puedes pasar directamente el archivo `OUTPUT.tokenizer.json` que acompaña al ejecutable.

- `inspect` muestra la composición reconocida. `tokenize` convierte el texto en `COUNT ID ...`. El comando `score` del compilador evalúa esos identificadores con la referencia original en C.
- `compile` busca un candidato que cumpla la calidad pedida para los modelos densos compatibles. Para MoE, indica `--budget` o `--reduction`, o un plan de bits con `--bits FILE`. `--quality` fija el aumento de perplejidad permitido. `--target host` mide las opciones aplicables del runtime en este Mac. Un perfil conocido o guardado aporta esos ajustes sin pasar por esa medición local.
- `--memory GIB` asigna el presupuesto para compilar y evaluar el binario. `--cache DIR` reutiliza segmentos compatibles de la calibración. `--sensitivity FILE` conserva las mediciones de sensibilidad. Las etapas `bits`, `quantize`, `lower` y `link` se pueden ejecutar por separado. `--keep-build DIR` guarda `schedule.h`, `forward.h`, `weights.bin` y el archivo de expertos, si aplica, para repetir el enlace. `gate` evalúa un ejecutable existente. `link` usa el plan y los pesos guardados para recompilar únicamente el runtime.
- Usa `build/c2si link schedule.h weights.bin OUTPUT --target m4` para recuperar el destino de CPU de una compilación M4 guardada. `link` acepta los mismos destinos y perfiles JSON que `compile`. `--target host` identifica esta Mac y usa los ajustes que ya quedaron guardados en el schedule. La forma con tres argumentos usa `-mcpu=native`.
- Para generar un nuevo plan de ejecución a partir de una calibración previa, usa `lower --bits FILE --cache DIR --cache-only on --reconstruct off`. Se necesitan registros compatibles para todos los segmentos. Si falta un registro o está dañado, el compilador se detiene antes de recalibrar ese segmento.
- Para proponer distintos anchos de bits para las proyecciones de los expertos a partir de una tabla de sensibilidad existente, usa `bits --domain-alloc candidates --projection-candidates on --sensitivity FILE --require-pooled on`. El compilador comprueba la tabla antes de ejecutar el modelo para medir la sensibilidad. Puede recuperar los errores por dominio que falten a partir de las filas de calibración. El JSON contiene los planes que se evaluarán en los paneles de búsqueda.
- Con `--verification sample`, el compilador evalúa una fila reservada por dominio tanto en prefill como en decode. El informe separa la muestra de la comparación entre el ejecutable y C en las filas de búsqueda. El modo de muestra conserva el binario aunque un dominio supere el límite y deja `passed_quality_gate` en false. El modo predeterminado `--verification full` ejecuta la evaluación completa.
- Usa `--verification search` para comparar el ejecutable nativo con la referencia cuantizada en C usando solo las filas de búsqueda. El compilador omite tanto la referencia como la evaluación nativa en los paneles reservados. El informe indica si el ejecutable y C concuerdan y deja pendiente la evaluación completa.
- La compilación produce el ejecutable, `OUTPUT.json` o el archivo elegido con `--report` y los archivos del tokenizador disponibles junto al binario. MoE usa `OUTPUT.experts`. Revisa el código de salida y el informe. El ejecutable puede quedar en disco si falla la validación de calidad contra el checkpoint.

[Opciones del compilador](../../spec.md) · [Flujo y archivos de salida](../compiler/pipeline.md) · [Código del informe y las pruebas de calidad](../../../src/compile.c)

## Enviar identificadores directamente

```sh
printf '4 11 12 13 14\n' | build/qwen generate 2
printf 'generate 2 4 11 12 13 14\n' | build/qwen serve
```

`generate MAX_TOKENS` emite líneas `TOKEN ID` y termina con `METRICS` seguido de un objeto JSON. Los argumentos opcionales para muestrear son `TEMPERATURE TOP_K TOP_P SEED`. Una solicitud a `serve` empieza con `generate MAX_TOKENS` o `bench PREFILL_TOKENS`, seguido de `COUNT ID ...`. Lee hasta la línea de métricas antes de enviar la próxima solicitud. `bench` ejecuta la continuación suministrada y `score` evalúa las secuencias recibidas. `logits PREFIX_TOKENS` escribe los puntajes FP32 sin procesar para el vocabulario. [Código del protocolo](../../../runtime/native.c) · [Prefill y decodificación](../runtime/decode-and-prefill.md)

## Chatear desde la terminal

Instala las dependencias de Python de `tools/requirements.txt`. El ejemplo indica al cliente el binario compilado y los metadatos del checkpoint correspondiente.

```sh
python3 frontend/chat/run.py --binary build/qwen --model "$MODEL_DIR" --chat --greedy --metrics
```

Antes de tokenizar, compilar o usar el chat con un checkpoint Qwen4-35B-A3B descargado, prepara el códec local.

```sh
python3 tools/stage_qwen4_tokenizer.py "$MODEL_DIR"
```

El script verifica los archivos de la revisión `e45bb9529f2e6c3f4c2c91984926a3e1619f296d`. Comprueba los 248.044 rangos de bytes ordinarios, completa los 276 ID de control y crea `c2si-tokenizer/` y `tokenizer-source.json`. La declaración selecciona texto ordinario para los corpus. Cada ejecución posterior verifica y reutiliza los mismos archivos. El script conserva los originales y solo utiliza datos locales. El chat nativo admite mensajes de texto y el nivel de razonamiento.

Para el chat de texto de Qwen4, el cliente reconoce `c2si_chat_protocol: qwen4-text-v1` o la clase `Qwen4Tokenizer` en la configuración del tokenizador. El contenido de cada rol se codifica por separado de los delimitadores del protocolo. Las opciones son `--effort off|low|high|xhigh`, con `high` como valor predeterminado. `--raw` codifica texto sin formato. Si la compilación usa un `tokenizer-source.json` explícito, guarda la configuración del modelo y de la generación junto al ejecutable. Pasa ese directorio a `--model` y conserva el informe para verificar los hashes.

Indica el directorio del checkpoint con `--model`. El cliente busca allí los archivos del tokenizador sin prefijo. Los archivos que el compilador coloca junto al ejecutable llevan el nombre del binario como prefijo.

El cliente usa el tokenizador y la plantilla de chat del checkpoint, muestra el texto a medida que llega y mantiene un proceso nativo para los turnos greedy. Con muestreo abre un proceso `generate` por turno. Usa `--prompt` para pedir una sola respuesta o `--max-tokens` para limitarla.

Una línea vacía o Ctrl-D cierra el cliente. `/reset` limpia la conversación. Las TUI del compilador y del chat están previstas. Hoy están disponibles la CLI y el cliente de terminal en Python. [Opciones del cliente](../../../frontend/chat/run.py) · [Interfaces](../../../frontend/README.md) · [Dependencias](../../../tools/requirements.txt)

## Sigue una frase desde el terminal hasta el ejecutable

1. **De mensajes a ID.** Dentro de `main`, `reply` aplica la plantilla del checkpoint y llama al tokenizador con `add_special_tokens=False`. La plantilla ya escribió los marcadores de rol. El cliente comprueba que la entrada tenga contenido, que los ID estén en el vocabulario y que quede espacio para la respuesta. Cambiar la plantilla puede producir otra solicitud numérica para el mismo texto visible. [Preparación de la solicitud](../../../frontend/chat/run.py#L157)
2. **De ID a predicciones.** `Engine.request` envía la cantidad de ID y los ID. Mantiene un proceso `serve` para solicitudes greedy y arranca `generate` con los parámetros elegidos para el muestreo. Del lado nativo, `run_tokens` distingue la entrada de una continuación suministrada, comprueba el reúso y ejecuta prefill y decode. [Envío al proceso](../../../frontend/chat/run.py#L41) · [Entrada al runtime](../../../runtime/native.c#L4003)
3. **De predicciones a texto.** `Engine.stream` lee las líneas `TOKEN`, retiene las secuencias UTF-8 incompletas e interpreta los marcadores que separan razonamiento y respuesta. La línea `METRICS` cierra la solicitud greedy. El cliente incorpora la respuesta visible al historial y construye el siguiente prompt con la plantilla. [Lectura de la respuesta](../../../frontend/chat/run.py#L63) · [Cuándo se puede reutilizar el prefijo](../runtime/context-and-cache.md)

---

[Índice](../README.md) · [Anterior · Modelos compatibles](../support/matrix.md) · [Siguiente · Hoja de ruta](../roadmap/README.md)

Si el modelo termina sin dar una respuesta visible, el cliente indica si agotó el presupuesto de tokens o emitió un token de fin. El historial interactivo conserva los turnos completados. El razonamiento se muestra en el terminal por stderr. Usa `--show-reasoning` para incluirlo cuando redirijas stderr.
