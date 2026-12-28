# CLI del compilador y chat

[English](../../en/interfaces/cli-and-chat.md) · [Italiano](../../it/interfaces/cli-and-chat.md) · **Español VE**

`build/c2si` lee el checkpoint y produce un ejecutable. El ejecutable recibe identificadores de tokens. El cliente de chat en Python traduce el texto a ese formato y convierte la salida de vuelta en texto. [CLI del compilador](../../../src/main.c) · [Entrada nativa](../../../runtime/native.c) · [Cliente de chat](../../../frontend/chat/run.py)

## Chat en la terminal

Con el entorno de Python del chat activo, ejecuta `make install-cli` una vez desde el repositorio de C2Si. Compila la interfaz con ncurses e instala el comando `c2si` en `~/.local/bin`. Luego, desde la carpeta de cualquier proyecto, ejecuta

```sh
c2si
```

El chat abre con el primer modelo detectado. Escribes en el recuadro de abajo, que crece con el texto. La línea de encima muestra el modelo, qué está haciendo, la velocidad, la memoria en uso y el contexto. `/status` explica cada número y agrega el tiempo hasta el primer token, los tokens del prompt reutilizados, la caché de expertos y la caché KV. Abre el selector con Tab o `/model`. Selecciona con ↑/↓ y pulsa Enter. Al cambiar de modelo se inicia una sesión nueva.

Abre Settings con Ctrl-S o `/settings`. Usa `/effort`, `/ram`, `/context` o `/output` para ir directo al ajuste. Por ejemplo, `/ram 4` asigna un presupuesto de 4 GiB al runtime y `/context 8192` pide un límite de 8.192 tokens. Puedes llegar hasta el límite nativo del modelo. La memoria residente que mide el sistema operativo puede ser distinta del presupuesto del runtime. Los ajustes valen para la sesión y se aplican entre turnos, conservando el historial y lo que hayas escrito en el campo de entrada. El límite de contexto incluye la entrada y la respuesta. Si la conversación ya ocupa la ventana solicitada, la interfaz lo indica y conserva el límite actual.

El presupuesto de RAM arranca en la mitad de la memoria del Mac, y nunca en menos que los pesos más 1 GiB. Un modelo con un archivo `.experts` recibe más, porque cada experto que se queda en RAM es una lectura menos del SSD por cada token: toda la memoria menos 7 GiB, hasta lo que ocupan todos sus expertos. Si al abrir el chat hay más de 6 GiB en uso, deja esos y 1 GiB más, porque bajo presión de memoria el runtime tiene que soltar expertos. Para Qwen4 son 9 GiB en un Mac de 16 GiB, u 8 GiB si hay más de 6 en uso, 17 GiB en uno de 24 GiB y 19 GiB en uno de 32 GiB. `MODEL_MEMORY` o `QWEN_MEMORY` en la shell tienen prioridad, y `/ram` lo cambia en la sesión.

Abre `/experiments` o pulsa Tab en Settings. Cada fila explica qué ofrece el decodificador seleccionado. Usa ↑/↓ y Enter para cambiar un ajuste entre turnos. La conversación se conserva. Al abrir un ajuste, la opción resaltada se describe debajo de la lista. Las funciones que el decodificador no tiene aparecen bajo «Not in this build».

- **KV cache** permite elegir la caché compacta en RAM (`kv5`) o conservar una parte en memoria y recuperar del disco los grupos menos recientes (`disk5`). La parte en memoria llega a 1 GiB. Cuando la KV de todo el contexto puede superar ese límite o el presupuesto de RAM, el chat fija `MODEL_KV_SPILL_RAM` en tres cuartos de lo que los pesos, los búferes de trabajo y 1 GiB de expertos dejan en el presupuesto. En un decodificador que admite el volcado compacto a disco, `disk5` es el valor por defecto si el chat solo se retoma desde el disco o si el contexto no cabe en RAM. Los demás decodificadores arrancan con `kv5`. Elige otro formato aquí, pasa `--no-kv-spill` o define `MODEL_KV` en la shell para mantener la KV en RAM. Definir `MODEL_DRAFT` no cambia esta elección. Con un borrador externo (`MODEL_MTP_DIR`) el chat arranca con `kv0`, el único formato con el que puede verificar. **QSA index** controla la atención dispersa en paquetes con índice. Los comandos `/kv disk5` y `/qsa on` son independientes.
- **Draft decoding** ofrece **Prompt lookup** para verificar hasta dos tokens tomados de secuencias repetidas. En un Qwen compatible elige primero **KV cache → disk5** y luego **Draft decoding → Prompt lookup**. Compáralo con el borrador desactivado usando el mismo prompt y presupuesto de RAM. **DSpark** requiere pesos de borrador compatibles en el equipo y KV FP16 en RAM. En un paquete que integra DFlash (`dflash: true`) con `disk5_dflash_replay`, el chat activa `/draft dflash2` por defecto (sin `MODEL_DRAFT`/`MODEL_DFLASH=0` y dentro del límite dinámico de YaRN), con hasta 7 propuestas adaptativas (`MODEL_DRAFT=7 MODEL_DRAFT_ADAPT=1 MODEL_DFLASH_CONF=1`) y reutilización alineada en disk5. Desactiva primero la lectura anticipada de PLE. Con `/draft off` vuelves a la generación por CPU sin propuestas (útil en prosa libre o italiano).
- **Hilos.** El chat pasa `MODEL_THREADS` al runtime solo si `C2SI_CHAT_THREADS=N` está definida o si un archivo de una línea `BINARY.chat-threads` (junto al ejecutable) contiene un número positivo; la variable tiene prioridad. Sin ninguno de los dos el runtime usa todos los núcleos (o el `MODEL_THREADS` que hayas exportado).
- **Lecturas de expertos.** El perfil local `BINARY.chat-no-prefetch` contiene el presupuesto de RAM medido, por ejemplo `3G`. Con ese presupuesto, disk5 y los experimentos apagados, el chat desactiva la lectura anticipada. Un valor explícito de `MODEL_PREFETCH` tiene prioridad. Cambiar `/ram` vuelve a evaluar el perfil.
- **Expert borrowing** le permite a Inkling usar la memoria liberada después del prefill para conservar más expertos en RAM. **Expert scheduler** adelanta lecturas útiles y toma en cuenta las próximas visitas para decidir qué expertos conservar. **PLE read-ahead** empieza a leer filas de la tabla de embeddings antes de que la capa las solicite.

El menú consulta las capacidades del ejecutable instalado. [Gestión del contexto](../runtime/context-and-cache.md)

Con `/output 1024` fijas la longitud máxima de cada generación. El razonamiento y el texto visible comparten ese presupuesto. El valor inicial es el menor entre 4.096 tokens y el contexto del ejecutable.

Cuando el historial deja poco espacio para responder, el chat omite primero el razonamiento de turnos anteriores en los modelos compatibles. Si hace falta, retira del contexto los turnos completos más antiguos. Procura dejar libre hasta un cuarto de la ventana activa, con el límite de salida como máximo. Si el turno actual ocupa más espacio, puede usar los tokens restantes. La pregunta actual, las llamadas a herramientas y sus resultados permanecen juntos. La terminal conserva la conversación completa y avisa cuando parte del historial sale del contexto que recibe el modelo. Esta operación no requiere otra inferencia. Las instrucciones del proyecto, las skills y los resultados de las herramientas se recortan para que quepan en una ventana pequeña. Un archivo recortado indica desde qué línea seguir leyendo.

Si una generación llega al límite, el chat puede continuar automáticamente la misma respuesta usando los tokens exactos de la parte anterior. Ves una sola respuesta y los tiempos se suman. Si el prefijo ya no cabe, el chat puede usar un extracto de la pregunta y la parte final de la respuesta que ya salió. Te avisa cuando lo hace. Una llamada a una herramienta que ya empezó necesita el prefijo exacto. El chat solo ejecuta llamadas completas y validadas, y toda escritura necesita tu aprobación.

El chat se detiene si el modelo emite un token de fin, deja de avanzar o agota el presupuesto de continuación. El máximo acumulado de tokens adicionales por turno es el tamaño de la ventana activa. Si el modelo solo emite razonamiento, el chat sigue con el prefijo exacto mientras haya avances. En esa fase, el presupuesto adicional es el valor de `/output`, con un mínimo de 256 y un máximo de 4.096 tokens. Después de dos minutos sin texto visible en esa fase, el chat deja de iniciar solicitudes nuevas. La solicitud en curso puede terminar. Con Esc o Ctrl-C detienes una respuesta. El chat conserva el texto que ya salió, la conversación y la sesión. El decodificador arranca de nuevo con la siguiente solicitud, así que esa tarda más. En reposo, Ctrl-C borra el borrador, que Ctrl-Y recupera, y sale cuando no hay ninguno. Si una respuesta queda incompleta, puedes escribir «continúa». Si el modelo se detiene mientras razona, aumenta `/output` o baja `/effort` y vuelve a enviar la pregunta.

Escribe `/` y las primeras letras del comando para filtrar la lista. Usa ↑/↓ para seleccionar, Tab para completar, Enter para ejecutar y Esc para cerrar. Ctrl-G o `/help` muestra los atajos y la ruta del proyecto. `/new` empieza otra conversación con el modelo ya cargado y conserva los ajustes. `/compact` le pide al modelo un resumen y sigue desde ahí, si es más corto que la conversación. PgUp y PgDn desplazan el historial o la vista previa de una herramienta.

Las herramientas trabajan en la carpeta desde la que abriste el chat. Qwen4 e Inkling pueden listar una carpeta, leer líneas y proponer cambios en un archivo. Cuando aparezcan las diferencias, pulsa `y` para aprobar la escritura o `n` para rechazarla.

En el turno Assistant aparece `Thinking…` mientras el modelo emite razonamiento. Ctrl-T o `/think` lo muestra u oculta durante la generación y al terminar el turno. El razonamiento aparece en el mismo turno, en gris en terminales de 256 colores y atenuado en las demás. Para pedirle a Inkling que dedique más esfuerzo al razonamiento, usa `/effort low`.

El contador muestra los tokens usados y el límite en uso, o el porcentaje en una pantalla estrecha. Cuenta los tokens del prompt ya preparado con el historial y los mensajes de las herramientas, más los generados en la solicitud actual. Aparece cuando el backend comunica el límite.

Al terminar el turno, el historial puede mostrar `Prefill` y `Decode` con sus conteos de tokens y sus velocidades. Prefill cuenta los tokens de entrada procesados, descontando el prefijo reutilizado. Decode cuenta los tokens generados después del primero, incluido el token de parada si el runtime lo emite. La velocidad se muestra cuando la fase tiene tiempo medido y tokens procesados. Si un turno hace varias solicitudes nativas para usar herramientas, el chat suma los tokens y los tiempos nativos de cada fase antes de calcular sus velocidades. `Reused` cuenta los tokens del prompt que ya estaban en una caché y `First token` es la espera desde que envías el prompt. El tiempo de ejecución de las herramientas y la espera de aprobación quedan fuera de esas mediciones. [Fases de ejecución del runtime](../runtime/decode-and-prefill.md)

El selector busca en `data/builds/` y `build/` del repositorio de C2Si. Para listar otra carpeta de confianza sin cargar los pesos, ejecuta

```sh
c2si chat --models-dir "/path/to/models" --list
```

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

Una línea vacía o Ctrl-D cierra el cliente. `/reset` limpia la conversación. Para escoger el modelo, recorrer los mensajes y usar las herramientas del proyecto, abre el chat con ncurses descrito arriba. [Opciones del cliente](../../../frontend/chat/run.py) · [Interfaces](../../../frontend/README.md) · [Dependencias](../../../tools/requirements.txt)

## Sigue una frase desde el terminal hasta el ejecutable

1. **De mensajes a ID.** Dentro de `main`, `reply` aplica la plantilla del checkpoint y llama al tokenizador con `add_special_tokens=False`. La plantilla ya escribió los marcadores de rol. El cliente comprueba que la entrada tenga contenido, que los ID estén en el vocabulario y que quede espacio para la respuesta. Cambiar la plantilla puede producir otra solicitud numérica para el mismo texto visible. [Preparación de la solicitud](../../../frontend/chat/run.py#L157)
2. **De ID a predicciones.** `Engine.request` envía la cantidad de ID y los ID. Mantiene un proceso `serve` para solicitudes greedy y arranca `generate` con los parámetros elegidos para el muestreo. Del lado nativo, `run_tokens` distingue la entrada de una continuación suministrada, comprueba el reúso y ejecuta prefill y decode. [Envío al proceso](../../../frontend/chat/run.py#L41) · [Entrada al runtime](../../../runtime/native.c#L4003)
3. **De predicciones a texto.** `Engine.stream` lee las líneas `TOKEN`, retiene las secuencias UTF-8 incompletas e interpreta los marcadores que separan razonamiento y respuesta. La línea `METRICS` cierra la solicitud greedy. El cliente incorpora la respuesta visible al historial y construye el siguiente prompt con la plantilla. [Lectura de la respuesta](../../../frontend/chat/run.py#L63) · [Cuándo se puede reutilizar el prefijo](../runtime/context-and-cache.md)

---

[Índice](../README.md) · [Anterior · Modelos compatibles](../support/matrix.md) · [Siguiente · Hoja de ruta](../roadmap/README.md)

Si el modelo termina sin dar una respuesta visible, el cliente indica si agotó el presupuesto de tokens o emitió un token de fin. El historial interactivo conserva los turnos completados. El razonamiento se muestra en el terminal por stderr. Usa `--show-reasoning` para incluirlo cuando redirijas stderr.
