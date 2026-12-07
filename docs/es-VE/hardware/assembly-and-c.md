# Ensamblador y C

[English](../../en/hardware/assembly-and-c.md) · [Italiano](../../it/hardware/assembly-and-c.md) · **Español VE**

En el [capítulo del compilador](../compiler/pipeline.md), la primera matriz query de Qwen2.5-0.5B termina en `weights.bin` y su desplazamiento en `schedule.h`. El C generado indica cuándo usar esa matriz y qué otras proyecciones comparten su entrada. El **kernel compartido** decide cómo leer el formato y qué instrucción Arm consume cada vector. Clang compila el driver y los kernels juntos, con acceso a las formas y la disposición de los datos.

## De los códigos a cuatro resultados con NEON

Toma cuatro filas de la matriz query y 64 columnas de entrada. En el formato compacto, las cuatro filas comparten un tile que empieza con cuatro unidades de fila FP16. Cada grupo de 64 columnas incluye cuatro bytes de escala, cuatro de desplazamiento y los códigos de pesos intercalados.

Después de extraerlos, un vector de 16 bytes cubre cuatro columnas adyacentes de las cuatro filas. Por ejemplo, a 4 bits los códigos almacenados son nibbles sin signo. La escala y el desplazamiento relacionan cada código con el valor que representa. [Disposición del tile](../../../src/quant/quant.h) · [Extracción y producto escalar](../../../runtime/native.c#L1084)

`attention_layer` pasa Q, K y V a `quant_multiply_many` con la misma entrada normalizada. En NEON, `quant_prepare` aplica la rotación Hadamard correspondiente y prepara una sola vez las activaciones int8 con signo y sus escalas por grupo. `quant_tile` usa `vusdotq_laneq_s32`, el intrínseco Arm I8MM para `USDOT`. Cada carril acumula cuatro productos de códigos sin signo por activaciones con signo en una suma int32 por fila. El tramo final en C aplica escalas, desplazamientos y correcciones y acumula la proyección en FP32. Intercalar las filas permite que una carga vectorial entregue operandos para cuatro salidas sin una reducción horizontal entre ellas. [Llamada Q/K/V](../../../runtime/tech/attention.c#L681) · [Preparación de activaciones](../../../runtime/native.c#L1046) · [Proyección compartida](../../../runtime/native.c#L2150)

El formato de tabla usa una sola tabla de niveles con signo por matriz y una escala por fila. El kernel NEON expande los códigos con `TBL` y usa `SDOT` con signo. `MODELC_TABLE=1` ofrece ese formato a las matrices densas compatibles durante la asignación. El plan final determina cuáles lo usan. [Formato de tabla](../../../src/quant/quant.h) · [Kernels de tabla](../../../runtime/tech/table.c)

## Qué cambia con SME en Apple M4

Con formas compatibles y suficientes tokens, `quant_multiply_many` puede elegir la ruta SME para prefill. Los operandos de los paneles son int8 o int16 con signo. `SMOPA` acumula sumas int32 en el acumulador matricial ZA y reutiliza un panel de 32 filas de pesos con varias posiciones del prompt. Todavía se deben convertir los operandos y aplicar las escalas.

La ruta fusionada prepara una porción del panel, la multiplica y acumula las sumas escaladas en memoria temporal propia del hilo de trabajo. `MODEL_SME_FUSED=0` escoge la ruta de paneles separados en una compilación compatible. [Selección SME](../../../runtime/native.c#L2062) · [Kernels SME fusionados](../../../runtime/tech/sme_fused.c)

En la ruta fusionada de tabla de 4 bits con operandos int8, `LUTI4` puede expandir los códigos con los niveles de la matriz en ZT0. Un tile compacto tiene encabezados por fila y por grupo. Una sola tabla no basta para convertir directamente esos operandos. Con `MODEL_SME_LUTI=0`, la ruta de tabla usa la expansión habitual.

Para entradas cortas o formas sin soporte, la proyección compartida puede usar NEON. Los coeficientes en disco conservan el formato que eligió el compilador cuando una opción de ejecución cambia la ruta. [Implementación de LUTI4](../../../runtime/tech/sme_fused.c) · [Controles de forma](../../../runtime/native.c#L2150)

Las proyecciones BF16 de Inkling muestran otra restricción. La ruta exacta amplía los pesos BF16 y conserva las activaciones FP32, con FMA FP32 en NEON o productos exteriores FP32 en SME. Con peso 1 y activación `1 + 2^-8`, redondear a BF16 daría 1. El producto FP32 conserva la entrada.

Aquí la aritmética determina qué instrucción conviene. La proyección de salida también tiene una regla propia. La entrada SME de productos empaquetados excluye `INPUT_READOUT`. [Kernels BF16](../../../runtime/tech/bf16.c) · [Restricción de proyección de salida](../../../runtime/native.c#L2150)

## Dónde entran C y el ensamblador en línea

- `quant_multiply_many` selecciona la ruta y arma unidades de trabajo sobre las filas de salida. Algunas fases cortas de un token pueden quedarse en el hilo principal. El grupo de hilos reparte el costo de despacho en las fases mayores. [Selección de proyecciones](../../../runtime/native.c#L2150)
- `run_pool` asigna rangos y usa operaciones atómicas de C para publicar el trabajo y detectar su finalización. Los hilos ociosos consultan el `model_plan` generado para anticipar la lectura de algunas matrices conocidas. El ensamblador en línea `prfm` pide la lectura anticipada y `yield` se usa durante las esperas cortas. `MODEL_POOL_WFET=1` activa una prueba de espera acotada en hardware con WFxT. [Reparto y lecturas anticipadas](../../../runtime/native.c#L1611) · [Configuración de espera](../../../runtime/native.c)
- `moe_block` primero selecciona expertos para saber qué operandos necesita. Agrupa los tokens por experto, inicia las lecturas y espera a que se carguen las ranuras requeridas. Termina el trabajo del grupo antes de que el próximo lote pueda reutilizar esas ranuras. [Planificación de expertos](../../../runtime/tech/moe.c#L308) · [Lecturas](../../../runtime/native.c#L2676)

El runtime comprueba Arm I8MM al arrancar. Los destinos M2 y M3 compatibles usan NEON. La ruta SME2 requiere un equipo como M4. Un plan denso compatible puede usar Metal en prefill completo o repartido. Una matriz de capa en formato de tabla o la normalización de Q y K pueden excluir ese driver. En Inkling compatible, `MODELC_METAL_HYBRID=1` al enlazar y `MODEL_PREFILL=hybrid` con `MODEL_HYBRID_OPS` distinto de cero al ejecutar habilitan ciertas operaciones.

La CPU mantiene el estado. `info` informa las capacidades compiladas. Un benchmark aislado mide el kernel y su formato. El modelo completo también paga por atención, transferencias y sincronización. [Reglas CPU y Metal](../../../src/lower/lower.c#L248) · [Unidades de ejecución](execution-units.md) · [Benchmark del kernel](../../../bench/smebench.c)

---

[Índice](../README.md) · [Anterior · Unidades de ejecución](execution-units.md) · [Siguiente · Memoria y energía](memory-and-energy.md)
