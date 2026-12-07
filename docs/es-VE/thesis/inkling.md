# Sigue la capa 8 de Inkling, del checkpoint a un token

[English](../../en/thesis/inkling.md) · [Italiano](../../it/thesis/inkling.md) · **Español VE** · [Tesis](README.md)

La capa 8 del modelo publicado contiene 128 expertos. Si el compilador representa al experto 3 con tres niveles y poda al experto 31, ¿qué bytes lee la Mac al generar la siguiente palabra? Las tablas emitidas en la compilación real de 10,91 GB, antes del ajuste final, permiten responder. Los índices de capas y expertos empiezan en cero.

## El checkpoint ya describe un programa

`model_open` lee el checkpoint. La receta vincula cada tensor con las operaciones que lo utilizan. Inkling almacena 24 capas y aplica tres veces las 12 centrales. En cada token hace `6 + 3 × 12 + 6 = 48` visitas. La referencia ejecuta esa composición con los pesos publicados. Para los expertos, el lector decodifica NVFP4 o MXFP8 y separa las filas intercaladas de gate y up. Por tanto, el punto de partida ya tiene su propia cuantización. [Apertura del modelo](../../../src/frontend/model.c#L250) · [Composición](../../../src/frontend/compose.c) · [Lector de pesos](../../../src/frontend/nvfp4.c)

Dentro de `compile_model` se establece la referencia de calidad antes de cambiar los pesos. Para este MoE el compilador usa la sensibilidad medida o recuperada de la caché, asigna los anchos y pasa la selección a `quantize_model`. Los 12.800 tokens de calibración permiten observar las entradas de las proyecciones.

Los 90 ejemplos de los paneles de búsqueda evalúan el candidato completo. Evaluar el mismo texto que sirvió para ajustar los pesos respondería otra pregunta. [Orden de las llamadas](../../../src/compile.c#L632) · [Calibración de las visitas](../../../src/quant/calibrate.c)

## Cinco entradas de una misma fila

`write_experts` escribe `model_experts[layer][id]` en `schedule.h`. Cada par indica un desplazamiento en bytes dentro del archivo de expertos y el identificador de formato. Estas cinco entradas provienen de la misma fila generada.

| ID en la capa 8 | Desplazamiento en bytes | Formato | Qué significa para la siguiente solicitud |
|---:|---:|---|---|
| 0 | 7.531.134.976 | 4 bits | El bloque almacena las tres proyecciones del experto. |
| 2 | 4.648.402.944 | 3 bits | Las operaciones son las mismas, con otro ancho de código por coeficiente. |
| 3 | 7.678.214.144 | T1 | Caben cinco coeficientes ternarios por byte, además de las escalas. |
| 26 | 9.896.607.744 | 2 bits | El kernel recibe la representación afín de 2 bits. |
| 31 | 0 | P0 | El formato cero excluye al experto. No se le reserva un bloque de pesos. |

La poda se reconoce por el **campo de formato**. Un experto activo puede ocupar el primer byte del archivo. Los desplazamientos dependen del orden elegido al compilar. El enrutador sigue identificando al mismo experto por su ID aunque cambie su ubicación en disco. [Escritura del archivo y las tablas](../../../src/lower/lower.c#L108) · [Distribución de formatos](../../measurements/evidence.md#expert-widths-in-the-linked-inkling-build)

## ¿Qué contiene el código C generado?

`lower_general` recorre las operaciones y sus referencias a los pesos. En el `forward.h` de esta compilación, `model_run` tiene 48 entradas. Las tres visitas a la capa 8 indican la misma capa y los índices de estado **7, 17 y 27** para la atención local. El kernel accede a los mismos coeficientes. Las claves, los valores y el historial de la convolución dependen de la visita. Unificar esos estados cambiaría la predicción aunque todas las matrices se mantuvieran idénticas. [Generador de bloques](../../../src/lower/general.c#L261) · [Cómo funciona la reutilización](../compiler/weights/matrix-reuse.md)

El código generado llama funciones como `attention_block` y `moe_block` con las referencias de la capa y del estado en curso. `runtime_link` compila el runtime con esos encabezados e incorpora los pesos principales en la sección de solo lectura `__MODEL,__weights` del Mach-O. Los pesos de los expertos quedan al lado en un archivo `.experts`.

El programa que organiza y ejecuta las operaciones se convierte en instrucciones de máquina. El valor aprendido por una proyección sigue siendo un operando numérico, posiblemente con otra codificación. [Enlace y comprobación del tamaño](../../../src/emit/link.c#L93) · [Instrucciones y operandos](../hardware/assembly-and-c.md)

Una llamada generada para una de las visitas posteriores a la capa 8 permite ver ese límite.

```c
moe_block(&sliding_looped_o13, &w->o13_mlp, r->next, r->next_layer,
          r->layer, b[2], T, b[3], moe_hidden, moe_up, r->plan + 3);
```

Aquí `r->layer` selecciona la capa almacenada, `T` indica la cantidad de filas de entrada y `w->o13_mlp` describe los operandos MoE. El código pasa referencias y dimensiones. Los datos referenciados conservan los valores aprendidos. [Generador de forward.h](../../../src/lower/general.c#L453)

## ¿Qué ocurre si el enrutador escoge al experto 3?

1. **Selección.** `moe_select` calcula las puntuaciones sigmoidales y usa el sesgo para escoger ocho ID. Excluye al experto 31 antes de seleccionar. Para combinar las salidas normaliza las puntuaciones sigmoidales de los elegidos y aplica la escala de enrutamiento. Los ID elegidos dependen de la activación del token. [Implementación del enrutador](../../../runtime/tech/moe.c#L21)
2. **Lectura.** Si el experto 3 queda seleccionado y sus datos todavía no están en una ranura, `read_slot` lee el bloque desde el desplazamiento de la tabla. `t1_unpack` expande gate, up y down en esa ranura hasta obtener la disposición que consumen los kernels de 2 bits. La expansión ocurre en la copia de trabajo. El archivo conserva los trits. [Lectura y expansión](../../../runtime/native.c#L2526)
3. **Cálculo.** `moe_block` coordina las proyecciones gate y up, la activación, la proyección down y la suma ponderada. Una proyección ternaria sigue calculando un producto con la activación actual. El experto 31 carece de bloque gate/up/down y no participa en la suma. Su fila en el enrutador, su sesgo y sus metadatos siguen presentes. En la siguiente visita el enrutador vuelve a decidir. [Ejecución de expertos](../../../runtime/tech/moe.c#L308)

## ¿Qué demuestra esta observación?

La tabla confirma que la compilación **sí escribió** pesos ternarios y excluyó expertos. La distribución inicial ocupaba 955.933.600 bytes de ejecutable y 9.951.903.744 de expertos. El efecto sobre la generación requiere otra prueba. El panel de código del candidato C registró **+5,531%** de perplejidad frente a un límite de +5%.

Ese resultado reúne los cambios de todo el modelo. Para aislar el aporte del ternario haría falta una comparación controlada con los mismos datos y presupuesto. [Resultados por panel](../../measurements/evidence.md#compilation-with-constrained-memory) · [Del candidato a la prueba nativa](../measurements/protocol.md)

Con una compilación conservada mediante `--keep-build DIR`, consulta `DIR/schedule.h` para reconstruir los formatos y desplazamientos y `DIR/forward.h` para comprobar las visitas. Para seguir el ajuste de un coeficiente, continúa con [la calibración de una matriz](../compiler/weights/mixed-precision.md).

---

[Índice](../README.md) · [Anterior · La tesis](README.md) · [Siguiente · La compilación](../compiler/pipeline.md)
