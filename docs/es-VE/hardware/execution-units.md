# Unidades de ejecución

[English](../../en/hardware/execution-units.md) · [Italiano](../../it/hardware/execution-units.md) · **Español VE**

El ejecutable compilado usa Arm I8MM para la ruta cuantizada con `USDOT`. El plan del modelo contiene dimensiones, operaciones y layouts empaquetados. El runtime usa estos datos junto con las capacidades del equipo y la solicitud actual. `"$BIN" info` muestra las capacidades y los parámetros de ajuste incorporados. [Plan generado](../../../src/lower/lower.c) · [Arranque y despacho](../../../runtime/native.c)

| Unidad | Función en C2Si |
|---|---|
| CPU y NEON | Productos de matrices empaquetadas, decode, prefill corto y manejo de estado. El pool puede usar núcleos de alto rendimiento y de alta eficiencia. |
| SME2 | Kernels de matrices y atención en compilaciones y equipos compatibles. El trabajo con varios tokens reutiliza operandos. La forma del tile, la precisión y la conversión afectan el punto en que conviene frente a NEON. |
| GPU y Metal | Prefill de capas completas o dividido entre CPU y GPU en planes densos compatibles. Los modelos con bucle compatibles pueden activar operaciones GPU seleccionadas con el estado a cargo de la CPU. El decode predeterminado usa CPU. |
| Apple Neural Engine (ANE) | Pruebas de viabilidad con Core ML en `bench/ane`. El runtime distribuido usa CPU y Metal. |

[Kernels CPU y SME](../../../runtime/tech/sme_fused.c) · [Host Metal](../../../runtime/metal.m) · [Layouts ANE](../../../bench/ane/ane_formats.py)

## Del perfil de destino al despacho de la solicitud

1. **Perfilar el destino.** `--target host` llama a `target_probe`. Lee las extensiones de CPU, el número de núcleos, la geometría de caché y de páginas, la memoria y los datos de GPU. Pruebas cortas miden productos escalares enteros, rendimiento SME cuando está disponible y ancho de banda de memoria. La prueba SSD pertenece al comando independiente `probe` y se puede desactivar con `--ssd off`. Los destinos con nombre y perfiles JSON suministran las capacidades sin medir el equipo de compilación. [Código del destino](../../../src/target/target.c)
2. **Medir el modelo.** La compilación para el equipo enlaza un ejecutable inicial y lo prueba con secuencias fijas. El ajuste compara hilos, pool, layouts KV compatibles, formas y precisiones SME y rutas de prefill. Usa latencia, energía y controles de calidad cuando cambia la aritmética. Escribe umbrales y parámetros en el plan antes del enlace final. Los destinos con nombre o perfiles guardados usan los valores de ajuste predefinidos. [Enlace del compilador](../../../src/compile.c) · [Ajuste para el equipo](../../../src/lower/tune.c)
3. **Elegir por solicitud.** `MODEL_PREFILL=auto` usa los umbrales de velocidad o energía según `MODEL_PREFER=speed|eco`. Una ejecución puntual y un servidor persistente pueden tener distintos umbrales GPU por los costos de arranque y mapeo. El runtime comprueba equipo, plan y layout KV, y considera el tamaño del bloque. `MODEL_PREFILL=neon` fija la ruta vectorial de CPU para el contraste. `MODEL_PREFILL=cpu` permite SME donde aplica. El modo híbrido se activa explícitamente en ejecutables que incluyen ese soporte. [Fases del runtime](../runtime/decode-and-prefill.md) · [Código de despacho](../../../runtime/native.c)

## Qué cubren las pruebas del equipo

La prueba con tiny Qwen2 ejerció prefill completo en Metal y prefill dividido entre CPU y GPU. Tiny Inkling ejerció operaciones híbridas seleccionadas. Con cinco grupos de operaciones GPU activos y 512 tokens, las medianas fueron **35,24 ms en CPU** y **150,83 ms híbrido**, con puntuaciones iguales para las filas probadas. El tiempo total incluye despacho y sincronización. Sigue abierta la comparación con Inkling a tamaño real. [Prueba híbrida](../../../tests/check_hybrid.py) · [Resultados medidos](../measurements/results.md)

La auditoría de ANE midió 11,8 TFLOP/s equivalentes en un producto de matrices de Core ML con 256 tokens y pesos int8 por canal. Los layouts probados de grupos de 64 cayeron a CPU. La prueba cubre un operador y un layout. Decode, atención y MoE requieren mediciones completas aparte. [Mediciones ANE](../../measurements/evidence.md#what-did-not-transfer-to-the-runtime) · [Código de la prueba FFN](../../../bench/ane/ane_ffn.py)

Consulta la [tesis](../thesis/README.md), [Ensamblador y C](assembly-and-c.md) y [Memoria y energía](memory-and-energy.md).

---

[Índice](../README.md) · [Anterior · Contexto y caché](../runtime/context-and-cache.md) · [Siguiente · Ensamblador y C](assembly-and-c.md)
