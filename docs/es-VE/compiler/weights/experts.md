# ¿Qué expertos usan menos bits?

[English](../../../en/compiler/weights/experts.md) · [Italiano](../../../it/compiler/weights/experts.md) · **Español VE**

Inkling 2 Mini distribuye los expertos de 20 capas en NVFP4 y los de cuatro capas en MXFP8. El lector decodifica los valores publicados con sus escalas por bloque y separa las proyecciones gate, up y down. Esos valores definen la referencia inicial. Un checkpoint de precisión completa anterior a la publicación sería otra referencia.

El enrutador activa ocho de 128 expertos en cada aplicación de la mezcla de expertos. El compilador estima cómo afecta el error de los pesos a las predicciones sobre datos reservados para cada precisión candidata. En un MoE convencional, la calibración puede usar los tokens enviados a cada experto. En Inkling, las visitas a una misma capa comparten las estadísticas de entrada de gate y up. Para down se usa una matriz identidad como aproximación del segundo momento. Un experto poco frecuente puede merecer más bytes si la salida es sensible a sus errores. El presupuesto incluye la alineación de los expertos y los componentes de tamaño fijo.

| Opción | Selección y efecto |
|---|---|
| 2/3/4 bits | La búsqueda habitual asigna la misma precisión a las tres proyecciones de un experto. Una precisión mayor ocupa más espacio. |
| P0, poda | Si se habilita y el experto cumple los requisitos, el asignador puede eliminar sus pesos. El enrutador lo excluye antes de seleccionar los K expertos. Al menos los K más frecuentes quedan protegidos de la poda automática. |
| T1, ternario | Un experto que suele quedar fuera de la memoria residente puede usar tres valores: escala negativa, cero y escala positiva. Cinco dígitos ternarios caben en un byte. Al leerlos, se expanden para la rutina de 2 bits. |
| Reajuste del enrutador | Usa los puntajes del enrutador de referencia para ajustar el del candidato. Viene activo en la ruta convencional de expertos por demanda y es opcional en el ciclo de Inkling. |

Con `MODELC_MOE_LOW=3` el asignador puede evaluar P0 y T1. En una prueba real sobre el cuarto de expertos menos usados de la capa 8, la divergencia KL fue de aproximadamente 0,0027 con 2 bits, 0,0028 con ternario y 0,0038 con poda. La medida compara opciones en esa capa. La cantidad de expertos que cambian de formato y la calidad nativa del modelo completo deben consultarse en el informe de la compilación correspondiente. [Protocolo de medición](../../measurements/protocol.md) · [Evidencia detallada](../../../measurements/evidence.md)

[Formatos de origen](../../../../src/frontend/nvfp4.c) · [Requisitos y asignación](../../../../src/analysis/moe.c) · [Calibración de expertos](../../../../src/quant/experts.c) · [Enrutamiento nativo](../../../../runtime/tech/moe.c) · [Notas de las pruebas](../../../design/weight-transforms.md)
