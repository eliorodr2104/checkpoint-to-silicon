# Resultados medidos en Apple M4

[English](../../en/measurements/results.md) · [Italiano](../../it/measurements/results.md) · **Español VE**

## Compilaciones históricas de modelos densos

| Modelo | Datos de los pesos | ΔPPL nativa EN / IT | Prefill (512) | Decode | Compilación |
|---|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | 296 MB | +3,26% / +3,72% | 2691 tok/s | 259 tok/s | 24 min |
| Qwen2.5-1.5B-Instruct | 926 MB | +1,24% / +2,85% | 555 tok/s | 98 tok/s | 83 min |

## Comparación con Ollama en Qwen2.5-0.5B

Una prueba de laboratorio independiente comparó q70 de 296 MB, ya residente en memoria, con Q4_K_M de Ollama de 397 MB. Las velocidades se expresan en tokens/s. El intervalo de decode en CPU se midió sin propuestas especulativas. Con propuestas y selección greedy se alcanzaron 280 tokens/s en ocho entradas. Falta medir la calidad de Ollama en los mismos paneles.

| Configuración | Prefill (128) | Prefill (512) | Decode |
|---|---|---|---|
| q70 SME / CPU | 2312 | 2617 | 185–230 |
| q70 Metal | 2026 | 2862 | 138 |
| Ollama Q4_K_M GPU | 2125 | 3104 | ~168–172 |

## Resultados parciales en modelos MoE

| Checkpoint | Pesos principales + expertos | Protocolo y resultado |
|---|---|---|
| Qwen3-30B-A3B | 12,61 GB | Sin ajuste en la máquina, con 6 GiB para los expertos. Prefill en inglés de 147–186 tokens/s con 1.024 tokens. Decode con continuación impuesta en inglés de 29,0–29,7. Los cinco paneles nativos de decode aprobaron. El prefill en código alcanzó +5,23 % de perplejidad frente a un límite de +5 %. |
| Inkling 2 Mini | 13,99 GB | Plan uniforme de 4 bits con carga simultánea. Prefill de 21,5–27,4 tokens/s con 1.024 tokens. Decode greedy sin propuestas de 5,96 en inglés y 6,69 en italiano, con 6 GiB para los expertos. La comparación entre la ejecución nativa y la de C cubrió ocho secuencias cortas en inglés e italiano. |
| Inkling 2 Mini | 10,90 GB | Precisión mixta a partir de 19,5 GB de pesos publicados ya empaquetados. Con una entrada de 26 tokens y 127 tokens de salida se midieron 14,5 tokens/s en modo greedy, sin propuestas y con `MODEL_MEMORY=8`. La perplejidad en código subió 5,53 % en los paneles de búsqueda del candidato en C. La verificación nativa completa de esa compilación quedó pendiente. |

Estas compilaciones difieren en la longitud de entrada, el enrutamiento, la carga y el manejo de memoria. En la continuación impuesta se suministra el token siguiente. En la generación libre el token elegido influye en el resto del recorrido. Cada comparación debe leerse con su protocolo. [Evidencia detallada](../../measurements/evidence.md) · [Protocolo de medición](protocol.md)
