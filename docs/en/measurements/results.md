# Measured results on Apple M4

**English** · [Italiano](../../it/measurements/results.md) · [Español VE](../../es-VE/measurements/results.md)

## Historical end-to-end dense builds

| Model | Weight payload | Native ΔPPL EN / IT | Prefill (512) | Decode | Build |
|---|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | 296 MB | +3.26% / +3.72% | 2691 tok/s | 259 tok/s | 24 min |
| Qwen2.5-1.5B-Instruct | 926 MB | +1.24% / +2.85% | 555 tok/s | 98 tok/s | 83 min |

## Comparison with Ollama on Qwen2.5-0.5B

A separate lab run compared a resident 296 MB q70 with Ollama's 397 MB Q4_K_M. Rates are tokens/s. The CPU decode range has drafting disabled. Greedy drafting on eight prompts reached 280 tokens/s. Ollama quality on these panels remains to be measured.

| Backend | Prefill (128) | Prefill (512) | Decode |
|---|---|---|---|
| q70 SME / CPU | 2312 | 2617 | 185–230 |
| q70 Metal | 2026 | 2862 | 138 |
| Ollama Q4_K_M GPU | 2125 | 3104 | ~168–172 |

## Partial MoE results

| Checkpoint | Stored core + experts | Protocol and result |
|---|---|---|
| Qwen3-30B-A3B | 12.61 GB | Untuned at a 6 GiB expert budget. English prefill 147–186 tokens/s at 1,024 tokens. Teacher-forced EN decode 29.0–29.7. All five native decode panels passed. Code prefill reached +5.23% perplexity at a +5% limit. |
| Inkling 2 Mini | 13.99 GB | Uniform 4-bit matrix plan under concurrent load. Prefill 21.5–27.4 tokens/s at 1,024 tokens. Greedy decode without drafts, 5.96 EN / 6.69 IT at a 6 GiB expert budget. The native/C agreement sample covered eight short EN/IT rows. |
| Inkling 2 Mini | 10.90 GB | Mixed precision, from 19.5 GB of published packed weights. A 26-token prompt followed by 127 output tokens gave 14.5 tokens/s with greedy, drafts off and `MODEL_MEMORY=8`. On the C search, code was +5.53% perplexity. The historical full native gate was deferred. |

These builds use different prompt lengths, routing, load and memory policies. A teacher-forced token uses the supplied continuation. A freely generated token changes the subsequent path. Compare each pair with its stated protocol. [Detailed evidence](../../measurements/evidence.md) · [Measurement protocol](protocol.md)
