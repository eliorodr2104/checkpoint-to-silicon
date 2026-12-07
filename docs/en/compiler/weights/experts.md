# Which experts lose bits?

**English** · [Italiano](../../../it/compiler/weights/experts.md) · [Español VE](../../../es-VE/compiler/weights/experts.md)

Inkling 2 Mini ships 20 layers of NVFP4 experts and four of MXFP8. The reader decodes the published values, including their block scales, and separates the gate, up and down projections. These values define the starting reference. A full-precision checkpoint that predates publication would be a different baseline.

The router activates eight of 128 experts per MoE application. For allocation, the compiler estimates how weight error at each candidate width affects held-out predictions. Calibration for ordinary routed MoE can use the tokens sent to each expert. Looped Inkling pools the gate/up input statistics across visits to each stored layer and uses an identity moment for down. A sensitive, infrequent expert can still deserve more bytes. The budget includes aligned expert storage and fixed-size model components.

| Option | Selection and effect |
|---|---|
| 2/3/4 bits | The normal search assigns one width to an expert’s three projections. Higher precision costs more storage. |
| P0, pruning | If enabled and eligible, the allocator can remove the expert’s payload. Routing masks it before selecting top-K. At least the top-K most frequently routed ranks remain protected from automatic pruning. |
| T1, ternary | If enabled, an eligible cold expert can use three values, negative scale, zero and positive scale. Five ternary digits fit in a byte. On read they expand for a 2-bit kernel. |
| Router refit | Uses teacher routing targets to fit the candidate router. Enabled by default on ordinary streamed MoE, opt-in on looped Inkling. |

`MODELC_MOE_LOW=3` offers P0 and T1 to the allocator. A real layer-8 probe on the coldest quarter of experts measured roughly 0.0027 KL for 2-bit, 0.0028 for ternary and 0.0038 for pruning. The experiment ranks alternatives within that layer. The emitted expert counts and whole-model native quality require the corresponding build report. [Measurement protocol](../../measurements/protocol.md) · [Detailed evidence](../../../measurements/evidence.md)

[Source formats](../../../../src/frontend/nvfp4.c) · [Eligibility and allocation](../../../../src/analysis/moe.c) · [Expert fitting](../../../../src/quant/experts.c) · [Native routing](../../../../runtime/tech/moe.c) · [Run notes](../../../design/weight-transforms.md)
