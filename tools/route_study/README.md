Offline studies of expert caching and lookahead on a captured decode stream (clang -O2; `look.c` needs `-framework Accelerate`).

Capture: run any MoE package with `MODEL_ROUTE_DUMP=routes.bin` through `serve` or `generate` (decode only). Records are
`u32 plan, layer, K`, `K u16` experts, `K f32` weights and the FFN input as 2048 `f16`, layers 0..39 in order per token.
`look.c routes.bin routers.bin CAP` needs `routers.bin`, the 40 BF16 router matrices concatenated (256 x 2048 each).

- `look.c`: recall and precision of next-layer expert predictions (stale router, ridge map) against an LRU simulation.
- `pol.c`: LRU, decayed LFU, LRU-K and Belady's bound on the same stream.
- `blk.c`: misses and stalled layer visits for blocks of k tokens (what a verification block costs).
- `skip.c`: how many cold reads carry a small router weight.
- `rd.c`: latency of one expert-sized read split into 1 to 4 concurrent chunks.

Results: [qwen4-expert-lookahead-m4.json](../../docs/measurements/qwen4-expert-lookahead-m4.json).
- `size.c` (with `sizes.py`, which reads the per-expert sizes from a lowered `schedule.h`): the expert cache at equal bytes with experts of their real sizes: fixed slots of the largest expert against one pool per size, mixed slots (an expert takes any slot at least as large) and a 16 KiB page arena. `size routes.bin sizes.txt PREFIX_BYTES SLOT_BYTES...`.
- `prompts.py` (serve input for a capture or a timed run) and `abba_compact.py` (fixed against compact slots, ABBA on one binary, tokens compared across arms).
