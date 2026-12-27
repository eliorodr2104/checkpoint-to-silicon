// GPU prefill (metal.m, prefill.metal): the decoder layers on T tokens at once, sharing the KV cache with the CPU.
#include <stdbool.h>
#include <stddef.h>
#include "metal_experts.h"

struct gpu_matrix { size_t offset; unsigned bits; };
struct gpu_layer {
    struct gpu_matrix q, k, v, o, gate, up, down;
    size_t bias_q, bias_k, bias_v, pre_norm, post_norm;  // byte offsets into the weights, SIZE_MAX for none
};
struct gpu_model {
    const unsigned char *weights;
    size_t bytes;
    unsigned layers, width, hidden, heads, kv, rotation_width, rotation_hidden;
    const signed char *signs_width, *signs_hidden;
    const float *frequency;
    const struct gpu_layer *layer;
    unsigned groups;        // fewest threadgroups for a 64-row matmul tile, else 32 rows
    unsigned short_tokens;
    unsigned split;         // 1: split-K for down when it has fewer than `groups` threadgroups
    unsigned staging;       // matmul staging: 0 64-column steps, 1 32-column steps in 8x8 blocks, 2 the same double-buffered  // longest pass whose token tile (16, 32, 64) is chosen by padding; longer ones take 64
};

// Loads the embedded metallib and charges new buffers through reserve. A finite budget is checked before charging.
bool gpu_open(const struct gpu_model *model, void (*reserve)(size_t), size_t budget);
// The rotary frequencies and their cos/sin gain from the next pass on (dynamic YaRN, native.c's rope_rotate).
void gpu_rope(const float *frequency, float gain);
// Opt in only for stable KV mappings. Disable between passes before unmapping or changing protection.
void gpu_cache_reuse(bool enable);
// x: T rows of `width` floats, the embeddings in, the last hidden states (before the output norm) out.
// keys[l], values[l]: layer l's FP16 keys and values in the CPU's KV cache, `kv` halves per position, page aligned.
// Each is wrapped without a copy for `bytes` (a page multiple covering position + T positions): Metal wires what a
// command buffer uses, so it gets only the positions in use, never the cache's reservation.
// On false discard x and recompute from token IDs. Earlier chunks and new KV slots may have been written.
bool gpu_forward(float *x, unsigned T, unsigned position, void *const *keys, void *const *values, size_t bytes);
// The same pass without waiting (one split pass, T <= 512, else false): gpu_wait_layer returns once the keys and values
// of that layer are in the cache, gpu_end waits for the pass, writes x as gpu_forward does and returns the ms from
// gpu_begin to the GPU's end. On a failed wait skip consumers and still call gpu_end.
// A negative duration means command failure. Retry the whole split on CPU.
bool gpu_begin(float *x, unsigned T, unsigned position, void *const *keys, void *const *values, size_t bytes);
bool gpu_wait_layer(unsigned layer);
double gpu_end(float *x, unsigned T);

// CPU-led prefill joins each command before the first consumer of its rows.
struct gpu_hybrid_config {
    const unsigned char *weights;
    size_t weight_bytes, budget, expert_headroom;
    unsigned width, hidden, capacity, expert_capacity, shared_hidden, hyper_streams, hyper_rank;
    bool pressure, bf16_tiled;
    bool residual, message, message_full, bf16, convolution, attention, attention_full, experts;
};
// Returns charged workspace bytes, or zero when the selected Metal ops could not open. Core weights are borrowed.
size_t gpu_hybrid_open(const struct gpu_hybrid_config *config);
// One outstanding shared branch. Join publishes down and optional sigmoid factors only on success.
bool gpu_shared_begin(const float *input, unsigned tokens, unsigned hidden, size_t gate, size_t up, size_t down, size_t mix);
bool gpu_shared_join(float *down, float *factors);
struct gpu_hyper_read {
    unsigned width, streams, rank, tokens;
    float eps;
    size_t norm, down, up, inject;
};
bool gpu_hyper_read(const struct gpu_hyper_read *read, const float *carry, float *output, float *inject);
bool gpu_hybrid_residual(const float *const *sources, unsigned count, size_t queries, unsigned query_count,
                         unsigned tokens, float *const *out);
struct gpu_message {
    size_t query, down, forget, gain;
    const float *hidden;
    float *out;
};
bool gpu_hybrid_messages(const float *const *previous, unsigned sources, const struct gpu_message *message,
                         unsigned count, unsigned rank, float eps, unsigned tokens);
bool gpu_hybrid_message_linear(const float *input, size_t down, size_t forget, size_t gain, unsigned rank,
                               unsigned tokens, bool sme, float *f, float *g);
bool gpu_hybrid_bf16(const float *input, unsigned cols, unsigned tokens, unsigned count, const size_t *offset,
                      const unsigned *rows, float *const *out, bool sme);
bool gpu_hybrid_conv(const float *input, const float *ring, unsigned ring_rows, size_t offset, const float *dynamic,
                     unsigned channels, unsigned head_width, unsigned taps, unsigned tokens, unsigned position,
                     float *out);
struct gpu_attention {
    const float *query, *relative, *sinks;
    const void *keys, *values, *new_keys, *new_values;
    size_t projection;
    unsigned tokens, position, window, slots, heads, kv_heads, head_width, rank, extent;
    float scale;
    const uint16_t *mask;
    unsigned mask_stride;
};
// FP16 only. When slots is nonzero, keys/values are the CPU ring and new_keys/new_values are the rounded current pass.
bool gpu_hybrid_attention(const struct gpu_attention *attention, float *out);
struct gpu_qk_view { const float *scores; unsigned first, keys; };
// The view is shared staging valid until the next GPU call. In a ring all the requested rows are already committed.
struct gpu_qk_view gpu_hybrid_qk(const struct gpu_attention *attention);
#include "metal_metrics.h"
const char *gpu_open_failure(void);
struct gpu_hybrid_metrics gpu_hybrid_take_metrics(void);
