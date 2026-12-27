// Mapped Inkling 2 DSpark sidecar. Weight pointers contain BF16 words and live until the checkpoint is closed.
// In a packed sidecar (draft_pack) the tensors dspark_packable names are stored as NAME DSPARK_PACKED instead: U8 rows of
// 64-element groups, each an FP16 offset, an FP16 scale and 32 bytes of unsigned codes (byte j: element j low, j + 32 high).
// Their pointers then lead to those bytes. Read them through dspark_widen or dspark_linear (dspark_block.h).
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct model;

#define DSPARK_PACKED ".q4g64"
enum { DSPARK_GROUP = 64, DSPARK_GROUP_BYTES = 4 + DSPARK_GROUP / 2 };

struct dspark_layer {
    unsigned context_window;  // 0 is full attention
    const uint16_t *fuse, *dflare_norm, *input_norm, *post_norm;
    const uint16_t *q_norm, *k_norm, *k_ctx_norm;
    const uint16_t *q, *k, *v, *o, *k_ctx, *v_ctx;
    const uint16_t *gate, *up, *down;
};

struct dspark_checkpoint {
    unsigned width, layers, heads, kv_heads, head_dim, hidden, context, block, rank;
    unsigned vocab, padded_vocab, taps;
    float eps, theta, cap;
    bool packed;  // the projections and the Markov embedding are 4-bit groups
    unsigned *visit;
    struct dspark_layer *layer;
    const uint16_t *fuse, *mask, *norm, *markov_norm, *previous, *projection, *projection_bias;
    const uint16_t *hidden_out, *hidden_out_bias;
    struct model *storage;  // owns the mapping and tensor metadata
    struct model *head_storage;
    size_t sidecar_bytes, head_bytes;
};

// Whether a packed sidecar stores this tensor (by its BF16 name) in groups: the projections and the Markov embedding.
bool dspark_packable(const char *name);
// Parses supported draft metadata without opening weights. A config without DSpark returns false.
bool dspark_config_open(struct dspark_checkpoint *draft, const char *directory);
// Reads directory/config.json and the sidecar (NULL selects directory/mtp.safetensors). The target weights stay closed.
void dspark_checkpoint_open(struct dspark_checkpoint *draft, const char *directory, const char *sidecar);
// Maps only the target's original BF16 readout shard. The selected tensor lives until the checkpoint is closed.
const uint16_t *dspark_checkpoint_head(struct dspark_checkpoint *draft, const char *directory, const char *name);
void dspark_checkpoint_close(struct dspark_checkpoint *draft);
