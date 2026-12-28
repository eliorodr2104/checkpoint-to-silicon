// Block reconstruction, scales only (compile stage 8b, after GPTQ and repair). With the codes fixed, each block's
// headers (scales, offsets, row units) and norm gains are refit so that, on the quantized model's own stream, the
// quantized block reproduces what the FP32 block makes of the same input. Block by block, in closed form:
//   q, k, v and the attention norm gain against the FP32 q, k, v;
//   o against the FP32 attention output (it absorbs the error of q, k, v);
//   gate, up and the FFN norm gain against the FP32 gate and up on the FP32 FFN input (they absorb the attention's);
//   down against the FP32 block output (it absorbs the rest).
// Each refit is refit_headers (or a W x W solve for a gain) on moments over RECON_ROWS rows of the train splits, away
// from the gate rows; every 16th row is held out and only measured.
#pragma once

#include "sequential.h"

enum { RECON_ROWS = 1024, RECON_LENGTH = 256 };

// Updates quantized->packed and quantized->values (matrices and norm gains). Reads the FP32 weights from the model's
// checkpoint one layer at a time.
// Fails unless every layer is a dense decoder layer. Error compensation (quant.h) is refused too: it aims a block at the
// original's stream, this at the block's own output, and on the 0.5B at 2 bits the two together raised KL by 11%.
void reconstruct_check(const struct model *model);
void reconstruct_blocks(struct quantized_model *quantized, const char *corpora);
