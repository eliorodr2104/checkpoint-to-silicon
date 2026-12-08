// A config nested in text_config, tensors by name, NVFP4 and MXFP8 stacked experts. Formats as transformers 5.26 reads
// them (source: core_model_loading.Inkling2LoopDequantizeExperts, then Interleave(dim=1) on w13).
#include "nvfp4.h"

#include <math.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

float fp8_e4m3(uint8_t b)
{
    const int exponent = b >> 3 & 15, mantissa = b & 7;
    if (exponent == 15 && mantissa == 7) return NAN;
    const float magnitude = exponent ? ldexpf(1 + mantissa / 8.0f, exponent - 7) : ldexpf(mantissa / 8.0f, -6);
    return b & 0x80 ? -magnitude : magnitude;
}

static const float E2M1[16] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6, -0.0f, -0.5f, -1, -1.5f, -2, -3, -4, -6};

struct row_output { float *values; size_t first, split; };

// For an interleaved tensor, place even source rows first and odd rows after them in gate | up order.
static inline float *output_row(struct row_output out, size_t r, size_t columns)
{
    const size_t row = out.first + r;
    return out.values + (out.split ? row / 2 + (row % 2) * out.split : row) * columns;
}

static void nvfp4_rows(const uint8_t *codes, const uint8_t *scales, float factor, size_t rows, size_t columns,
                       struct row_output out)
{
    check(columns % 16 == 0, "nvfp4: %zu columns are not a multiple of 16", columns);
    float table[256];
    for (int i = 0; i < 256; ++i) table[i] = fp8_e4m3((uint8_t)i);
    for (size_t r = 0; r < rows; ++r) {
        float *row = output_row(out, r, columns);
        for (size_t b = 0; b < columns / 16; ++b) {
            const float scale = table[scales[r * (columns / 16) + b]];
            const uint8_t *in = codes + r * (columns / 2) + b * 8;
            float *o = row + b * 16;
            for (int i = 0; i < 8; ++i) {
                o[2 * i] = E2M1[in[i] & 15] * scale * factor;
                o[2 * i + 1] = E2M1[in[i] >> 4] * scale * factor;
            }
        }
    }
}

void nvfp4_widen(const uint8_t *codes, const uint8_t *scales, float factor, size_t rows, size_t columns, float *out)
{
    nvfp4_rows(codes, scales, factor, rows, columns, (struct row_output){out, 0, 0});
}

static void mxfp8_rows(const uint8_t *values, const uint8_t *scales, size_t rows, size_t columns, struct row_output out)
{
    check(columns % 32 == 0, "mxfp8: %zu columns are not a multiple of 32", columns);
    float table[256];
    for (int i = 0; i < 256; ++i) table[i] = fp8_e4m3((uint8_t)i);
    for (size_t r = 0; r < rows; ++r) {
        float *row = output_row(out, r, columns);
        for (size_t b = 0; b < columns / 32; ++b) {
            const float scale = ldexpf(1, (int)scales[r * (columns / 32) + b] - 127);
            for (size_t i = b * 32; i < b * 32 + 32; ++i) row[i] = table[values[r * columns + i]] * scale;
        }
    }
}

void mxfp8_widen(const uint8_t *values, const uint8_t *scales, size_t rows, size_t columns, float *out)
{
    mxfp8_rows(values, scales, rows, columns, (struct row_output){out, 0, 0});
}

static unsigned count(const struct json *object, const char *key)
{
    const double value = json_number(object, key, -1);
    check(value >= 0 && value <= 1e9 && value == (unsigned)value, "config.json: text_config lacks %s", key);
    return (unsigned)value;
}

void text_config(struct model *m, const struct json *config)
{
    const struct json *text = json_get(config, "text_config");
    check(text && text->type == JSON_OBJECT, "config.json: no text_config");
    const struct json *architectures = json_get(config, "architectures");
    m->architecture = checked_strdup(architectures && architectures->type == JSON_ARRAY && architectures->count
                                     && architectures->items[0].type == JSON_STRING ? architectures->items[0].string
                                                                                     : json_string(config, "model_type", ""));
    m->roles_absent = true;
    m->layers = count(text, "num_hidden_layers");
    m->width = count(text, "hidden_size");
    m->heads = count(text, "num_attention_heads");
    m->kv_heads = count(text, "num_key_value_heads");
    m->head_dim = count(text, "head_dim");
    m->vocab = count(text, "vocab_size");
    m->context = (unsigned)json_number(text, "model_max_length", 0);
    m->experts = count(text, "n_routed_experts");
    m->experts_per_token = count(text, "num_experts_per_tok");
    m->expert_hidden = m->hidden = count(text, "intermediate_size");
    m->norm_eps = (float)json_number(text, "rms_norm_eps", 1e-6);
    check(!json_number(text, "n_shared_experts", 0), "config.json: shared experts (not in this frontend)");
}

const struct tensor *model_tensor(const struct model *m, const char *name)
{
    for (size_t i = 0; i < m->tensor_count; ++i)
        if (!strcmp(m->tensors[i].name, name)) return m->tensors + i;
    return NULL;
}

struct widen_job { const struct tensor *values, *scales; float factor; size_t columns, first, split; float *out; };

static void widen_rows(const void *context, size_t begin, size_t end)
{
    const struct widen_job *j = context;
    const size_t row = j->first + begin;
    const struct row_output out = {j->out, begin, j->split};
    if (j->factor) {
        nvfp4_rows(j->values->data + row * (j->columns / 2), j->scales->data + row * (j->columns / 16), j->factor,
                   end - begin, j->columns, out);
    } else {
        mxfp8_rows(j->values->data + row * j->columns, j->scales->data + row * (j->columns / 32), end - begin,
                   j->columns, out);
    }
}

static void reclaim_expert_pages(const struct model *m, const struct tensor *t, unsigned expert)
{
    const size_t page = (size_t)getpagesize(), bytes = t->bytes / m->experts;
    const uintptr_t address = (uintptr_t)t->data + expert * bytes;
    for (size_t i = 0; i < m->file_count; ++i) {
        const struct mapped file = m->files[i];
        const uintptr_t base = (uintptr_t)file.data;
        if (address < base || address - base >= file.size) continue;
        const size_t offset = address - base;
        check(bytes <= file.size - offset, "expert source interval is outside its checkpoint file");
        const size_t begin = (offset + page - 1) / page * page, end = (offset + bytes) / page * page;
        // A partial page can also hold a neighboring expert that another worker is widening.
        if (begin < end) drop_range(file, begin, end - begin);
        return;
    }
}

// Expert e of "model.llm.layers.L.mlp.experts.NAME" (rows x columns) into out.
static void widen_expert(const struct model *m, unsigned layer, const char *name, unsigned e, size_t rows,
                         size_t columns, size_t split, float *out, bool reclaim)
{
    char key[160];
    snprintf(key, sizeof(key), "model.llm.layers.%u.mlp.experts.%s", layer, name);
    const size_t length = strlen(key);
    const struct tensor *values = model_tensor(m, key);
    snprintf(key + length, sizeof(key) - length, "_scale");
    const struct tensor *scales = model_tensor(m, key);
    snprintf(key + length, sizeof(key) - length, "_amax");
    const struct tensor *amax = model_tensor(m, key);
    snprintf(key + length, sizeof(key) - length, "_outer_scale_denominator");
    const struct tensor *denominator = model_tensor(m, key);
    check(values && scales && values->rank == 3 && values->shape[0] == m->experts && values->shape[1] == rows,
          "layer %u: no stacked expert tensor %s of %zu rows", layer, name, rows);
    float factor = 0;
    if (amax) {  // NVFP4
        check(values->dtype == DTYPE_U8 && scales->dtype == DTYPE_F8_E4M3 && values->shape[2] * 2 == columns
              && scales->shape[2] * 16 == columns && amax->dtype == DTYPE_F32 && tensor_elements(amax) == m->experts
              && denominator && denominator->dtype == DTYPE_F32 && tensor_elements(denominator) == 1,
              "layer %u: %s is not NVFP4 as expected", layer, name);
        factor = ((const float *)amax->data)[e] / *(const float *)denominator->data;
        check(factor > 0, "layer %u: %s of expert %u has a zero amax", layer, name, e);
    } else {
        check(values->dtype == DTYPE_F8_E4M3 && scales->dtype == DTYPE_U8 && values->shape[2] == columns
              && scales->shape[2] * 32 == columns, "layer %u: %s is not MXFP8 as expected", layer, name);
    }
    parallel_for(rows, 64, &(struct widen_job){values, scales, factor, columns, e * rows, split, out}, widen_rows);
    if (reclaim) reclaim_expert_pages(m, values, e), reclaim_expert_pages(m, scales, e);
}

static void stacked_expert_widen(const struct model *m, unsigned layer, unsigned e, float *gate_up, float *down, bool reclaim)
{
    const size_t W = m->width, F = m->expert_hidden;
    widen_expert(m, layer, "w13_weight", e, 2 * F, W, F, gate_up, reclaim);
    widen_expert(m, layer, "w2_weight", e, W, F, 0, down, reclaim);
}

void stacked_expert(const struct model *m, unsigned layer, unsigned e, float *gate_up, float *down)
{
    stacked_expert_widen(m, layer, e, gate_up, down, false);
}

void stacked_expert_reclaim(const struct model *m, unsigned layer, unsigned e, float *gate_up, float *down)
{
    stacked_expert_widen(m, layer, e, gate_up, down, true);
}
