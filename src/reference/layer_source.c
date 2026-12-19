#include "layer_source.h"

#include <CommonCrypto/CommonDigest.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "../common/json.h"
#include "../common/util.h"
#include "../compile.h"
#include "../eval/eval.h"
#include "../emit/staged_link.h"
#include "../frontend/nvfp4.h"
#include "../frontend/ple.h"
#include "../frontend/recipes.h"
#include "../frontend/tokenizer.h"
#include "../lower/lower.h"
#include "../lower/staged.h"
#include "../quant/stage_reader.h"
#include "../quant/layer_stage.h"
#include "bound_text.h"
#include "interpret.h"
#include "ple_bundle.h"
#include "ple_codec.h"
#include "reference.h"

enum layer_dependency { LAYER_WEIGHT = 1, PLE_HASH, PLE_TABLE, DEPENDENCY_COUNT };

struct layer_layout {
    struct model model;
    struct json *manifest, *index;
    uint64_t *offsets;
    bool keep_offsets;
    const struct json *shards, *owners;
    const struct application *application;
    uint8_t *needed;
    bool readout, packed_operands;
};

static void add_descriptor(void *context, const struct tensor *tensor, const char *path, uint64_t offset)
{
    (void)path;
    struct layer_layout *layout = context;
    struct model *m = &layout->model;
    m->tensors = checked_realloc(m->tensors, (m->tensor_count + 1) * sizeof(*m->tensors));
    if (layout->keep_offsets) {
        layout->offsets = checked_realloc(layout->offsets, (m->tensor_count + 1) * sizeof(*layout->offsets));
        layout->offsets[m->tensor_count] = offset;
    }
    struct tensor *target = m->tensors + m->tensor_count++;
    *target = *tensor;
    target->name = checked_strdup(tensor->name);
}

static void add_ple_dependency(void *context, const char *name, bool table)
{
    const struct layer_layout *layout = context;
    const struct tensor *tensor = model_tensor(&layout->model, name);
    check(tensor, "apply-layer: missing PLE descriptor %s", name);
    layout->needed[tensor - layout->model.tensors] = table ? PLE_TABLE : PLE_HASH;
}

static unsigned number(const char *text, unsigned limit, const char *what)
{
    check(*text && strspn(text, "0123456789") == strlen(text), "apply-layer: invalid %s", what);
    errno = 0;
    const unsigned long value = strtoul(text, NULL, 10);
    check(!errno && value <= limit, "apply-layer: %s exceeds %u", what, limit);
    return (unsigned)value;
}

static void add_weight(struct layer_layout *layout, const struct binding *b)
{
    if (!b->tensor) return;
    check(!b->row0 && !b->stride && !b->experts && b->source == SRC_PLAIN,
          "apply-layer: unsupported tensor layout %s", b->tensor->name);
    layout->needed[b->tensor - layout->model.tensors] = LAYER_WEIGHT;
}

static void add_reference_weight(struct layer_layout *layout, const struct binding *b, enum slot slot)
{
    if (!layout->packed_operands || general_source_binding(layout->model.composition, b, slot)) add_weight(layout, b);
}

static void layer_dependencies(struct layer_layout *layout, const char *stage)
{
    const struct model *m = &layout->model;
    const struct composition *c = m->composition;
    layout->needed = calloc(m->tensor_count, sizeof(*layout->needed));
    check(layout->needed, "out of memory");
    if (!strcmp(stage, "embed")) {
        check(c->prologue->tech == TECH_EMBED, "apply-layer: requires an embedding prologue");
        const struct binding *b = op_binding(c, c->prologue, -1, SLOT_EMBED_WEIGHT);
        check(b->tensor, "apply-layer: missing embedding weight");
        add_reference_weight(layout, b, SLOT_EMBED_WEIGHT);
        return;
    }
    if (!strcmp(stage, "readout")) {
        check(c->epilogue_count == 2 && c->epilogue[0].tech == TECH_HYPER_READ && c->epilogue[1].tech == TECH_UNEMBED,
              "apply-layer: requires a final hyper merge and readout");
        layout->readout = true;
        for (unsigned i = 0; i < c->epilogue_count; ++i) {
            const struct op *o = c->epilogue + i;
            for (enum slot s = slot_first[o->tech]; s < slot_first[o->tech + 1]; ++s)
                add_reference_weight(layout, op_binding(c, o, -1, s), s);
        }
        return;
    }
    const unsigned l = number(stage, c->layers - 1, "layer");
    const struct application *a = layout->application = c->run + l;
    check(a->layer == l && !a->control && !a->pass, "apply-layer: unsupported application");
    const struct block *block = c->blocks + a->block;
    for (unsigned i = 0; i < block->count; ++i) {
        const struct op *o = block->ops + i;
        for (enum slot s = slot_first[o->tech]; s < slot_first[o->tech + 1]; ++s)
            add_reference_weight(layout, op_binding(c, o, (int)l, s), s);
    }
    if (c->ngram_layer && c->ngram_layer[l]) ple_layer_dependencies(m->ple, l, add_ple_dependency, layout);
}

static void add_lower_operands(struct layer_layout *layout, const struct op *ops, unsigned count, int layer)
{
    const struct composition *c = layout->model.composition;
    for (unsigned i = 0; i < count; ++i)
        for (enum slot s = slot_first[ops[i].tech]; s < slot_first[ops[i].tech + 1]; ++s) {
            const struct binding *b = op_binding(c, ops + i, layer, s);
            if (general_source_binding(c, b, s)) add_weight(layout, b);
        }
}

static void lower_dependencies(struct layer_layout *layout)
{
    const struct composition *c = layout->model.composition;
    layout->needed = calloc(layout->model.tensor_count, sizeof(*layout->needed));
    check(layout->needed, "out of memory");
    add_lower_operands(layout, c->prologue, c->prologue_count, -1);
    add_lower_operands(layout, c->epilogue, c->epilogue_count, -1);
    for (unsigned a = 0; a < c->run_count; ++a) {
        const struct application *application = c->run + a;
        const struct block *block = c->blocks + application->block;
        add_lower_operands(layout, block->ops, block->count, (int)application->layer);
        if (c->ngram_layer && c->ngram_layer[application->layer])
            ple_layer_dependencies(layout->model.ple, application->layer, add_ple_dependency, layout);
    }
}

static void lower_metadata(struct layer_layout *layout, const char *directory, const struct json *config)
{
    struct model *m = &layout->model;
    m->roles_absent = true;
    m->directory = checked_strdup(directory);
    const struct json *pin = json_get(layout->manifest, "generation_config_sha256");
    check(pin && (pin->type == JSON_NULL || pin->type == JSON_STRING),
          "lower-stages: pin generation_config.json or declare its absence in the source manifest");
    char *path = path_join(directory, "generation_config.json");
    struct json *generation = NULL;
    if (pin->type == JSON_NULL) {
        struct stat status;
        check(lstat(path, &status) && errno == ENOENT, "lower-stages: unexpected generation_config.json");
    } else generation = read_pinned_json(path, pin->string, NULL);
    model_stop_ids(m, config, generation);
    json_free(generation), free(path);
    check(m->stop_count, "lower-stages: source has no end-of-sequence token");
    for (unsigned i = 0; i < m->stop_count; ++i)
        check(m->stop_ids[i] < m->composition->readout, "lower-stages: stop token outside the source readout");
}

static void load_layout(struct layer_layout *layout, const char *directory, const char *pin, const char *layer)
{
    char *manifest_path = path_join(directory, "shards.json");
    layout->manifest = read_pinned_json(manifest_path, pin, NULL);
    check(json_number(layout->manifest, "schema", -1) == 1, "apply-layer: unsupported shard manifest schema");
    char *config_path = path_join(directory, "config.json"), *index_path = path_join(directory, "model.safetensors.index.json");
    struct json *config = read_pinned_json(config_path, json_string(layout->manifest, "config_sha256", ""), NULL);
    layout->index = read_pinned_json(index_path, json_string(layout->manifest, "index_sha256", ""), NULL);
    layout->shards = json_get(layout->manifest, "shards"), layout->owners = json_get(layout->index, "weight_map");
    const struct recipe *recipe = mixer_recipe(config);
    check(recipe && recipe->checkpoint_layout == CHECKPOINT_BOUND_TEXT_V1, "apply-layer: requires the bound-text reference");
    struct model *m = &layout->model;
    m->model_type = checked_strdup(recipe->model_type);
    m->ple = checked_malloc(sizeof(*m->ple));
    read_ple_pinned_metadata(directory, layout->index, layout->shards, config, m->ple, add_descriptor, layout);
    model_bind_layout(m, recipe, config, config_path);
    const struct composition *c = m->composition;
    check(c->layers && c->run_count == c->layers && !c->loop.passes && c->residual.kind == RESIDUAL_HYPER,
          "apply-layer: requires one independent application per stored layer");
    if (layer) layer_dependencies(layout, layer);
    else {
        if (!m->ple->layer_count) ple_manifest_free(m->ple), free(m->ple), m->ple = NULL;
        lower_dependencies(layout);
        lower_metadata(layout, directory, config);
    }
    json_free(config);
    free(manifest_path), free(config_path), free(index_path);
}

static struct file_hash *bind_fragment(struct layer_layout *layout, struct model *fragments, char *const *args, bool published_ple)
{
    const char *owner = args[0], *pin = args[1], *path = args[2];
    const struct json *declared = json_get(layout->shards, owner);
    check(declared, "apply-layer: unknown source shard %s", owner);
    const size_t first = fragments->tensor_count;
    struct file_hash *proof = read_pinned_fragment(fragments, path, pin, owner, json_string(declared, "source_sha256", ""));
    bool used = false;
    for (size_t i = first; i < fragments->tensor_count; ++i) {
        const struct tensor *actual = fragments->tensors + i;
        const char *expected_owner = json_string(layout->owners, actual->name, "");
        const struct tensor *expected = model_tensor(&layout->model, actual->name);
        check(expected && !strcmp(owner, expected_owner) && expected->dtype == actual->dtype && expected->bytes == actual->bytes
              && expected->rank == actual->rank && !memcmp(expected->shape, actual->shape, sizeof(actual->shape)),
              "apply-layer: %s conflicts with the pinned layout for %s", path, actual->name);
        const size_t at = (size_t)(expected - layout->model.tensors);
        if (!layout->needed[at] || (published_ple && layout->needed[at] == PLE_TABLE)) continue;
        struct tensor *bound = layout->model.tensors + at;
        check(!bound->data, "apply-layer: duplicate fragment weight %s", bound->name);
        bound->data = actual->data;
        used = true;
    }
    check(used, "apply-layer: %s carries no dependency of the selected layer", path);
    return proof;
}

static struct rows read_layer_ids(FILE *input, const struct model *m, bool scored_prefix, size_t limit)
{
    char word[32];
    struct rows rows = {0};
    uint32_t *ids = NULL;
    size_t capacity = 0;
    while (fscanf(input, "%31s", word) == 1) {
        check(rows.count < limit, limit == 1 ? "apply-layer: expected exactly one token row" : "apply-layer: extra token row");
        const unsigned tokens = number(word, m->context, "token count");
        check(tokens && m->vocab, "apply-layer: empty row or vocabulary");
        check(!scored_prefix || tokens > 1, "apply-layer: --score requires at least one input position and one target");
        check(!rows.count || tokens == rows.length, scored_prefix
              ? "apply-layer: scored rows must have the same token count"
              : "apply-layer: rows must have the same token count");
        if (rows.count == capacity) {
            check(capacity <= SIZE_MAX / 2, "apply-layer: token rows exceed the addressable size");
            capacity = capacity ? capacity * 2 : 1;
            check(capacity <= SIZE_MAX / tokens / sizeof(*ids), "apply-layer: token rows exceed the addressable size");
            ids = checked_realloc(ids, capacity * tokens * sizeof(*ids));
        }
        for (unsigned i = 0; i < tokens; ++i) {
            check(fscanf(input, "%31s", word) == 1, "apply-layer: expected %u token IDs", tokens);
            ids[rows.count * tokens + i] = number(word, m->vocab - 1, "token ID");
        }
        ++rows.count;
        rows.length = tokens;
    }
    check(feof(input) && !ferror(input) && rows.count, "apply-layer: expected COUNT ID ...");
    rows.ids = ids;
    return rows;
}

static char *pending_carry;

static void discard_pending_carry(void)
{
    if (!pending_carry) return;
    unlink(pending_carry);
    free(pending_carry);
    pending_carry = NULL;
}

static FILE *open_carry_output(const char *path)
{
    check(atexit(discard_pending_carry) == 0, "apply-layer: cannot register carry cleanup");
    char *temporary = checked_malloc(strlen(path) + sizeof(".part.XXXXXX"));
    sprintf(temporary, "%s.part.XXXXXX", path);
    const int fd = mkstemp(temporary);
    check(fd >= 0, "apply-layer: cannot stage carry %s: %s", path, strerror(errno));
    pending_carry = temporary;
    FILE *out = fdopen(fd, "wb");
    check(out, "apply-layer: cannot open carry output %s: %s", path, strerror(errno));
    return out;
}

static void publish_carry(FILE *out, const char *path)
{
    const bool ready = !fflush(out) && !fsync(fileno(out));
    check(!fclose(out) && ready && !renamex_np(pending_carry, path, RENAME_EXCL), "apply-layer: cannot publish carry %s", path);
    free(pending_carry);
    pending_carry = NULL;
}

static bool pinned_path(const char *text)
{
    return strspn(text, "0123456789abcdef") == 64 && text[64] == ':' && text[65] == '/';
}

static FILE *open_carry_input(const char *input, size_t bytes, bool require_pin, bool *pinned)
{
    *pinned = pinned_path(input);
    check(*pinned || !require_pin, "apply-layer: verified carry requires a SHA256:/absolute/path carry input");
    const char *path = *pinned ? input + 65 : input;
    const int fd = open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    struct stat status;
    check(fd >= 0 && !fstat(fd, &status) && S_ISREG(status.st_mode) && (uint64_t)status.st_size == bytes,
          "apply-layer: %s must have %zu bytes of FP32 carry", path, bytes);
    FILE *file = fdopen(fd, "rb");
    check(file, "apply-layer: cannot open carry %s: %s", path, strerror(errno));
    return file;
}

static bool receipt_string(const struct json *record, const char *field, const char *expected)
{
    const struct json *value = json_get(record, field);
    return value && value->type == JSON_STRING && value->count == strlen(expected) &&
           !memcmp(value->string, expected, value->count);
}

void require_reference_carry(const struct json *r, const struct reference_carry_identity *e)
{
    const unsigned layer = e->next_layer;
    const bool consecutive = layer ? !json_get(r, "stage") && json_number(r, "layer", -1) == layer - 1 :
                                     receipt_string(r, "stage", "embed") && !json_get(r, "layer");
    check(consecutive && json_number(r, "chain_steps", 0) == (double)layer + 1,
          "apply-layer: previous receipt does not continue the embedding and layer sequence");
    check(receipt_string(r, "manifest_sha256", e->manifest) && receipt_string(r, "reference_id", e->producer) &&
          receipt_string(r, "ids_sha256", e->ids) && (!e->carry || receipt_string(r, "carry_sha256", e->carry)),
          "apply-layer: previous receipt differs in source, reference, ordered IDs or carry");
    check(receipt_string(r, "reference_settings_sha256", e->settings), "apply-layer: previous reference settings differ");
    const struct rows *rows = e->rows;
    const struct model *m = e->model;
    const bool score_kind = e->packed_search ? receipt_string(r, "kind", "packed-search") : !json_get(r, "kind");
    const bool correct_kind = e->scored_prefix ? json_bool(r, "scored_prefix", false) && score_kind :
        receipt_string(r, "kind", "bf16-calibration") && !json_bool(r, "scored_prefix", true);
    check(correct_kind && json_number(r, "rows", 0) == (double)rows->count &&
          json_number(r, "input_tokens", 0) == (double)rows->length &&
          json_number(r, "tokens", 0) == (double)(rows->length - e->scored_prefix) &&
          json_number(r, "width", 0) == m->width && json_number(r, "streams", 0) == m->composition->residual.streams &&
          json_number(r, "carry_bytes", 0) == (double)e->bytes,
          "apply-layer: previous %s geometry differs", e->scored_prefix ? "scoring" : "BF16 calibration");
}

struct packed_search {
    struct stage_reader weights;
    struct stage_file file;
    struct search_cohort cohort;
    struct rows ids;
    char pin[65], preview_plan_sha256[65], preview_mixed[96];
    unsigned domains, preview_bits;
};

static void check_previous_stage(const char *previous, const char *input, struct reference_carry_identity expected,
                                 const struct packed_search *search)
{
    check(pinned_path(previous), "apply-layer: --after requires a SHA256:/absolute/path receipt");
    char pin[65] = {0}, carry[65] = {0};
    memcpy(pin, previous, 64);
    memcpy(carry, input, 64);  // open_carry_input has checked the pin format.
    struct json *r = read_pinned_json(previous + 65, pin, NULL);
    expected.carry = carry;
    require_reference_carry(r, &expected);
    if (search) {
        check(receipt_string(r, "search_manifest_sha256", search->pin) &&
              receipt_string(r, "search_ids_sha256", search->cohort.ids) &&
              receipt_string(r, "readout_mask_sha256", search->cohort.readout_mask) &&
              receipt_string(r, "calibration_ids_sha256", search->weights.cohort.ids) &&
              json_number(r, "weighting", -1) == search->weights.cohort.weighting &&
              json_number(r, "prior", -1) == search->weights.cohort.prior &&
              json_number(r, "domain_mask", -1) == search->domains,
              "apply-layer: previous packed search cohort, mask or width plan differs");
        char prefix[65];
        stage_prefix_digest(expected.model, search->weights.q.bits, expected.next_layer, prefix);
        check(stage_plan_matches(r, search->weights.cohort.widths, prefix),
              "apply-layer: previous packed search used different prefix widths");
        const struct composition *composition = expected.model->composition;
        for (unsigned l = 0; composition->ngram_layer && l < expected.next_layer; ++l) {
            if (!composition->ngram_layer[l]) continue;
            const struct json *bits = json_get(r, "ple_preview_bits");
            check((!bits && !search->preview_bits) || (bits && bits->type == JSON_NUMBER &&
                  json_number(r, "ple_preview_bits", -1) == search->preview_bits),
                  "apply-layer: search carry uses a different PLE precision");
            check(*search->preview_mixed ? receipt_string(r, "ple_preview_mixed", search->preview_mixed)
                                         : !json_get(r, "ple_preview_mixed"),
                  "apply-layer: search carry uses a different mixed PLE preview");
            const char *plan = search->preview_plan_sha256;
            check(*plan ? receipt_string(r, "ple_preview_plan_sha256", plan) : !json_get(r, "ple_preview_plan_sha256"),
                  "apply-layer: search carry uses a different PLE preview plan");
            break;
        }
        if (expected.next_layer < expected.model->layers)
            check(receipt_string(r, "quant_stage_sha256", search->file.previous),
                  "apply-layer: incoming search carry came from a different packed calibration predecessor");
    }
    json_free(r);
}

static struct tokenizer_source *verified_layout_codec(const struct layer_layout *layout, const char *directory)
{
    struct tokenizer_source *codec = tokenizer_source_load(directory);
    char tokenizer[65];
    if (codec) memcpy(tokenizer, codec->assets[TOKENIZER_JSON].sha256, sizeof(tokenizer));
    else {
        char *path = path_join(directory, "tokenizer.json");
        sha256_file(path, tokenizer);
        free(path);
    }
    check(receipt_string(layout->manifest, "tokenizer_json_sha256", tokenizer) &&
          receipt_string(layout->manifest, "tokenizer_fingerprint_sha256", codec ? codec->profile.fingerprint : ""),
          "apply-layer: tokenizer JSON or codec differs from the pinned source manifest");
    return codec;
}

static struct gate_source_identity layout_origin(const struct layer_layout *layout)
{
    const size_t files = layout->shards->count;
    check(files && files <= SIZE_MAX / 65, "apply-layer: invalid source shard count");
    char (*hashes)[65] = checked_malloc(files * sizeof(*hashes));
    read_pinned_shard_hashes(layout->index, layout->shards, hashes);
    return (struct gate_source_identity){
        .checkpoint = (const char (*)[65])hashes, .files = files,
        .config = json_string(layout->manifest, "config_sha256", ""),
        .index = json_string(layout->manifest, "index_sha256", ""),
        .tokenizer = json_string(layout->manifest, "tokenizer_json_sha256", ""),
        .codec = json_string(layout->manifest, "tokenizer_fingerprint_sha256", "")
    };
}

static struct gate_source_identity gate_origin(const struct layer_layout *layout, const char *directory)
{
    tokenizer_source_free(verified_layout_codec(layout, directory));
    return layout_origin(layout);
}
static void check_search_calibration(const struct model *m, const char *search_path, const struct packed_search *s)
{
    const struct stage_cohort *fit = &s->weights.cohort;
    char *path = path_sibling(search_path, "calibration.ids");
    const int fd = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    struct stat status;
    check(fd >= 0 && !fstat(fd, &status) && S_ISREG(status.st_mode), "apply-layer: expected frozen calibration.ids beside the search manifest");
    FILE *input = fdopen(fd, "r");
    check(input, "apply-layer: cannot open frozen calibration rows");
    const struct rows training = read_layer_ids(input, m, false, fit->rows);
    check(!fclose(input) && training.count == fit->rows && training.length == fit->tokens && training.length <= PANEL_LENGTH,
          "apply-layer: frozen calibration geometry differs from the packed stage");
    char digest[65];
    sha256_bytes((const uint8_t *)training.ids, training.count * training.length * sizeof(*training.ids), digest);
    check(!strcmp(digest, fit->ids), "apply-layer: frozen calibration IDs differ from the packed stage");
    const struct rows search = s->ids;
    for (size_t i = 0; i < search.count; ++i)
        for (size_t k = 0; k < training.count; ++k)
            for (size_t at = 0; at <= search.length - training.length; ++at) {
                const uint32_t *ids = search.ids + i * search.length + at;
                const uint32_t *trained = training.ids + k * training.length;
                check(*ids != *trained || memcmp(ids, trained, training.length * sizeof(*ids)),
                      "apply-layer: search row %zu contains calibration row %zu", i + 1, k + 1);
            }
    free((void *)training.ids), free(path);
}

static void open_packed_search(struct packed_search *s, const struct layer_layout *layout, const char *directory,
                               const char *manifest, const struct pinned_layer_options *options)
{
    const struct model *m = &layout->model;
    check(m->context >= PANEL_LENGTH && m->experts && !m->composition->tied && m->vocab == m->composition->readout,
          "apply-layer: packed search requires a bound decoder with full search context and a separate head");
    check(!getenv("MODELC_ROPE_SCALING"), "apply-layer: packed search requires MODELC_ROPE_SCALING to be unset");
    compile_options_check(m, &(struct compile_options){0});
    tokenizer_source_free(verified_layout_codec(layout, directory));
    const char *path = stage_pin_path(options->search_receipt, s->pin);
    struct json *record = read_pinned_json(path, s->pin, NULL);
    check(receipt_string(record, "kind", "c2si-search-workload-v1") &&
          receipt_string(record, "manifest_sha256", manifest), "apply-layer: search manifest does not identify this source");
    const size_t domains = stage_size(record, "domain_mask");
    check(domains && domains < (1u << LANGUAGES) && domains == languages_served(m, (unsigned)domains),
          "apply-layer: invalid search domain mask");
    s->domains = (unsigned)domains;
    const size_t wanted = PANELS * PANEL_ROWS * (size_t)__builtin_popcount(s->domains);
    s->ids = read_layer_ids(stdin, m, true, wanted);
    search_cohort_from_rows(s->ids, s->domains, NULL, m->composition->readout, &s->cohort);
    check(receipt_string(record, "ids_sha256", s->cohort.ids), "apply-layer: ordered search rows differ from the sealed cohort");
    check(receipt_string(record, "readout_mask_sha256", s->cohort.readout_mask),
          "apply-layer: packed search requires the sealed full-readout mask");
    stage_reader_init(&s->weights, m, manifest, options->packed_widths);
    check(s->weights.q.values.head.rows == m->composition->readout, "apply-layer: packed search head differs from the full readout");
    const size_t next = layout->readout ? (size_t)m->layers + 1 : layout->application ? (size_t)layout->application->layer + 1 : 0;
    stage_reader_open(&s->weights, &s->file, next, options->packed_receipt, options->ple_receipt_pin);
    check(receipt_string(record, "calibration_ids_sha256", s->weights.cohort.ids),
          "apply-layer: packed stage did not use the sealed calibration cohort");
    check_search_calibration(m, path, s);
    json_free(record);
}

static void hash_bytes(CC_SHA256_CTX *hash, const void *pointer, size_t bytes)
{
    const uint8_t *data = pointer;
    while (bytes) {
        const CC_LONG chunk = bytes > UINT32_MAX ? UINT32_MAX : (CC_LONG)bytes;
        CC_SHA256_Update(hash, data, chunk);
        data += chunk;
        bytes -= chunk;
    }
}

static void carry_digest(CC_SHA256_CTX *sha, char hex[65])
{
    uint8_t bytes[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(bytes, sha);
    for (unsigned i = 0; i < sizeof(bytes); ++i) snprintf(hex + i * 2, 3, "%02x", bytes[i]);
}

struct carry_reader {
    FILE *file;
    size_t row_bytes;
    CC_SHA256_CTX sha;
};

static void read_carry_row(void *context, size_t row, float *carry)
{
    struct carry_reader *reader = context;
    check(fread(carry, 1, reader->row_bytes, reader->file) == reader->row_bytes,
          "apply-layer: cannot read carry row %zu", row + 1);
    hash_bytes(&reader->sha, carry, reader->row_bytes);
}

static size_t write_scores(FILE *file, CC_SHA256_CTX *sha, const struct score *scores, size_t rows, unsigned tokens)
{
    struct score total = {0};
    char line[128];
    size_t bytes = 0;
    for (size_t i = 0; i < rows; ++i) {
        const struct score s = scores[i];
        check(s.tokens == tokens && s.hits <= tokens && isfinite(s.nll), "apply-layer: invalid readout score for row %zu", i + 1);
        const int n = snprintf(line, sizeof(line), "ROW %.17g %zu %zu\n", s.nll, s.tokens, s.hits);
        check(n > 0 && (size_t)n < sizeof(line) && fwrite(line, 1, (size_t)n, file) == (size_t)n,
              "apply-layer: cannot write score row %zu", i + 1);
        hash_bytes(sha, line, (size_t)n);
        total.nll += s.nll, total.tokens += s.tokens, total.hits += s.hits, bytes += (size_t)n;
    }
    check(isfinite(total.nll), "apply-layer: invalid readout total");
    const int n = snprintf(line, sizeof(line), "SCORE %.12f %zu %zu\n", total.nll / total.tokens, total.tokens, total.hits);
    check(n > 0 && (size_t)n < sizeof(line) && fwrite(line, 1, (size_t)n, file) == (size_t)n, "apply-layer: cannot write score total");
    hash_bytes(sha, line, (size_t)n);
    return bytes + (size_t)n;
}

struct expert_observation {
    uint64_t uses;
    double weight_sum, term_squared_l2_sum;
};

struct router_observation {
    struct expert_observation *expert;
    size_t rows[LANGUAGES], events;
    unsigned experts, top_k, domain;
    bool renormalized;
};

static uint8_t *read_calibration_domains(const char *argument, struct rows ids)
{
    check(pinned_path(argument), "apply-layer: expected COHORT_SHA256:/absolute/path to calibration domain labels");
    const int fd = open(argument + 65, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    struct stat status;
    check(fd >= 0 && !fstat(fd, &status) && S_ISREG(status.st_mode) && (uint64_t)status.st_size == ids.count,
          "apply-layer: calibration domains need one label byte per row");
    uint8_t *labels = checked_malloc(ids.count);
    FILE *file = fdopen(fd, "rb");
    check(file && fread(labels, 1, ids.count, file) == ids.count && fgetc(file) == EOF && !ferror(file) && !fclose(file),
          "apply-layer: cannot read calibration domain labels");
    for (size_t i = 0; i < ids.count; ++i)
        check(labels[i] < LANGUAGES, "apply-layer: invalid calibration domain label at row %zu", i + 1);
    struct workload_cohorts cohorts;
    workload_cohort_hash(&(struct panels){0}, ids, labels, &cohorts);
    check(!memcmp(cohorts.calibration, argument, 64), "apply-layer: calibration domain labels or ordered IDs differ from the pinned cohort");
    return labels;
}

static void observe_routed_term(void *context, unsigned expert, float weight, const float *output, size_t width)
{
    struct router_observation *observation = context;
    check(expert < observation->experts && isfinite(weight) && weight >= 0, "apply-layer: invalid observed route");
    double norm = 0;
    for (size_t i = 0; i < width; ++i) norm += (double)output[i] * output[i];
    check(isfinite(norm), "apply-layer: non-finite observed expert output");
    struct expert_observation *e = observation->expert + (size_t)observation->domain * observation->experts + expert;
    ++observation->events;
    ++e->uses;
    e->weight_sum += weight;
    e->term_squared_l2_sum += (double)weight * weight * norm;
}

static void print_router_observation(const struct router_observation *r, const char *cohort, unsigned tokens)
{
    printf(",\"router_observation\":{\"schema\":1,\"calibration_ids_sha256\":\"%.64s\","
           "\"experts\":%u,\"top_k\":%u,\"renormalized\":%s,\"domains\":{",
           cohort, r->experts, r->top_k, r->renormalized ? "true" : "false");
    for (unsigned d = 0; d < LANGUAGES; ++d) {
        const struct expert_observation *record = r->expert + (size_t)d * r->experts;
        printf("%s\"%s\":{\"rows\":%zu,\"tokens\":%zu,\"uses\":[",
               d ? "," : "", language_names[d], r->rows[d], r->rows[d] * tokens);
        for (unsigned e = 0; e < r->experts; ++e)
            printf("%s%llu", e ? "," : "", (unsigned long long)record[e].uses);
        fputs("],\"weight_sum\":[", stdout);
        for (unsigned e = 0; e < r->experts; ++e) printf("%s%.17g", e ? "," : "", record[e].weight_sum);
        fputs("],\"term_squared_l2_sum\":[", stdout);
        for (unsigned e = 0; e < r->experts; ++e) printf("%s%.17g", e ? "," : "", record[e].term_squared_l2_sum);
        fputs("]}", stdout);
    }
    fputs("}}", stdout);
}

void run_pinned_layer(const char *directory, const char *pin, const char *layer, const char *input, const char *output,
                      char *const *arguments, size_t count, struct pinned_layer_options options)
{
    struct layer_layout layout = {.packed_operands = options.packed};
    load_layout(&layout, directory, pin, layer);
    struct model *m = &layout.model;
    const bool scored_prefix = options.scored_prefix, published_ple = options.published_ple, readout = layout.readout;
    const bool calibration = options.calibrate, verified = scored_prefix || calibration;
    const bool export_teacher = options.gate_rows != NULL;
    const bool ngram = layout.application && m->composition->ngram_layer &&
                       m->composition->ngram_layer[layout.application->layer];
    check(!!options.ple_bits + !!options.ple_preview_plan + (options.ple_mixed > 0) <= 1, "apply-layer: choose one PLE preview option");
    check(!(options.ple_bits || options.ple_preview_plan || options.ple_mixed > 0) || (input && options.packed && scored_prefix &&
          !export_teacher && m->ple && m->ple->layer_count && (!ngram || published_ple)),
          "apply-layer: PLE preview requires packed search and the original bundle at each n-gram layer");
    struct packed_search search = {.preview_bits = options.ple_bits};
    if (options.ple_mixed > 0)
        snprintf(search.preview_mixed, sizeof(search.preview_mixed), "%.17g:%u:%u", options.ple_mixed,
                 options.ple_mixed_group ? options.ple_mixed_group : PLE_MIXED_GROUP_ROWS, options.ple_mixed_min);
    struct ple_codec preview = {0};
    struct ple_mixed_plan mixed_plan = {0};
    if (options.ple_preview_plan) {
        check(pinned_path(options.ple_preview_plan), "apply-layer: --ple-preview-plan requires SHA256:/absolute/path");
        memcpy(search.preview_plan_sha256, options.ple_preview_plan, 64);
        ple_codec_plan_read(&preview, options.ple_preview_plan + 65, search.preview_plan_sha256,
                            m->ple->row_bytes / sizeof(uint16_t));
    }
    struct panels panels = {0};
    struct gate_source_identity origin = {0};
    check(!published_ple || ngram, "apply-layer: the selected stage has no PLE");
    check(!options.previous_receipt || (verified && (layout.application || readout)),
          "apply-layer: --after requires a scoring or calibration stage with an incoming carry");
    check(!calibration || (!readout && !scored_prefix && (!layout.application || options.previous_receipt)),
          "apply-layer: --calibrate requires embed or a decoder layer with --after");
    const struct op *observed_moe = NULL;
    if (options.calibration_domains) {
        check(input && calibration && layout.application && !options.packed && !export_teacher &&
              calibrate_collection(m->composition, layout.application->layer, &observed_moe) != SIZE_MAX &&
              observed_moe->p.moe.score == SCORE_SOFTMAX,
              "apply-layer: calibration domains require an original softmax MoE decoder layer");
    }
    check(!calibration || !getenv("MODELC_ROPE_SCALING"),
          "apply-layer: BF16 calibration requires MODELC_ROPE_SCALING to be unset");
    if (input) {
        check((!strcmp(input, "-")) == (!layout.application && !readout),
              "apply-layer: use '-' as the carry input only for embed");
        check(!readout || scored_prefix, "apply-layer: readout requires --score and a pinned final carry");
        check(!options.packed || (scored_prefix && !export_teacher && options.packed_widths && options.packed_receipt &&
                                 options.search_receipt && (!(layout.application || readout) || options.previous_receipt)),
              "apply-layer: packed search requires --score and --search, plus --after at each stage after embed");
        if (options.packed) open_packed_search(&search, &layout, directory, pin, &options);
    }
    if (export_teacher) {
        check(input && readout && scored_prefix && options.previous_receipt,
              "apply-layer: --gate-rows requires readout --score and --after");
        check(!getenv("MODELC_ROPE_SCALING"), "gate-teacher: the original reference requires MODELC_ROPE_SCALING to be unset");
        check(!getenv("MODELC_REFERENCE_CACHE_FROM"), "gate-teacher: export requires a fresh checkpoint reference");
        check(pinned_path(options.gate_rows), "apply-layer: --gate-rows requires GATE_IDS_SHA256:/absolute/directory");
        const unsigned readout_vocabulary = m->composition->readout < m->vocab ? m->composition->readout : m->vocab;
        panels_open_gate_ids(&panels, options.gate_rows + 65, languages_served(m, options.gate_languages), readout_vocabulary);
        struct workload_cohorts cohorts;
        workload_cohort_hash(&panels, (struct rows){0}, NULL, &cohorts);
        check(!memcmp(cohorts.gate, options.gate_rows, 64), "apply-layer: gate workload cohort does not match the pre-registered gate_ids_sha256");
        check(!m->context || m->context >= PANEL_LENGTH, "gate-teacher: checkpoint context is shorter than the full gate rows");
        struct stat status;
        check(lstat(output, &status) < 0 && errno == ENOENT, "gate-teacher: %s must be a new file", output);
        origin = gate_origin(&layout, directory);
    }
    struct model fragments = {0};
    struct file_hash **proof = count ? checked_malloc(count * sizeof(*proof)) : NULL;
    for (size_t i = 0; i < count; ++i) proof[i] = bind_fragment(&layout, &fragments, arguments + 3 * i, published_ple);
    uint64_t descriptor_bytes = 0, dependency_bytes[DEPENDENCY_COUNT] = {0};
    for (size_t i = 0; i < m->tensor_count; ++i) {
        const struct tensor *t = m->tensors + i;
        descriptor_bytes += sizeof(*t) + strlen(t->name) + 1;
        const unsigned needed = layout.needed[i];
        if (!needed) continue;
        dependency_bytes[needed] += t->bytes;
        if (published_ple && needed == PLE_TABLE) continue;
        if (!input) {
            const char *owner = json_string(layout.owners, t->name, "");
            check(*owner, "apply-layer: no owner for %s", t->name);
            fwrite(owner, 1, strlen(owner) + 1, stdout);
            fwrite(t->name, 1, strlen(t->name) + 1, stdout);
            continue;
        }
        check(t->data, "apply-layer: missing fragment tensor %s from %s", t->name, json_string(layout.owners, t->name, ""));
    }
    if (input) {
        // The bound tensors point into these files. Give the reference ownership so it can release consumed pages.
        m->files = fragments.files;
        m->file_count = fragments.file_count;
        fragments.files = NULL;
        fragments.file_count = 0;
        const struct rows ids = options.packed ? search.ids : export_teacher ? gate_teacher_rows(&panels) :
                                read_layer_ids(stdin, m, scored_prefix, verified ? SIZE_MAX : 1);
        struct router_observation observation = {0};
        uint8_t *labels = NULL;
        if (observed_moe) {
            labels = read_calibration_domains(options.calibration_domains, ids);
            observation.experts = observed_moe->p.moe.experts;
            observation.top_k = observed_moe->p.moe.top_k;
            observation.renormalized = observed_moe->p.moe.renormalize;
            observation.expert = calloc((size_t)LANGUAGES * observation.experts, sizeof(*observation.expert));
            check(observation.expert, "apply-layer: cannot allocate calibration routing observations");
        }
        const unsigned tokens = (unsigned)ids.length - scored_prefix, streams = m->composition->residual.streams;
        size_t row_bytes, bytes;
        check(!__builtin_mul_overflow((size_t)tokens * m->width, (size_t)streams * sizeof(float), &row_bytes) &&
              !__builtin_mul_overflow(row_bytes, ids.count, &bytes),
              "apply-layer: carry size overflows");
        bool pinned = false;
        struct carry_reader in = {.row_bytes = row_bytes};
        if (layout.application || readout) in.file = open_carry_input(input, bytes, verified, &pinned);
        CC_SHA256_Init(&in.sha);
        char ids_sha256[65], producer[65], settings[65];
        sha256_bytes((const uint8_t *)ids.ids, ids.count * ids.length * sizeof(*ids.ids), ids_sha256);
        check(!verified || local_reference_id(producer), "apply-layer: cannot identify the reference producer");
        check(!verified || reference_settings_id(settings), "apply-layer: cannot identify the reference settings");
        if (options.previous_receipt)
            check_previous_stage(options.previous_receipt, input, (struct reference_carry_identity){
                .model = m, .rows = &ids, .manifest = pin, .producer = producer, .settings = settings, .ids = ids_sha256,
                .bytes = bytes, .next_layer = readout ? m->layers : layout.application->layer, .scored_prefix = scored_prefix,
                .packed_search = options.packed
            }, options.packed ? &search : NULL);
        FILE *out = NULL;
        struct score *scores = NULL;
        struct gate *teacher = NULL;
        struct ple_bundle_stats ple = {0};
        const struct reference original = {.model = m};
        const struct reference *source = options.packed ? &search.weights.q.values : &original;
        struct reference reference;
        CC_SHA256_CTX output_hash;
        CC_SHA256_Init(&output_hash);
        if (readout) {
            if (!options.packed) {
                reference_map(&reference, m);
                source = &reference;
            }
            if (export_teacher) {
                teacher = checked_malloc(sizeof(*teacher));
                gate_teacher_score_carry(teacher, &panels, source, ids, read_carry_row, &in);
            } else {
                check(ids.count <= SIZE_MAX / sizeof(*scores), "apply-layer: too many score rows");
                scores = checked_malloc(ids.count * sizeof(*scores));
                reference_score_bound_carry(source, ids, read_carry_row, &in, scores, NULL, NULL, NULL);
            }
        } else {
            out = open_carry_output(output);
            float *carry = checked_malloc(row_bytes);
            struct bound_text_layer *weights = layout.application ? bound_text_layer_open(source, layout.application) : NULL;
            struct ple_bundle_reader *reader = published_ple ?
                ple_bundle_reader_open(m->ple, options.ple_bundle, options.ple_receipt, options.ple_receipt_pin, pin) : NULL;
            if (reader) {
                if (options.ple_bits) ple_bundle_reader_preview(reader, options.ple_bits);
                if (preview.kind) ple_bundle_reader_preview_plan(reader, &preview);
                if (options.ple_mixed > 0)
                    ple_bundle_reader_preview_mixed_spec(reader, &mixed_plan, options.ple_mixed,
                                                         options.ple_mixed_group ? options.ple_mixed_group : PLE_MIXED_GROUP_ROWS,
                                                         options.ple_mixed_min);
                bound_text_layer_set_ple(weights, reader);
            }
            float *row = weights ? NULL : checked_malloc((size_t)tokens * m->width * sizeof(*row));
            const struct interpret_taps taps = {.routed_term = observe_routed_term, .context = &observation};
            for (size_t i = 0; i < ids.count; ++i) {
                const uint32_t *sequence = ids.ids + i * ids.length;
                if (weights) {
                    read_carry_row(&in, i, carry);
                    if (labels) {
                        observation.domain = labels[i];
                        ++observation.rows[observation.domain];
                        observation.events = 0;
                    }
                    bound_text_apply(weights, sequence, tokens, carry, labels ? &taps : NULL, false);
                    check(!labels || observation.events == (size_t)tokens * observation.top_k,
                          "apply-layer: incomplete observed route set");
                } else bound_text_embed(source, sequence, tokens, carry, row);
                check(fwrite(carry, 1, row_bytes, out) == row_bytes, "apply-layer: cannot write carry row %zu", i + 1);
                hash_bytes(&output_hash, carry, row_bytes);
            }
            if (weights) bound_text_layer_close(weights);
            ple = ple_bundle_reader_stats(reader);
            ple_bundle_reader_close(reader);
            ple_mixed_plan_free(&mixed_plan);
            free(row), free(carry);
        }
        char input_sha256[65] = {0}, output_sha256[65];
        if (in.file) {
            check(fgetc(in.file) == EOF && !ferror(in.file) && !fclose(in.file), "apply-layer: extra or unreadable carry data");
            carry_digest(&in.sha, input_sha256);
            check(!pinned || !memcmp(input, input_sha256, 64), "apply-layer: SHA-256 mismatch for carry %s", pinned ? input + 65 : input);
        }
        free((void *)ids.ids);
        uint64_t fragment_bytes = 0;
        for (size_t i = 0; i < count; ++i) {
            char hex[65];
            const char *path = arguments[3 * i + 2];
            check(sha256_file_cached(path, hex, proof[i]), "apply-layer: fragment %s changed during forward", path);
            fragment_bytes += m->files[i].size;
            file_hash_free(proof[i]);
        }
        char prefix[65] = {0};
        if (options.packed) {
            if (!readout) stage_prefix_digest(m, search.weights.q.bits, layout.application ? (size_t)layout.application->layer + 1 : 0, prefix);
            stage_file_close(&search.file);
            stage_reader_free(&search.weights);
        }
        size_t score_bytes = 0;
        if (export_teacher) {
            gate_teacher_export_source(output, teacher, &panels, source, &origin, output_sha256);
            free(teacher);
        } else {
            if (readout) {
                out = open_carry_output(output);
                score_bytes = write_scores(out, &output_hash, scores, ids.count, tokens);
                free(scores);
            }
            carry_digest(&output_hash, output_sha256);
            publish_carry(out, output);
        }
        if (readout && !options.packed) reference_close(&reference);
        if (layout.application) printf("{\"layer\":%u,", layout.application->layer);
        else printf("{\"stage\":\"%s\",", readout ? "readout" : "embed");
        printf("\"tokens\":%u,\"input_tokens\":%zu,\"scored_prefix\":%s,\"rows\":%zu,\"positions\":%zu,"
               "\"width\":%u,\"streams\":%u,\"carry_bytes\":%zu,\"carry_bytes_read\":%zu,\"carry_bytes_written\":%zu,"
               "\"ids_sha256\":\"%s\",\"manifest_sha256\":\"%s\","
               "\"carry_input_sha256\":\"%s\",\"descriptors\":%zu,\"tensor_descriptor_bytes\":%llu,"
               "\"weight_tensor_bytes\":%llu,\"ple_hash_tensor_bytes\":%llu,\"ple_table_tensor_bytes\":%llu,"
               "\"fragment_file_bytes\":%llu,\"fragment_opens\":%zu,\"fragment_sha_passes\":%zu,\"layer_opens\":%u,"
               "\"ple_rows\":%llu,\"ple_block_reads\":%llu,"
               "\"ple_payload_read_bytes\":%llu,\"ple_index_read_bytes\":%llu",
               tokens, ids.length, scored_prefix ? "true" : "false", ids.count, ids.count * tokens,
               m->width, streams, bytes, layout.application || readout ? bytes : 0, readout ? 0 : bytes,
               ids_sha256, pin, input_sha256,
               m->tensor_count, (unsigned long long)descriptor_bytes,
               (unsigned long long)dependency_bytes[LAYER_WEIGHT], (unsigned long long)dependency_bytes[PLE_HASH],
               (unsigned long long)dependency_bytes[PLE_TABLE], (unsigned long long)fragment_bytes,
               count, count, layout.application ? 1u : 0u,
               (unsigned long long)ple.rows, (unsigned long long)ple.reads, (unsigned long long)ple.payload_bytes,
               (unsigned long long)ple.index_bytes);
        printf(",\"memory_budget_bytes\":%zu", memory_budget);
        if (export_teacher)
            printf(",\"teacher_sha256\":\"%s\",\"gate_ids_sha256\":\"%.64s\",\"teacher_rows_scored_per_language\":%u",
                   output_sha256, options.gate_rows, GATE_ROWS);
        else if (readout) printf(",\"scores_sha256\":\"%s\",\"score_bytes_written\":%zu", output_sha256, score_bytes);
        else printf(",\"carry_sha256\":\"%s\"", output_sha256);
        if (calibration) fputs(",\"kind\":\"bf16-calibration\"", stdout);
        if (options.packed)
            printf(",\"kind\":\"packed-search\",\"search_manifest_sha256\":\"%s\",\"search_ids_sha256\":\"%s\","
                   "\"readout_mask_sha256\":\"%s\",\"widths_sha256\":\"%s\",\"domain_mask\":%u,"
                   "\"calibration_ids_sha256\":\"%s\",\"quant_stage_sha256\":\"%s\",\"packed_code_file_bytes\":%zu,"
                   "\"packed_code_opens\":1,\"packed_code_sha_passes\":1,\"weighting\":%u,\"prior\":%.0f",
                   search.pin, search.cohort.ids, search.cohort.readout_mask, search.weights.cohort.widths, search.domains,
                   search.weights.cohort.ids, search.file.receipt, search.file.file.size,
                   search.weights.cohort.weighting, search.weights.cohort.prior);
        if (prefix[0]) printf(",\"calibration_prefix_sha256\":\"%s\"", prefix);
        if (verified) {
            const size_t steps = options.previous_receipt ? (readout ? (size_t)m->layers + 1 : (size_t)layout.application->layer + 2)
                                                         : !layout.application && !readout;
            printf(",\"reference_id\":\"%s\",\"reference_settings_sha256\":\"%s\",\"chain_steps\":%zu", producer, settings, steps);
            if (options.previous_receipt) printf(",\"previous_receipt_sha256\":\"%.64s\"", options.previous_receipt);
        }
        if (options.ple_bits) printf(",\"ple_preview_bits\":%u", options.ple_bits);
        if (search.preview_plan_sha256[0]) printf(",\"ple_preview_plan_sha256\":\"%s\"", search.preview_plan_sha256);
        if (search.preview_mixed[0]) printf(",\"ple_preview_mixed\":\"%s\"", search.preview_mixed);
        if (published_ple) printf(",\"ple_receipt_sha256\":\"%s\"", options.ple_receipt_pin);
        if (labels) print_router_observation(&observation, options.calibration_domains, tokens);
        free(observation.expert), free(labels);
        puts("}");
    }
    check(!ferror(stdout) && !fflush(stdout), "apply-layer: cannot write result");
    panels_close(&panels);
    free((void *)origin.checkpoint);
    free(proof), free(layout.needed);
    model_close(&fragments), model_close(m);
    json_free(layout.index), json_free(layout.manifest);
}

void run_quantize_layer(const char *directory, const char *pin, const char *layer, const char *plan, const char *previous,
                        const char *output, char *const *arguments, size_t count, struct pinned_layer_options options)
{
    struct layer_layout layout = {0};
    const bool head = !strcmp(layer, "head");
    load_layout(&layout, directory, pin, head ? "readout" : layer);
    check(!layout.readout || head, "quantize-layer: use head for the calibrated readout");
    struct model *m = &layout.model;
    const struct application *a = layout.application;
    const bool published_ple = options.published_ple;
    check(!published_ple || (a && m->composition->ngram_layer && m->composition->ngram_layer[a->layer]),
          "quantize-layer: the selected stage has no PLE");
    struct model fragments = {0};
    struct file_hash **proofs = checked_malloc(count * sizeof(*proofs));
    for (size_t i = 0; i < count; ++i) proofs[i] = bind_fragment(&layout, &fragments, arguments + 3 * i, published_ple);
    for (size_t i = 0; i < m->tensor_count; ++i)
        if (layout.needed[i] && !(published_ple && layout.needed[i] == PLE_TABLE))
            check(m->tensors[i].data, "quantize-layer: missing fragment tensor %s", m->tensors[i].name);
    const struct rows ids = read_layer_ids(stdin, m, false, SIZE_MAX);
    struct ple_bundle_reader *ple = published_ple ?
        ple_bundle_reader_open(m->ple, options.ple_bundle, options.ple_receipt, options.ple_receipt_pin, pin) : NULL;
    m->files = fragments.files, m->file_count = fragments.file_count;
    fragments.files = NULL, fragments.file_count = 0;
    const struct layer_stage_request request = {m, a, ids, pin, plan, previous, output, ple,
                                               options.ple_receipt_pin, proofs, arguments, count, head};
    write_layer_stage(&request);
    for (size_t i = 0; i < count; ++i) file_hash_free(proofs[i]);
    free(proofs), free(layout.needed), free((void *)ids.ids);
    ple_bundle_reader_close(ple);
    model_close(&fragments), model_close(m);
    json_free(layout.index), json_free(layout.manifest);
}

void run_lower_stages(const char *directory, const char *pin, const char *widths, const char *output,
                      char *const *arguments, size_t count, struct pinned_layer_options options)
{
    struct layer_layout layout = {0};
    load_layout(&layout, directory, pin, NULL);
    struct model *m = &layout.model;
    check(!options.published_ple || m->ple, "lower-stages: source has no PLE bundle");
    struct model fragments = {0};
    struct file_hash **proofs = count ? checked_malloc(count * sizeof(*proofs)) : NULL;
    if (output) m->tokenizer_source = verified_layout_codec(&layout, directory);
    for (size_t i = 0; i < count; ++i) proofs[i] = bind_fragment(&layout, &fragments, arguments + 3 * i, options.published_ple);
    for (size_t i = 0; i < m->tensor_count; ++i) {
        const unsigned needed = layout.needed[i];
        if (!needed || (options.published_ple && needed == PLE_TABLE)) continue;
        const struct tensor *t = m->tensors + i;
        if (output) check(t->data, "lower-stages: missing original operand %s", t->name);
        else {
            const char *owner = json_string(layout.owners, t->name, "");
            check(*owner && fwrite(owner, 1, strlen(owner) + 1, stdout) == strlen(owner) + 1 &&
                  fwrite(t->name, 1, strlen(t->name) + 1, stdout) == strlen(t->name) + 1,
                  "lower-stages: cannot report dependency");
        }
    }
    if (output) {
        m->files = fragments.files, m->file_count = fragments.file_count;
        fragments.files = NULL, fragments.file_count = 0;
        write_staged_lower(&(struct staged_lower_request){m, pin, widths, output, &options, proofs, arguments, count});
    }
    check(!ferror(stdout) && !fflush(stdout), "lower-stages: cannot write result");
    for (size_t i = 0; i < count; ++i) file_hash_free(proofs[i]);
    free(proofs), free(layout.needed);
    model_close(&fragments), model_close(m);
    json_free(layout.index), json_free(layout.manifest);
}

void run_staged_width_plan(const char *directory, const char *pin, unsigned width)
{
    check(width >= 2 && width <= 4, "lower-stages: uniform affine width must be 2, 3 or 4");
    struct layer_layout layout = {0};
    load_layout(&layout, directory, pin, NULL);
    struct model *m = &layout.model;
    const size_t count = widths_count(m);
    unsigned *widths = checked_malloc(count * sizeof(*widths));
    for (size_t i = 0; i < count; ++i) widths[i] = width;
    fprintf(stdout, "{\"selection\":\"fixed_uniform\",\"source_manifest_sha256\":\"%s\",", pin);
    widths_json(stdout, m, widths, NULL);
    puts("}");
    check(!ferror(stdout) && !fflush(stdout), "lower-stages: cannot write uniform plan");
    free(widths), free(layout.needed);
    model_close(m);
    json_free(layout.index), json_free(layout.manifest);
}

static bool matching_stage_widths(const struct model *m, unsigned *const widths[2], size_t stage)
{
    char old_digest[65], new_digest[65];
    stage_prefix_digest(m, widths[0], stage, old_digest);
    stage_prefix_digest(m, widths[1], stage, new_digest);
    return !strcmp(old_digest, new_digest);
}

void run_staged_reuse_plan(const char *directory, const char *pin, const char *old_plan, const char *new_plan)
{
    struct layer_layout layout = {0};
    load_layout(&layout, directory, pin, NULL);
    struct model *m = &layout.model;
    const char *plans[] = {old_plan, new_plan};
    char pins[2][65];
    unsigned *widths[2];
    for (unsigned i = 0; i < 2; ++i) {
        const char *path = stage_pin_path(plans[i], pins[i]);
        struct json *record = read_pinned_json(path, pins[i], NULL);
        widths[i] = parse_widths(m, record, path);
        json_free(record);
    }

    const bool embed = matching_stage_widths(m, widths, 0);
    size_t reusable = 0, end = embed ? (size_t)m->layers : 0;
    // Once a packed input changes, every decoder carry after it inherits the change.
    while (reusable < end) {
        const size_t middle = reusable + (end - reusable + 1) / 2;
        if (matching_stage_widths(m, widths, middle)) reusable = middle;
        else end = middle - 1;
    }
    const bool head = matching_stage_widths(m, widths, (size_t)m->layers + 1);
    printf("{\"format\":\"c2si-stage-reuse-plan-v1\",\"manifest_sha256\":\"%s\","
           "\"old_widths_sha256\":\"%s\",\"new_widths_sha256\":\"%s\",\"layers\":%u,"
           "\"reuse_embedding\":%s,\"reuse_decoder_prefix_layers\":%zu,\"first_layer_to_refit\":",
           pin, pins[0], pins[1], (unsigned)m->layers, embed ? "true" : "false", reusable);
    if (reusable == (size_t)m->layers) fputs("null", stdout);
    else printf("%zu", reusable);
    printf(",\"reuse_head\":%s}\n", head ? "true" : "false");
    check(!ferror(stdout) && !fflush(stdout), "lower-stages: cannot write reuse plan");
    free(widths[0]), free(widths[1]), free(layout.needed);
    model_close(m);
    json_free(layout.index), json_free(layout.manifest);
}

static void bind_qsa_upgrade(struct layer_layout *layout, const char *manifest, const char *weights, char pin[65])
{
    const char *receipt = stage_pin_path(weights, pin);
    struct json *r = read_pinned_json(receipt, pin, NULL);
    const struct json *listed = json_get(r, "tensors"), *files = json_get(r, "fragments");
    struct model *m = &layout->model;
    const struct composition *c = m->composition;
    check(c->indexed_attention && !strcmp(manifest, json_string(r, "layout_manifest_sha256", "")) &&
          listed && listed->type == JSON_OBJECT && files && files->type == JSON_OBJECT,
          "link-staged: QSA weights do not match an indexed composition and its pinned layout");

    bool *needed = calloc(m->tensor_count, sizeof(*needed));
    check(needed, "out of memory");
    size_t count = 0, loaded = 0;
    for (unsigned a = 0; a < c->run_count; ++a) {
        const struct application *visit = c->run + a;
        const struct block *block = c->blocks + visit->block;
        for (unsigned i = 0; i < block->count; ++i) {
            const struct op *o = block->ops + i;
            if (o->tech != TECH_ATTENTION || !o->p.attention.index_heads) continue;
            for (enum slot s = SLOT_QSA_QK; s <= SLOT_QSA_K_NORM; ++s) {
                const size_t at = (size_t)(op_binding(c, o, visit->layer, s)->tensor - m->tensors);
                count += !needed[at];
                needed[at] = true;
            }
        }
    }
    check(count && listed->count == count && files->count && files->count <= count,
          "link-staged: QSA weights must describe exactly the source index tensors");

    for (size_t n = 0; n < files->count; ++n) {
        const char *owner = files->items[n].key;
        const struct json *file = files->items + n, *source = json_get(layout->shards, owner);
        const char *source_sha = json_string(file, "source_sha256", ""), *header_sha = json_string(file, "header_sha256", "");
        check(*owner && !strchr(owner, '/') && strcmp(owner, ".") && strcmp(owner, "..") &&
              source && strlen(source_sha) == 64 && strlen(header_sha) == 64 &&
              !strcmp(source_sha, json_string(source, "source_sha256", "")) &&
              !strcmp(header_sha, json_string(source, "header_sha256", "")),
              "link-staged: QSA fragment has no pinned source shard %s", owner);
        char *path = path_sibling(receipt, owner);
        struct model fragment = {0};
        struct file_hash *proof = read_pinned_tensor_file(&fragment, path, json_string(file, "fragment_sha256", ""));
        check(fragment.tensor_count > 0, "link-staged: empty QSA fragment %s", owner);
        for (size_t i = 0; i < fragment.tensor_count; ++i) {
            const struct tensor *actual = fragment.tensors + i, *expected = model_tensor(m, actual->name);
            const struct json *extent = json_get(listed, actual->name);
            check(expected && expected->rank == actual->rank && expected->dtype == actual->dtype &&
                  expected->bytes == actual->bytes && !memcmp(expected->shape, actual->shape, sizeof(actual->shape)) &&
                  !strcmp(owner, json_string(layout->owners, actual->name, "")) &&
                  !strcmp(owner, json_string(extent, "shard", "")) &&
                  json_number(extent, "size", -1) == (double)actual->bytes,
                  "link-staged: QSA fragment differs from the original tensor %s", actual->name);
            const size_t at = (size_t)(expected - m->tensors);
            check(needed[at] && !expected->data &&
                  json_number(extent, "offset", -1) == (double)layout->offsets[at],
                  "link-staged: extra, duplicate or wrong QSA extent %s", actual->name);
            uint8_t *copy = checked_malloc(actual->bytes);
            memcpy(copy, actual->data, actual->bytes);
            char digest[65];
            sha256_bytes(copy, actual->bytes, digest);
            check(!strcmp(digest, json_string(extent, "sha256", "")),
                  "link-staged: QSA extent digest differs for %s", actual->name);
            m->tensors[at].data = copy;
            ++loaded;
        }
        char digest[65];
        check(sha256_file_cached(path, digest, proof), "link-staged: QSA fragment changed during verification");
        model_close(&fragment), file_hash_free(proof), free(path);
    }
    check(loaded == count, "link-staged: missing QSA extents");
    free(needed), json_free(r);
}

void run_link_stages(const char *directory, const char *pin, const char *lower, const char *output,
                     const char *cpu, unsigned domains, const char *qsa_weights, const char *dflash, bool mixed_hyper, unsigned compact,
                     const char *draft_routes, const char *expert_order)
{
    struct layer_layout layout = {.keep_offsets = qsa_weights != NULL};
    load_layout(&layout, directory, pin, NULL);
    struct model *m = &layout.model;
    m->tokenizer_source = verified_layout_codec(&layout, directory);
    struct gate_source_identity origin = layout_origin(&layout);
    const char *generation = json_string(layout.manifest, "generation_config_sha256", NULL);
    domains = languages_served(m, domains);
    char weights_sha[65];
    if (qsa_weights) bind_qsa_upgrade(&layout, pin, qsa_weights, weights_sha);
    link_staged_package(&(struct staged_link_request){m, &origin, pin, generation, lower, output, cpu,
                                                      domains, qsa_weights ? weights_sha : NULL, dflash, mixed_hyper, compact, draft_routes, expert_order});
    if (qsa_weights)
        for (size_t i = 0; i < m->tensor_count; ++i) free((void *)m->tensors[i].data);
    free(layout.offsets);
    free((void *)origin.checkpoint);
    free(layout.needed);
    model_close(m);
    json_free(layout.index), json_free(layout.manifest);
}
