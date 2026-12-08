#pragma once

#include "../common/util.h"
#include "sequential.h"

struct json;
struct stage_file {
    char receipt[65], previous[65], *path;
    struct file_hash *proof;
    struct mapped file;
};

struct stage_cohort {
    char widths[65], producer[65], settings[65], ids[65];
    size_t rows, tokens, carry_bytes;
    unsigned weighting;
    double prior;
};

struct stage_reader {
    const char *manifest;
    struct quantized_model q;
    struct mapped *source;
    struct stage_cohort cohort;
};

const char *stage_pin_path(const char *text, char sha[65]);
bool stage_json_matches(const struct json *record, const char *field, const char *expected);
const char *stage_digest(const struct json *record, const char *name);
size_t stage_size(const struct json *record, const char *name);
// Hash parsed widths for embedding (next == 0) and all preceding decoder layers.
// The standalone head (next == model->layers + 1) uses only its own width.
// Callers verify the source, fitted state, and workload receipts separately.
void stage_prefix_digest(const struct model *model, const unsigned *widths, size_t next, char hex[65]);
bool stage_plan_matches(const struct json *record, const char *widths_sha, const char *prefix_sha);
void stage_file_open(struct stage_file *stage, const char *path, const char *digest, size_t bytes);
// Recheck the file and path before releasing the map and publishing a derivative.
void stage_file_close(struct stage_file *stage);
// A reader can load one stage for reference replay, or the whole ordered composition for lowering.
void stage_reader_init(struct stage_reader *reader, const struct model *model, const char *manifest, const char *widths_pin);
void stage_reader_open(struct stage_reader *reader, struct stage_file *file, size_t next, const char *pin, const char *ple_pin);
void stage_reader_free(struct stage_reader *reader);
