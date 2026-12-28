// C2Si compiles a model into a standalone macOS arm64 executable. See docs/spec.md for the stages.
#include <mach-o/dyld.h>
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "analysis/sensitivity.h"
#include "compile.h"
#include "common/json.h"
#include "common/util.h"
#include "emit/draft_pack.h"
#include "emit/link.h"
#include "eval/eval.h"
#include "eval/mtp_accept.h"
#include "lower/lower.h"
#include "frontend/corpus.h"
#include "frontend/hybrid.h"
#include "frontend/ple.h"
#include "frontend/recipes.h"
#include "frontend/safetensors.h"
#include "frontend/tokenizer.h"
#include "quant/block.h"
#include "quant/sequential.h"
#include "ir/model.h"
#include "../runtime/tech/ngram_sidecar.h"
#include "reference/reference.h"
#include "reference/bound_text.h"
#include "reference/layer_source.h"
#include "target/target.h"

static int usage(bool help)
{
    fputs("Checkpoint to Silicon (C2Si)\n\n"
          "usage: c2si compile MODEL_DIR -o OUTPUT [--reduction PCT | --budget BYTES] [--quality PCT] [--corpora DIR]\n"
          "                     [--bits BITS.json] [--target host|m2|m3|m4|PROFILE.json] [--report FILE]\n"
          "                     [--sensitivity FILE] [--prefer speed|eco] [--stop PCT] [--languages en,it] [--focus en|it]\n"
          "                     [--reconstruct on|off] [--memory GIB] [--cache DIR] [--keep-build DIR] [--loop-passes N]\n"
          "                     [--verification full|sample|search]\n"
          "                     [--domain-alloc on|off]\n"
          "       Hybrid text input creates a new package directory with automatic allocation and a full gate.\n"
          "       c2si compile MODEL_DIR -o OUTPUT --weights source|q8|q4|mixed [--standalone] [--expert-rms FRACTION]  (experimental mapped text, no quality gate)\n"
          "       c2si gate-mapped MODEL_DIR SOURCE_BINARY CANDIDATE_BINARY [--corpora DIR | --gate-rows DIR]\n"
          "       c2si inspect MODEL_DIR [--loop-passes N | --metadata-only | --expert-rms FRACTION]\n"
          "       c2si extract-shard MODEL_INDEX SHARD SHA256 OUTPUT TENSOR...\n"
          "       c2si extract-shard --batch MODEL_INDEX SHARD SHA256 GROUPS.json\n"
          "       c2si quantize-layer LAYOUT MANIFEST_SHA256 LAYER|embed|head --bits SHA256:/PLAN PREVIOUS|- OUTPUT\n"
          "                           [--memory GIB] [--ple-bundle SHA256 RECEIPT BUNDLE] [SHARD SHA256 FRAGMENT]... < IDS\n"
          "       c2si export-ple MODEL_LAYOUT MANIFEST_SHA256 --deps\n"
          "       c2si export-ple MODEL_LAYOUT MANIFEST_SHA256 SHARD_DIR BUNDLE [--resume STATE_DIR CHECKPOINT_SHA256|-] < SHARDS\n"
          "       c2si apply-layer MODEL_LAYOUT MANIFEST_SHA256 LAYER|embed|readout --deps [--packed] [--ple-bundle]\n"
          "       c2si lower-stages LAYOUT MANIFEST_SHA256 --deps [--ple-bundle]\n"
          "       c2si lower-stages LAYOUT MANIFEST_SHA256 --plan-uniform 2|3|4\n"
          "       c2si lower-stages LAYOUT MANIFEST_SHA256 --plan-reuse SHA256:/OLD_PLAN SHA256:/NEW_PLAN\n"
          "       c2si lower-stages LAYOUT MANIFEST_SHA256 --bits SHA256:/PLAN OUTPUT\n"
          "                         [--ple-bundle SHA256 RECEIPT BUNDLE [--ple-bits 4|6|8|mixed:BITS[:GROUP_ROWS[:MINWIDTH]] [--ple-ids SHA256:/IDS]]]\n"
          "                         [SHARD SHA256 FRAGMENT]... < RECEIPTS\n"
          "       c2si apply-layer MODEL_LAYOUT MANIFEST_SHA256 LAYER|embed|readout [--memory GIB] [--score|--calibrate] CARRY_IN OUTPUT\n"
          "                       [--after SHA256:/RECEIPT] [--calibration-domains COHORT_SHA256:/LABELS]\n"
          "                       [--ple-bundle SHA256 RECEIPT BUNDLE] [SHARD SHA256 FRAGMENT]... < IDS\n"
          "       c2si apply-layer MODEL_LAYOUT MANIFEST_SHA256 readout [--memory GIB] --score PIN_CARRY TEACHER_OUT\n"
          "                       --after SHA256:/RECEIPT --gate-rows GATE_IDS_SHA256:/DIR [--languages ...] [SHARD SHA256 FRAGMENT]...\n"
          "       c2si apply-layer LAYOUT MANIFEST_SHA256 LAYER|embed|readout [--memory GIB] --score CARRY_IN OUTPUT\n"
          "                       [--after SHA256:/RECEIPT] --packed SHA256:/PLAN SHA256:/CODE_RECEIPT --search SHA256:/SEARCH\n"
          "                       [--ple-preview-bits 4|6|8 | --ple-preview-mixed BITS[:GROUP_ROWS[:MINWIDTH]] | --ple-preview-plan SHA256:/PLE_PLAN]\n"
          "                       [--ple-bundle SHA256 RECEIPT BUNDLE] [SHARD SHA256 FRAGMENT]... < IDS\n"
          "       c2si tokenize TOKENIZER_DIR_OR_JSON [--ordinary] [FILE]\n"
          "       c2si tokenize TOKENIZER_DIR_OR_JSON --segments FILE|-\n"
          "       c2si score MODEL_DIR < IDS\n"
          "       c2si hidden MODEL_DIR FILE < IDS\n"
          "       c2si draft-pack MODEL_DIR OUTPUT [4|8]\n"
          "       c2si mtp-accept MODEL_DIR [VARIANT[,VARIANT]...] < 'LABEL PROMPT COUNT ID...' rows\n"
          "       c2si route MODEL_DIR [--corpora DIR] [--tokens N] [--split train|valid|test] [--trace FILE [--trace-ids ROWS]]\n"
          "       c2si bits MODEL_DIR [--reduction PCT | --budget BYTES] [--corpora DIR] [--sensitivity FILE] [--loop-passes N]\n"
          "                  [--domain-alloc on|off|candidates] [--projection-candidates on|off] [--require-pooled on|off] [--memory GIB]\n"
          "       c2si quantize MODEL_DIR BITS.json [--corpora DIR] [--reconstruct on|off] [--memory GIB] [--cache DIR] [--loop-passes N]\n"
          "       c2si lower MODEL_DIR BITS.json -o DIRECTORY [--corpora DIR] [--languages en,it] [--reconstruct on|off]\n"
          "                    [--memory GIB] [--cache DIR] [--cache-only on|off] [--loop-passes N]\n"
          "       c2si gate MODEL_DIR BINARY [--corpora DIR | --gate-rows DIR] [--languages ...] [--quality PCT] [--focus DOMAIN] [--memory GIB]\n"
          "       c2si gate --teacher SHA256:/PATH BINARY --candidate-report SHA256:/PATH [--quality PCT] [--focus DOMAIN] [--memory GIB]\n"
          "       c2si gate-teacher MODEL_DIR OUT [--corpora DIR | --gate-rows DIR] [--languages ...] [--memory GIB]\n"
          "       c2si link-staged MODEL_LAYOUT MANIFEST_SHA256 LOWER_SHA256:/RECEIPT OUTPUT [--target PROFILE] [--languages LANGS]\n"
          "                        [--qsa-context N --qsa-weights SHA256:/RECEIPT] [--dflash SHA256:/model.safetensors] [--hyper mixed]\n"
          "                        [--dflash-format q4|q3|ternary|mixed] [--draft-routes SHA256:/FILE] [--expert-order SHA256:/FILE]\n"
          "       c2si link SCHEDULE.h WEIGHTS.bin OUTPUT [--target host|m2|m3|m4|PROFILE.json]\n"
          "       c2si probe [-o PROFILE.json] [--ssd DIR|off]\n"
          "       c2si --help\n\n"
          "compile: the whole pipeline. Measures how much each matrix suffers at 3-6 bits, picks the widths under the\n"
          "budget (default: the smallest whose perplexity passes the gate; --reduction 70 targets a 70% reduction from FP16), quantizes (Hadamard + sequential GPTQ), checks perplexity on the\n"
          "test panels (default --quality 5 percent per language), lowers, links OUTPUT and checks it against the\n"
          "model it came from. Writes the report (OUTPUT.json, or --report) and copies the tokenizer files next to OUTPUT;\n"
          "exits 2 on gate failure. OUTPUT is kept if it agrees with the C model. --bits uses an earlier width plan instead of\n"
          "measuring them (~20 minutes for a 0.5B). --sensitivity FILE keeps the measured table in FILE and reads it back\n"
          "on the next compile (or bits) of the same checkpoint and rows, skipping the measurement. --target host\n"
          "(default) probes this Mac and measures the runtime's thresholds and the speed and energy with the linked\n"
          "binary; another target is compiled with its profile only. --prefer: which prefill unit the binary's auto mode\n"
          "takes by prompt length, the fastest or the one with the least energy (default eco; MODEL_PREFER at run time).\n"
          "--stop: the size search skips an attempt that would shrink the smallest passing matrices by less than PCT\n"
          "percent (default 1.5, about the gate's build-to-build spread; 0 searches all attempts).\n"
          "--languages: selects the readout vocabulary and gate panels. Special tokens, chat template tokens, bytes,\n"
          "digits and punctuation stay. MoE builds also keep the code, math and reasoning corpora and gate panels. --focus: the\n"
          "language whose quality matters most; the other kept languages may lose twice the --quality limit.\n"
          "MODELC_MOE_CALIBRATION_BOOST=code:2 doubles the code train rows for MoE calibration and width allocation.\n"
          "It accepts en, it, code, math or reasoning with a positive integer multiplier and leaves the gate limits and panels unchanged.\n"
          "--domain-alloc on: minimize the worst training-domain error estimate at the same MoE budget.\n"
          "  Uses domain-local measurements when available, or pooled errors scaled by routing exposure.\n"
          "bits --domain-alloc candidates: emit distinct pooled and domain width plans under one budget, sharing sensitivity.\n"
          "--projection-candidates on also proposes equal-extent plans from measured domain sensitivity for search testing.\n"
          "With a matching pooled table, it can recover missing domain samples without repeating the held-out probes.\n"
          "--require-pooled on: with projection candidates and --sensitivity, stop before a cold sensitivity pass.\n"
          "The report shows the proxy by domain. The gate continues to measure held-out perplexity. Default off.\n"
          "--reconstruct: after GPTQ, refit each block's headers and norm gains to the FP32 block's output (default off).\n"
          "--memory: the RAM the compile may hold (GiB of footprint; compile, quantize, lower). More RAM buys time: experts,\n"
          "matrices and row blocks are quantized side by side, each still one at a time inside, so the output is the same\n"
          "byte for byte. Default: no budget, one at a time (the streaming peak).\n"
          "--cache: keep each calibrated layer (its codes and the calibration state after it) in DIR under a key of what\n"
          "it depends on; a later compile reuses every layer before the first one whose widths or inputs changed, byte\n"
          "for byte (compile, quantize, lower; not with --reconstruct on).\n"
          "--qsa-context N (compile, lower, link-staged): opt in to CPU indexed attention on a supported checkpoint. "
          "The staged reference tools use the same setting as MODELC_QSA_CONTEXT.\n"
          "lower --cache-only on: require every calibration record (and router refit inputs if enabled) in the cache.\n"
          "Stops on a miss before calibrating or lowering. Use --cache DIR. Default off.\n"
          "--keep-build: keep the chosen schedule.h, forward.h and weights.bin (plus weights.bin.experts for MoE)\n"
          "in a new DIR, for c2si link DIR/schedule.h DIR/weights.bin OUTPUT.\n"
          "MODELC_TMPDIR: keep compiler scratch in an existing directory while Apple tools inherit TMPDIR.\n"
          "MODELC_METAL: absolute path to the installed Metal compiler when xcrun cannot locate it.\n"
          "--verification: full (default) runs the full native gate. sample checks native/C agreement and scores the\n"
          "first gate row per language in prefill and decode. Its report leaves the full gate deferred. In sample mode\n"
          "an observational threshold miss is recorded in the report, and native/C disagreement exits 2.\n"
          "search checks native/C agreement and records host performance on search inputs, leaving gate rows unscored.\n"
          "--loop-passes: try 2, 3 or 4 passes on a composition with a shared learned loop transition. Width allocation,\n"
          "quality baselines and router targets use the checkpoint's original pass count.\n"
          "inspect: read a Hugging Face model directory (config.json + safetensors), tag every tensor, check shapes, print\n"
          "the model as a composition of technologies (blocks of ops, the layer applications, the matrices).\n"
          "  --metadata-only validates safetensors headers and any shard index without loading tensor data or a recipe.\n"
          "tokenize: UTF-8 text (FILE or stdin) to \"COUNT ID ID ...\", the input format of compiled binaries.\n"
          "  --ordinary passes the entire input through the ordinary BPE rules without recognizing added tokens.\n"
          "  --segments reads a JSON array with text strings and explicit control booleans. Each segment is encoded separately.\n"
          "score: FP32 reference NLL of token sequences (\"COUNT ID ...\", repeated) as \"SCORE NLL TOKENS HITS\",\n"
          "the same line compiled binaries print for `score`.\n"
          "hidden: FP32 reference of one sequence into FILE as raw float32: the residual stream after each layer\n"
          "(layers x COUNT x width), after the final norm (COUNT x width), then the logits (COUNT x vocab).\n"
          "  For hyper streams, layer rows have streams x width values and the final rows are the merged streams.\n"
          "route: MoE routing profile, JSON on stdout: per language and layer, how often each expert is chosen over the\n"
          "first N tokens (default 4096) of a corpus split (default train), and the share of routing events of the best\n"
          "1, 2, 4, ... experts. --trace: every token's choices as bytes (rows x layers x 512 x experts per token).\n"
          "route --trace-ids: write the exact routed sequences to a new file, one native COUNT ID ... row per line.\n"
          "bits: the sensitivity table and the widths (compile's first stages); JSON on stdout.\n"
          "A plan with expert_projection_version 1 can specify {\"gate\":3,\"up\":3,\"down\":4} per expert in a\n"
          "supported stacked or split expert collection. Gate and up share a width. Mixed experts use NEON.\n"
          "On such models `bits` also chooses mixed experts itself from measured pair errors, and lists them in\n"
          "\"projection_choices\"; MODELC_MOE_PROJECTION=0 turns that off.\n"
          "quantize: sequential GPTQ with the widths of a `bits` result and perplexity on the test panels; JSON on stdout.\n"
          "probe: measure this Mac (CPU features, SME and NEON peaks, memory bandwidth, GPU cores): its target profile,\n"
          "for compile --target on another machine. Then the SSD, for expert streaming (pread, mapped faults, small\n"
          "parallel reads; ~10 s) on a 2 GiB temporary file in --ssd DIR (default $TMPDIR); --ssd off skips it.\n"
          "gate: compile's gate on a linked binary (MoE: every panel language), gate JSON on stdout.\n"
          "lower: quantize with the widths of a `bits` result and write DIRECTORY/schedule.h and weights.bin for link.\n"
          "link: build an executable from a lowered schedule and its weight payload (emit stage).\n"
          "Corpora default to data/corpora. build/modelc remains a compatibility command.\n", help ? stdout : stderr);
    return help ? 0 : 2;
}

static void print_token_ids(const uint32_t *ids, size_t count)
{
    printf("%zu", count);
    for (size_t i = 0; i < count; ++i) printf(" %u", ids[i]);
    putchar('\n');
}

static void extract_shard_groups(const char *index, const char *shard, const char *pin,
                                 struct shard_output *groups, size_t count)
{
    extract_checkpoint_groups(index, shard, pin, groups, count);
    for (size_t i = 0; i < count; ++i)
        printf("{\"source_sha256\":\"%s\",\"fragment_sha256\":\"%s\",\"fragment_bytes\":%llu}\n",
               pin, groups[i].sha256, (unsigned long long)groups[i].bytes);
    check(!ferror(stdout) && !fflush(stdout), "extract-shard: cannot write receipt");
}

static void extract_shard_batch(const char *index, const char *shard, const char *pin, const char *file)
{
    size_t bytes;
    char *text = read_text(file, &bytes);
    const char *error = NULL;
    check(!memchr(text, '\0', bytes), "extract-shard: NUL inside group manifest");
    struct json *root = json_parse(text, &error);
    check(root && root->type == JSON_ARRAY && root->count, "extract-shard: expected a nonempty array of groups");
    struct shard_output *groups = calloc(root->count, sizeof(*groups));
    check(groups, "out of memory");
    for (size_t g = 0; g < root->count; ++g) {
        const struct json *entry = root->items + g, *output = json_get(entry, "output"), *names = json_get(entry, "tensors");
        check(entry->count == 2 && output && output->type == JSON_STRING && output->count == strlen(output->string)
              && names && names->type == JSON_ARRAY && names->count, "extract-shard: invalid output group %zu", g);
        char **tensors = calloc(names->count, sizeof(*tensors));
        check(tensors, "out of memory");
        for (size_t i = 0; i < names->count; ++i) {
            const struct json *name = names->items + i;
            check(name->type == JSON_STRING && name->count && strlen(name->string) == name->count,
                  "extract-shard: invalid tensor name in group %zu", g);
            tensors[i] = name->string;
        }
        groups[g] = (struct shard_output){.path = output->string, .names = tensors, .count = names->count};
    }
    extract_shard_groups(index, shard, pin, groups, root->count);
    for (size_t g = 0; g < root->count; ++g) free((void *)groups[g].names);
    free(groups), json_free(root), free(text);
}

static char *tokenizer_input(const char *file, size_t *length)
{
    if (file) return read_text(file, length);
    size_t capacity = 1 << 16;
    char *text = checked_malloc(capacity + 1);
    *length = 0;
    for (size_t got; (got = fread(text + *length, 1, capacity - *length, stdin)) > 0;) {
        *length += got;
        if (*length != capacity) continue;
        check(capacity <= (SIZE_MAX - 1) / 2, "tokenize: input is too large");
        capacity *= 2;
        text = checked_realloc(text, capacity + 1);
    }
    check(!ferror(stdin), "tokenize: cannot read stdin");
    text[*length] = '\0';
    return text;
}

static void tokenize(const char *tokenizer, const char *file, bool allow_added)
{
    size_t length;
    char *text = tokenizer_input(file, &length);
    struct tokenizer *t = tokenizer_open_path(tokenizer);
    uint32_t *ids;
    const struct tokenizer_segment segment = {text, length, allow_added};
    size_t count = tokenizer_encode_segments(t, &segment, 1, &ids);
    print_token_ids(ids, count);
    free(ids);
    free(text);
    tokenizer_close(t);
}

static void tokenize_segments_file(const char *tokenizer, const char *file)
{
    size_t length;
    char *text = tokenizer_input(!strcmp(file, "-") ? NULL : file, &length);
    check(!memchr(text, '\0', length), "tokenize: NUL inside segment JSON");
    const char *error = NULL;
    struct json *root = json_parse(text, &error);
    check(root && root->type == JSON_ARRAY, "%s: expected a segment array (%s)", file, error ? error : "wrong JSON type");
    check(root->count <= SIZE_MAX / sizeof(struct tokenizer_segment), "%s: too many segments", file);
    struct tokenizer_segment *segments = checked_malloc(root->count * sizeof(*segments));
    for (size_t i = 0; i < root->count; ++i) {
        const struct json *entry = root->items + i;
        const struct json *part = json_get(entry, "text"), *control = json_get(entry, "control");
        check(entry->count == 2 && part && part->type == JSON_STRING && control && control->type == JSON_BOOL,
              "%s: segment %zu needs a text string and a control boolean", file, i);
        segments[i] = (struct tokenizer_segment){part->string, part->count, control->boolean};
    }
    struct tokenizer *t = tokenizer_open_path(tokenizer);
    uint32_t *ids;
    const size_t count = tokenizer_encode_segments(t, segments, root->count, &ids);
    print_token_ids(ids, count);
    tokenizer_close(t);
    free(ids), free(segments), free(text);
    json_free(root);
}

static void score(const char *directory)
{
    struct model m;
    model_open(&m, directory);
    struct reference r;
    reference_map(&r, &m);
    // All rows first; each run of rows of one length is scored together, layer-major (each layer widened once).
    struct score total = {0, 0, 0, 0};
    unsigned count;
    size_t rows = 0, used = 0, *start = NULL;
    uint32_t *ids = NULL;
    while (scanf("%u", &count) == 1) {
        ids = checked_realloc(ids, (used + count + 1) * sizeof(*ids));
        start = checked_realloc(start, (rows + 2) * sizeof(*start));
        for (unsigned i = 0; i < count; ++i) check(scanf("%u", ids + used + i) == 1, "score: expected %u ids", count);
        start[rows++] = used, used += count, start[rows] = used;
    }
    struct score *scores = checked_malloc((rows ? rows : 1) * sizeof(*scores));
    for (size_t k = 0, run; k < rows; k += run) {
        const size_t length = start[k + 1] - start[k];
        for (run = 1; k + run < rows && start[k + run + 1] - start[k + run] == length; ++run) {}
        if (length >= 2) reference_score_rows(&r, ids + start[k], run, length, scores, NULL, NULL);
        for (size_t j = 0; length >= 2 && j < run; ++j)
            total.nll += scores[j].nll, total.tokens += scores[j].tokens, total.hits += scores[j].hits;
    }
    free(ids), free(start), free(scores);
    check(total.tokens, "score: no tokens to score");
    printf("SCORE %.12f %zu %zu\n", total.nll / total.tokens, total.tokens, total.hits);
    reference_close(&r);
    model_close(&m);
}

static void hidden(const char *directory, const char *file)
{
    struct model m;
    model_open(&m, directory);
    model_cut(&m);
    struct reference r;
    reference_open(&r, &m);
    unsigned T;
    check(scanf("%u", &T) == 1 && T, "hidden: expected COUNT ID ...");
    if (m.composition->checkpoint_layout == CHECKPOINT_BOUND_TEXT_V1)
        check(T <= m.context, "hidden: row exceeds the %u-position scope", m.context);
    uint32_t *ids = checked_malloc(T * sizeof(*ids));
    for (unsigned i = 0; i < T; ++i) check(scanf("%u", ids + i) == 1, "hidden: expected %u ids", T);
    const size_t W = m.width, V = r.head.rows;
    float *x = checked_malloc(T * W * sizeof(float)), *logits = checked_malloc(T * V * sizeof(float));
    FILE *out = fopen(file, "wb");
    check(out, "cannot write %s", file);
    if (m.composition->checkpoint_layout == CHECKPOINT_BOUND_TEXT_V1) {
        bound_text_forward(&m, ids, T, x, out);
    } else {
        reference_embed(&r, NULL, ids, T, x);
        for (unsigned l = 0; l < m.layers; ++l) {
            reference_block(&m, r.layers + l, x, T, NULL);
            check(fwrite(x, sizeof(float), T * W, out) == T * W, "cannot write %s", file);
        }
        reference_final_norm(&r, x, T);
    }
    reference_linear(x, T, &r.head, logits);
    check(fwrite(x, sizeof(float), T * W, out) == T * W && fwrite(logits, sizeof(float), T * V, out) == T * V
          && fclose(out) == 0, "cannot write %s", file);
    free(x), free(logits), free(ids);
    reference_close(&r);
    model_close(&m);
}

static void route(const char *directory, const char *corpora, const char *split, size_t tokens, const char *trace,
                   const char *trace_ids)
{
    struct model m;
    model_open(&m, directory);
    struct reference r;
    reference_map(&r, &m);
    check(m.composition->checkpoint_layout != CHECKPOINT_BOUND_TEXT_V1,
          "route: reporting for this reference decoder is unavailable");
    reference_routing(stdout, &r, corpora, split, tokens, trace, trace_ids);
    reference_close(&r);
    model_close(&m);
}

static void write_moe_plan(const struct compile_options *o, const struct model *m, double budget,
                           const unsigned *widths, const struct sensitivity *s)
{
    printf("{\"model\": \"%s\", \"budget_bytes\": %.1f, \"group\": %d, \"rotation\": true,\n ", o->model, budget, QUANT_GROUP);
    if (o->loop_passes)
        printf("\"loop_passes\": {\"checkpoint\": %u, \"compiled\": %u},\n ", m->composition->loop.passes, o->loop_passes);
    widths_json(stdout, m, widths, s);
    puts("}");
}

static void write_projection_candidates(const struct compile_options *o, const struct model *m, double budget, double room,
                                        const struct sensitivity *s, const unsigned *baseline)
{
    struct moe_projection_candidate candidates[LANGUAGES];
    size_t expert_bytes;
    const size_t count = moe_projection_candidates(s, baseline, room, candidates, &expert_bytes);
    fputs(",\"projection_candidates\":[", stdout);
    unsigned *plan = count ? checked_malloc(s->count * sizeof(*plan)) : NULL;
    for (size_t i = 0; i < count; ++i) {
        memcpy(plan, baseline, s->count * sizeof(*plan));
        unsigned *expert = plan + matrix_count(m);
        const struct moe_projection_candidate *p = candidates + i;
        const unsigned width = expert[p->expert];
        expert[p->expert] = expert_projection_v1(width, width + 1);
        if (p->trade != SIZE_MAX) expert[p->trade] = expert_projection_v1(width + 1, width);
        printf("%s{\"status\":\"requires_search_measurement\",\"basis\":\"measured_scalar_domain_errors\","
               "\"expert_sidecar_bytes\":%zu,\"proposed_for\":[", i ? "," : "", expert_bytes);
        for (unsigned g = 0, first = 1; g < LANGUAGES; ++g)
            if (p->domains >> g & 1) printf("%s\"%s\"", first ? "" : ",", language_names[g]), first = 0;
        fputs("],\"plan\":", stdout);
        write_moe_plan(o, m, budget, plan, NULL);
        fputc('}', stdout);
    }
    free(plan);
    fputc(']', stdout);
}

static void write_moe_candidates(const struct compile_options *o, const struct model *m, double budget, double room,
                                 const struct sensitivity *s, const unsigned *plans, const unsigned *selected, bool projections)
{
    const size_t bytes = s->count * sizeof(*plans);
    bool seen[1 + LANGUAGES] = {false};
    fputs("{\"selection\":\"training_proxy\",\"candidates\":[", stdout);
    for (unsigned i = 0; i <= LANGUAGES; ++i) {
        if (seen[i]) continue;
        const unsigned *widths = plans + i * s->count;
        printf("%s{\"selected\":%s,\"proposed_for\":[", i ? "," : "", !memcmp(widths, selected, bytes) ? "true" : "false");
        for (unsigned j = i; j <= LANGUAGES; ++j) {
            if (memcmp(widths, plans + j * s->count, bytes)) continue;
            printf("%s\"%s\"", j == i ? "" : ",", j ? language_names[j - 1] : "baseline");
            seen[j] = true;
        }
        fputs("],\"plan\":", stdout);
        write_moe_plan(o, m, budget, widths, s);
        fputc('}', stdout);
    }
    fputc(']', stdout);
    if (projections) write_projection_candidates(o, m, budget, room, s, plans);
    puts("}");
}

// MoE: the table of compile (keyed by the checkpoint's hashes, so compile's --sensitivity file is read back) and the
// widths under --budget (payload + expert file) or --reduction; the "experts" and "moe_sensitivity" members.
static void moe_bits(const struct compile_options *o, struct model *m, bool candidates, bool projections, bool require_pooled)
{
    check(o->budget || o->reduction, "bits: a MoE model takes --budget or --reduction");
    char (*hash)[65] = checked_malloc(m->file_count * sizeof(*hash));
    for (size_t i = 0; i < m->file_count; ++i) sha256_mapped(m->files[i], hash[i]);
    double room, budget = weight_budget(m, o->reduction, o->budget, &room);
    room = budget - moe_fixed_bytes(m);
    struct moe_setup moe;
    moe_setup_open(&moe, m, o->corpora, o->focus);
    moe.domain_errors = o->domain_alloc;
    moe.recover_domains = projections && moe_projection_supported(m);
    moe.require_pooled = require_pooled;
    check(!require_pooled || moe.recover_domains, "--require-pooled on: needs supported MoE projection candidates");
    struct reference r;
    reference_map(&r, m);
    struct sensitivity s = {0};
    moe_setup_measure(&moe, o->sensitivity, (const char (*)[65])hash, &r, &s);
    if (o->domain_alloc)
        moe_domain_profile(s.moe, &r, moe.calibration, moe.language, o->sensitivity, (const char (*)[65])hash);
    fprintf(stderr, "bits: allocating widths for %zu units\n", s.count);
    unsigned *plans = candidates ? checked_malloc((LANGUAGES + 1) * s.count * sizeof(*plans)) : NULL;
    unsigned *widths = moe_allocate_candidates(&s, room, plans);
    if (plans) write_moe_candidates(o, m, budget, room, &s, plans, widths, projections);
    else write_moe_plan(o, m, budget, widths, &s);
    free(plans);
    free(widths), free(hash), free((uint32_t *)moe.calibration.ids);
    sensitivity_free(&s);
    moe_setup_close(&moe);
    reference_close(&r);
}

static void bits(const struct compile_options *o, bool candidates, bool projections, bool require_pooled)
{
    struct model m;
    model_open(&m, o->model);
    compile_options_check(&m, o);
    model_cut(&m);
    check(!o->domain_alloc || m.experts, "--domain-alloc on: requires a MoE model");
    composition_check_loop_passes(m.composition, o->loop_passes);
    if (m.experts) {
        moe_bits(o, &m, candidates, projections, require_pooled);
        model_close(&m);
        return;
    }
    struct rows english = {0}, italian = {0}, calibration = calibration_rows(&m, o->corpora, &english, &italian);
    double room, budget = weight_budget(&m, o->reduction, o->budget, &room);
    const double overhead = budget - room;  // FP16 vectors and alignment
    struct reference r;
    reference_open(&r, &m);
    model_drop_pages(&m);
    struct sensitivity s = {0};  // s.moe stays NULL on a dense model (allocate_widths reads it)
    sensitivity_cached(o->sensitivity, NULL, &r, calibration, english, italian, &s);
    unsigned *widths = o->reduction || o->budget ? allocate_widths(&s, room)
                                                 : widths_for_kl(&s, (log1p(o->quality / 100) - QUALITY_MARGIN) / QUALITY_PRIOR, &room);
    if (!o->reduction && !o->budget) budget = room + overhead;  // predicted only: `compile` measures it
    structure_note(&m, widths, &s);
    printf("{\"model\": \"%s\", \"budget_bytes\": %.1f, \"group\": %d, \"rotation\": true,\n ", o->model, budget, QUANT_GROUP);
    widths_json(stdout, &m, widths, &s);
    puts("}");
    free(widths);
    free((uint32_t *)calibration.ids), free((uint32_t *)english.ids), free((uint32_t *)italian.ids);
    sensitivity_free(&s);
    reference_close(&r);
    model_close(&m);
}


static void quantize(const struct compile_options *o)
{
    struct model m;
    model_open(&m, o->model);
    compile_options_check(&m, o);
    model_cut(&m);
    check(m.composition->checkpoint_layout != CHECKPOINT_BOUND_TEXT_V1 || m.context >= PANEL_LENGTH,
          "quantize: the %u-position scope cannot score %u-token panels; use lower with explicit widths", m.context, PANEL_LENGTH);
    composition_check_loop_passes(m.composition, o->loop_passes);
    const unsigned checkpoint_passes = m.composition->loop.passes;
    unsigned *widths = read_widths(&m, o->bits);
    struct moe_setup moe, *experts = m.experts ? &moe : NULL;
    struct rows calibration;
    if (experts) moe_setup_open(&moe, &m, o->corpora, o->focus), calibration = moe.calibration;
    else calibration = fitting_rows(&m, o->corpora, calibration_rows(&m, o->corpora, NULL, NULL));
    struct reference r;
    open_reference(&r, &m, o->reconstruct);
    struct sensitivity s = {0};
    if (experts && moe.refit) moe_setup_measure(&moe, o->sensitivity, NULL, &r, &s);
    struct panels panels;
    const unsigned served = languages_served(&m, o->languages);
    if (m.composition->checkpoint_layout == CHECKPOINT_BOUND_TEXT_V1) panels_open_model(&panels, &m, o->corpora, served, true);
    else panels_open(&panels, o->model, o->corpora, served);
    size_t seen;
    bool *keep = o->languages ? vocabulary_keep(&m, o->corpora, served, &seen) : NULL;
    panels.keep = keep;
    struct quality quality = {0};
    quality_score(&quality, &panels, &r, NULL);
    compile_loop_variant(&m, &r, o);
    struct quantized_model q;
    quantize_model(&r, calibration, widths, &q, NULL, moe_options(experts, &m, widths));
    if (o->reconstruct) reconstruct_blocks(&q, o->corpora);
    quality_score(&quality, &panels, NULL, &q.values);
    double payload = 0;
    for (size_t i = 0; i < q.count; ++i) payload += q.packed_bytes[i];
    for (size_t i = 0; i < m.tensor_count; ++i)
        if (m.tensors[i].rank == 1) payload += 2.0 * tensor_elements(m.tensors + i);
    printf("{\"weights_bytes\": %.0f,\n ", payload);
    if (o->loop_passes)
        printf("\"loop_passes\": {\"checkpoint\": %u, \"compiled\": %u},\n ", checkpoint_passes, o->loop_passes);
    quality_json(stdout, &quality);
    if (s.moe && !isnan(predicted_kl(&s, widths))) printf(",\n \"predicted_kl\": %.6g", predicted_kl(&s, widths));
    puts("}");
    panels_close(&panels);
    free(keep);
    if (s.moe) sensitivity_free(&s);
    if (experts) moe_setup_close(&moe);
    free(widths), free((uint32_t *)calibration.ids);
    quantized_model_free(&q);
    reference_close(&r);
    model_close(&m);
}

static void lower_command(const struct compile_options *o)
{
    struct model m;
    model_open(&m, o->model);
    compile_options_check(&m, o);
    model_cut(&m);
    lower_check(&m);
    composition_check_loop_passes(m.composition, o->loop_passes);
    unsigned *widths = read_widths(&m, o->bits);
    struct moe_setup moe, *experts = m.experts ? &moe : NULL;
    struct rows calibration;
    if (experts) moe_setup_open(&moe, &m, o->corpora, o->focus), calibration = moe.calibration;
    else calibration = fitting_rows(&m, o->corpora, calibration_rows(&m, o->corpora, NULL, NULL));
    struct reference r;
    open_reference(&r, &m, o->reconstruct);
    struct sensitivity s = {0};
    if (experts && moe.refit) moe_setup_measure(&moe, o->sensitivity, NULL, &r, &s);
    compile_loop_variant(&m, &r, o);
    struct quantized_model q;
    quantize_model(&r, calibration, widths, &q, NULL, moe_options(experts, &m, widths));
    if (o->reconstruct) reconstruct_blocks(&q, o->corpora);
    char *schedule = path_join(o->output, "schedule.h"), *weights = path_join(o->output, "weights.bin");
    size_t seen;
    bool *keep = o->languages ? vocabulary_keep(&m, o->corpora, languages_served(&m, o->languages), &seen) : NULL;
    printf("%zu\n", lower(&q, schedule, weights, keep));
    free(keep), free(schedule), free(weights), free(widths), free((uint32_t *)calibration.ids);
    if (s.moe) sensitivity_free(&s);
    if (experts) moe_setup_close(&moe);
    quantized_model_free(&q);
    reference_close(&r);
    model_close(&m);
}

struct metadata_totals {
    size_t tensors;
    uint64_t bytes;
    const struct recipe *mixer_recipe;
    struct model mixer;
};

static void count_tensor_metadata(void *context, const struct tensor *tensor, const char *path, uint64_t offset)
{
    struct metadata_totals *total = context;
    check(total->bytes <= UINT64_MAX - tensor->bytes, "%s: tensor byte count overflows at %s", path, tensor->name);
    ++total->tensors;
    total->bytes += tensor->bytes;
    if (total->mixer_recipe && recipe_binds_tensor(total->mixer_recipe, tensor->name)) {
        struct model *mixer = &total->mixer;
        mixer->tensors = checked_realloc(mixer->tensors, (mixer->tensor_count + 1) * sizeof(*mixer->tensors));
        struct tensor *bound = mixer->tensors + mixer->tensor_count++;
        *bound = *tensor;
        bound->name = checked_strdup(tensor->name);
    }
    (void)offset;
}

static void inspect_metadata(const char *directory)
{
    char *path = path_join(directory, "config.json");
    char *text = read_text(path, NULL);
    const char *error = NULL;
    struct json *config = json_parse(text, &error);
    check(config && config->type == JSON_OBJECT, "%s: %s", path, error ? error : "not an object");
    struct metadata_totals total = {.mixer_recipe = mixer_recipe(config)};
    struct ple_manifest ple;
    const size_t files = read_ple_checkpoint_metadata(directory, config, &ple, count_tensor_metadata, &total);
    const char *type = json_string(config, "model_type", "unknown");
    const char *text_type = json_string(json_get(config, "text_config"), "model_type", "");
    printf("scope        safetensors metadata only\n");
    printf("model_type   %s\n", type);
    if (*text_type) printf("text_type    %s\n", text_type);
    printf("tensors      %zu in %zu file(s), %llu data bytes\n", total.tensors, files, (unsigned long long)total.bytes);
    if (ple.count)
        printf("ple          %zu BF16 parts, %u bytes per row\n", ple.count, ple.row_bytes);
    if (total.mixer_recipe) {
        struct model *mixer = &total.mixer;
        mixer->model_type = (char *)total.mixer_recipe->model_type;
        struct composition *c = compose(mixer, total.mixer_recipe, config, path);
        unsigned recurrent = 0, full = 0;
        for (unsigned visit = 0; visit < c->run_count; ++visit) {
            const struct block *b = c->blocks + c->run[visit].block;
            for (unsigned i = 0; i < b->count; ++i) {
                recurrent += b->ops[i].tech == TECH_DELTANET;
                full += b->ops[i].tech == TECH_ATTENTION;
            }
        }
        unsigned ple_layers = 0;
        for (unsigned j = 0; j < c->layers; ++j) ple_layers += c->ngram_layer && c->ngram_layer[j];
        printf("text_decoder %u recurrent, %u full, %u hyper streams, %u PLE injection layers, "
               "%u-position scope, %zu tensors\n",
               recurrent, full, c->residual.streams, ple_layers, c->context, c->tensors_bound);
        composition_free(c);
        for (size_t j = 0; j < mixer->tensor_count; ++j) free(mixer->tensors[j].name);
        free(mixer->tensors);
    }
    printf("verification forward unchecked, lowering unchecked\n");
    ple_manifest_free(&ple);
    json_free(config);
    free(text), free(path);
}

static void inspect(const char *directory, unsigned loop_passes)
{
    struct model m;
    model_open(&m, directory);
    composition_set_loop_passes(m.composition, loop_passes);
    uint64_t parameters = 0, bytes = 0;
    for (size_t i = 0; i < m.tensor_count; ++i) parameters += tensor_elements(m.tensors + i), bytes += m.tensors[i].bytes;
    unsigned roles[ROLE_COUNT] = {0};
    for (size_t i = 0; i < m.tensor_count; ++i)
        if (m.tagged[i].role < ROLE_COUNT) ++roles[m.tagged[i].role];
    printf("model        %s (%s)\n", m.architecture, m.model_type);
    printf("layers       %u, width %u, ffn %u, vocab %u, context %u\n", m.layers, m.width, m.hidden, m.vocab, m.context);
    printf("attention    %u heads, %u kv heads, head dim %u, rope theta %g, norm eps %g\n", m.heads, m.kv_heads,
           m.head_dim, m.rope_theta, m.norm_eps);
    if (m.experts)
        printf("experts      %u, %u per token%s, expert ffn %u, shared ffn %u\n", m.experts, m.experts_per_token,
               m.norm_topk_prob ? " (renormalized)" : "", m.expert_hidden, m.shared_expert_hidden);
    printf("embeddings   %s\n", m.tied_embeddings ? "tied with the head" : "separate head");
    const struct tensor *typed = m.composition->checkpoint_layout == CHECKPOINT_BOUND_TEXT_V1
                                 ? op_binding(m.composition, m.composition->prologue, -1, SLOT_EMBED_WEIGHT)->tensor
                                 : m.tensors;
    printf("tensors      %zu in %zu file(s), %.1f M parameters, %.1f MB (%s)\n", m.tensor_count, m.file_count,
           parameters / 1e6, bytes / 1e6, dtype_name(typed->dtype));
    printf("roles       ");
    for (int r = 0; r < ROLE_COUNT; ++r)
        if (roles[r]) printf(" %s %u", role_name((enum role)r), roles[r]);
    putchar('\n');
    composition_print(stdout, m.composition);
    composition_features(stdout, m.composition);
    model_close(&m);
}

static size_t parse_memory_gib(const char *text)
{
    char *end;
    const double gib = strtod(text, &end);
    const double bytes = gib * (1u << 30);
    check(end != text && (!*end || !strcmp(end, "GiB")) && isfinite(bytes) && bytes >= 1 && bytes < (double)SIZE_MAX,
          "--memory: expected a positive number of GiB that fits in memory size");
    return (size_t)bytes;
}

// The range of a percentage: --reduction and --stop [0, 100), 0 for unset; --quality any positive increase of the perplexity.
static double parse_percent(const char *option, const char *text)
{
    const bool bounded = !strcmp(option, "--reduction") || !strcmp(option, "--stop");
    char *end;
    errno = 0;
    const double v = strtod(text, &end);
    check(!errno && end != text && !*end && isfinite(v) && (bounded ? v >= 0 && v < 100 : v > 0),
          "%s expects %s, got \"%s\"", option, bounded ? "a percentage from 0 to below 100" : "a positive percentage", text);
    return v;
}

static double parse_expert_rms(const char *text)
{
    char *end;
    double v = strtod(text, &end);
    check(end != text && !*end && v > 0 && v <= 1, "--expert-rms expects a fraction in (0,1]");
    return v;
}

static unsigned parse_ple_bits(const char *text)
{
    check(!strcmp(text, "4") || !strcmp(text, "6") || !strcmp(text, "8"), "PLE bits must be 4, 6 or 8");
    return (unsigned)(*text - '0');
}

// mixed:BITS[:GROUP_ROWS[:MINWIDTH]], BITS being the mean stored bits per table value the finished sidecar may use.
// MINWIDTH (4, 3 or ternary) is the lowest width on offer; every wider one up to INT8 is offered too. Default 4.
static void parse_ple_mixed(const char *text, struct pinned_layer_options *options)
{
    char *end;
    const double bits = strtod(text, &end);
    unsigned group = 0, minimum = NGRAM_PLE_INT4;
    const char *const usage = "--ple-bits: expected 4, 6, 8 or mixed:BITS[:GROUP_ROWS[:4|3|ternary]]";
    check(end != text && isfinite(bits) && bits > 0 && bits <= 16, "%s", usage);
    if (*end == ':') {
        if (end[1] != ':') {
            const unsigned long rows = strtoul(end + 1, &end, 10);
            check(rows >= 1 && rows <= PLE_MIXED_GROUP_ROWS_MAX, "--ple-bits mixed: GROUP_ROWS must be 1 to %d", PLE_MIXED_GROUP_ROWS_MAX);
            group = (unsigned)rows;
        } else ++end;
    }
    if (*end == ':') {
        ++end;
        if (!strcmp(end, "3")) minimum = NGRAM_PLE_INT3;
        else if (!strcmp(end, "ternary")) minimum = NGRAM_PLE_TERNARY;
        else check(!strcmp(end, "4"), "%s", usage);
        end += strlen(end);
    }
    check(!*end, "%s", usage);
    options->ple_mixed = bits, options->ple_mixed_group = group, options->ple_mixed_min = minimum;
}

static unsigned parse_loop_passes(const char *text)
{
    check(text[0] >= '2' && text[0] <= '4' && !text[1], "--loop-passes: expected 2, 3 or 4");
    return (unsigned)(text[0] - '0');
}

int main(int argc, char **argv)
{
    // The allocator keeps freed large blocks resident in a cache that malloc_zone_pressure_relief does not empty: a
    // compile's per-layer buffers would stay in its footprint. It is read at start, so set and exec; unset after, so
    // the binaries a compile runs keep the default.
    char self[4096];
    uint32_t size = sizeof(self);
    if (!getenv("MallocLargeCache") && !_NSGetExecutablePath(self, &size)) {
        setenv("MallocLargeCache", "0", 1);
        execv(self, argv);
    }
    unsetenv("MallocLargeCache");
    if (argc < 2) return usage(false);
    if (argc == 2 && (!strcmp(argv[1], "--help") || !strcmp(argv[1], "-h"))) return usage(true);
    if (!strcmp(argv[1], "quantize-layer")) {
        if (argc < 12 || strcmp(argv[5], "--bits")) return usage(false);
        struct pinned_layer_options options = {0};
        int fragments = 9;
        if (fragments < argc && !strcmp(argv[fragments], "--memory")) {
            if (argc - fragments < 2) return usage(false);
            memory_budget = parse_memory_gib(argv[fragments + 1]);
            fragments += 2;
        }
        if (fragments < argc && !strcmp(argv[fragments], "--ple-bundle")) {
            if (argc - fragments < 4) return usage(false);
            options.published_ple = true;
            options.ple_receipt_pin = argv[fragments + 1];
            options.ple_receipt = argv[fragments + 2];
            options.ple_bundle = argv[fragments + 3];
            fragments += 4;
        }
        if (argc - fragments < 3 || (argc - fragments) % 3) return usage(false);
        run_quantize_layer(argv[2], argv[3], argv[4], argv[6], argv[7], argv[8],
                           argv + fragments, (size_t)(argc - fragments) / 3, options);
        return 0;
    }
    if (!strcmp(argv[1], "lower-stages")) {
        if (argc < 5) return usage(false);
        if (!strcmp(argv[4], "--plan-reuse")) {
            if (argc != 7) return usage(false);
            run_staged_reuse_plan(argv[2], argv[3], argv[5], argv[6]);
            return 0;
        }
        if (!strcmp(argv[4], "--plan-uniform")) {
            if (argc != 6 || argv[5][0] < '2' || argv[5][0] > '4' || argv[5][1]) return usage(false);
            run_staged_width_plan(argv[2], argv[3], (unsigned)(argv[5][0] - '0'));
            return 0;
        }
        struct pinned_layer_options options = {0};
        if (!strcmp(argv[4], "--deps")) {
            if (argc != 5 && (argc != 6 || strcmp(argv[5], "--ple-bundle"))) return usage(false);
            options.published_ple = argc == 6;
            run_lower_stages(argv[2], argv[3], NULL, NULL, NULL, 0, options);
            return 0;
        }
        if (argc < 10 || strcmp(argv[4], "--bits")) return usage(false);
        int fragments = 7;
        if (!strcmp(argv[fragments], "--ple-bundle")) {
            if (argc - fragments < 4) return usage(false);
            options.published_ple = true;
            options.ple_receipt_pin = argv[fragments + 1];
            options.ple_receipt = argv[fragments + 2];
            options.ple_bundle = argv[fragments + 3];
            fragments += 4;
        }
        if (fragments < argc && !strcmp(argv[fragments], "--ple-bits")) {
            check(options.published_ple && argc - fragments >= 2, "lower-stages: --ple-bits requires a sealed --ple-bundle");
            if (!strncmp(argv[fragments + 1], "mixed:", 6)) parse_ple_mixed(argv[fragments + 1] + 6, &options);
            else options.ple_bits = parse_ple_bits(argv[fragments + 1]);
            fragments += 2;
            if (options.ple_mixed && fragments < argc && !strcmp(argv[fragments], "--ple-ids")) {
                check(argc - fragments >= 2, "lower-stages: --ple-ids expects SHA256:/IDS");
                options.ple_ids = argv[fragments + 1];
                fragments += 2;
            }
        }
        if (argc - fragments < 3 || (argc - fragments) % 3) return usage(false);
        run_lower_stages(argv[2], argv[3], argv[5], argv[6], argv + fragments,
                         (size_t)(argc - fragments) / 3, options);
        return 0;
    }
    if (!strcmp(argv[1], "export-ple")) {
        if (argc == 5 && !strcmp(argv[4], "--deps")) export_ple_progressive(argv[2], argv[3], NULL, NULL, NULL, NULL);
        else if (argc == 6) export_ple_progressive(argv[2], argv[3], argv[4], argv[5], NULL, NULL);
        else if (argc == 9 && !strcmp(argv[6], "--resume")) export_ple_progressive(argv[2], argv[3], argv[4], argv[5], argv[7], argv[8]);
        else return usage(false);
        return 0;
    }
    if (!strcmp(argv[1], "extract-shard")) {
        if (argc < 7) return usage(false);
        if (!strcmp(argv[2], "--batch")) {
            if (argc != 7) return usage(false);
            extract_shard_batch(argv[3], argv[4], argv[5], argv[6]);
        } else {
            struct shard_output one = {.path = argv[5], .names = argv + 6, .count = (size_t)(argc - 6)};
            extract_shard_groups(argv[2], argv[3], argv[4], &one, 1);
        }
        return 0;
    }
    if (!strcmp(argv[1], "apply-layer")) {
        if (argc < 6) return usage(false);
        struct pinned_layer_options options = {0};
        if (!strcmp(argv[5], "--deps")) {
            int after = 6;
            if (after < argc && !strcmp(argv[after], "--packed")) options.packed = true, ++after;
            if (after < argc && !strcmp(argv[after], "--ple-bundle")) options.published_ple = true, ++after;
            if (argc != after) return usage(false);
            run_pinned_layer(argv[2], argv[3], argv[4], NULL, NULL, NULL, 0, options);
            return 0;
        }
        int first = 5;
        if (!strcmp(argv[first], "--memory")) {
            if (argc < first + 3) return usage(false);
            memory_budget = parse_memory_gib(argv[first + 1]);
            first += 2;
        }
        options.scored_prefix = !strcmp(argv[first], "--score");
        options.calibrate = !strcmp(argv[first], "--calibrate");
        first += options.scored_prefix || options.calibrate;
        int fragments = first + 2;
        if (fragments < argc && !strcmp(argv[fragments], "--after")) {
            if ((!options.scored_prefix && !options.calibrate) || argc - fragments < 2) return usage(false);
            options.previous_receipt = argv[fragments + 1];
            fragments += 2;
        }
        if (fragments < argc && !strcmp(argv[fragments], "--calibration-domains")) {
            check(options.calibrate && argc - fragments >= 2, "apply-layer: --calibration-domains requires --calibrate and a pinned labels file");
            options.calibration_domains = argv[fragments + 1];
            fragments += 2;
        }
        if (fragments < argc && !strcmp(argv[fragments], "--gate-rows")) {
            if (argc - fragments < 2) return usage(false);
            options.gate_rows = argv[fragments + 1];
            fragments += 2;
            if (fragments < argc && !strcmp(argv[fragments], "--languages")) {
                if (argc - fragments < 2) return usage(false);
                options.gate_languages = languages_parse(argv[fragments + 1]);
                fragments += 2;
            }
        }
        if (fragments < argc && !strcmp(argv[fragments], "--packed")) {
            if (argc - fragments < 5 || strcmp(argv[fragments + 3], "--search")) return usage(false);
            options.packed = true;
            options.packed_widths = argv[fragments + 1];
            options.packed_receipt = argv[fragments + 2];
            options.search_receipt = argv[fragments + 4];
            fragments += 5;
        }
        while (fragments < argc && (!strcmp(argv[fragments], "--ple-preview-bits") ||
                                     !strcmp(argv[fragments], "--ple-preview-mixed") ||
                                     !strcmp(argv[fragments], "--ple-preview-plan"))) {
            check(options.packed, "apply-layer: PLE preview requires --packed --search");
            check(!options.ple_bits && !options.ple_preview_plan && !options.ple_mixed, "apply-layer: choose one PLE preview option");
            if (argc - fragments < 2) return usage(false);
            if (!strcmp(argv[fragments], "--ple-preview-plan")) options.ple_preview_plan = argv[fragments + 1];
            else if (!strcmp(argv[fragments], "--ple-preview-mixed")) parse_ple_mixed(argv[fragments + 1], &options);
            else options.ple_bits = parse_ple_bits(argv[fragments + 1]);
            fragments += 2;
        }
        if (fragments < argc && !strcmp(argv[fragments], "--ple-bundle")) {
            if (argc - fragments < 4) return usage(false);
            options.published_ple = true;
            options.ple_receipt_pin = argv[fragments + 1];
            options.ple_receipt = argv[fragments + 2];
            options.ple_bundle = argv[fragments + 3];
            fragments += 4;
        }
        if ((!options.packed && argc - fragments < 3) || argc < fragments || (argc - fragments) % 3) return usage(false);
        run_pinned_layer(argv[2], argv[3], argv[4], argv[first], argv[first + 1], argv + fragments,
                         (size_t)(argc - fragments) / 3, options);
        return 0;
    }
    if (!strcmp(argv[1], "gate-mapped")) {
        if (argc != 5 && argc != 7) return usage(false);
        const char *corpora = "data/corpora", *rows = NULL;
        if (argc == 7) {
            if (!strcmp(argv[5], "--gate-rows")) rows = argv[6];
            else if (!strcmp(argv[5], "--corpora")) corpora = argv[6];
            else return usage(false);
        }
        return mapped_gate(argv[2], argv[3], argv[4], corpora, rows, QUALITY_Z);
    }
    if (argc >= 3 && !strcmp(argv[1], "inspect")) {
        if (argc == 4 && !strcmp(argv[3], "--metadata-only") && hybrid_source(argv[2])) {
            hybrid_schedule(argv[2], NULL, HYBRID_SOURCE, false, 0, &(struct hybrid_plan){0});
            return 0;
        }
        if (argc == 5 && !strcmp(argv[3], "--expert-rms")) {
            hybrid_schedule(argv[2], NULL, HYBRID_MIXED, true, parse_expert_rms(argv[4]), NULL);
            return 0;
        }
        if (argc == 4 && !strcmp(argv[3], "--metadata-only")) {
            inspect_metadata(argv[2]);
            return 0;
        }
        if (argc != 3 && (argc != 5 || strcmp(argv[3], "--loop-passes"))) return usage(false);
        inspect(argv[2], argc == 5 ? parse_loop_passes(argv[4]) : 0);
        return 0;
    }
    if (argc == 3 && !strcmp(argv[1], "score")) {
        score(argv[2]);
        return 0;
    }
    if ((argc == 4 || argc == 5) && !strcmp(argv[1], "draft-pack")) {
        draft_pack(argv[2], argv[3], argc == 5 ? (unsigned)atoi(argv[4]) : 4);
        return 0;
    }
    if ((argc == 3 || argc == 4) && !strcmp(argv[1], "mtp-accept")) {
        unsigned variants[8], n = 0;
        for (const char *p = argc == 4 ? argv[3] : "0"; *p && n < 8; ++n, p += *p == ',') variants[n] = (unsigned)strtoul(p, (char **)&p, 10);
        mtp_accept(argv[2], variants, n);
        return 0;
    }
    if (argc == 4 && !strcmp(argv[1], "hidden")) {
        hidden(argv[2], argv[3]);
        return 0;
    }
    if (argc >= 3 && !strcmp(argv[1], "route")) {
        const char *corpora = "data/corpora", *split = "train", *trace = NULL, *trace_ids = NULL;
        double tokens = 4096;
        for (int i = 3; i < argc; i += 2) {
            check(i + 1 < argc, "route: %s needs a value", argv[i]);
            if (!strcmp(argv[i], "--corpora")) corpora = argv[i + 1];
            else if (!strcmp(argv[i], "--tokens")) tokens = atof(argv[i + 1]);
            else if (!strcmp(argv[i], "--split")) split = argv[i + 1];
            else if (!strcmp(argv[i], "--trace")) trace = argv[i + 1];
            else if (!strcmp(argv[i], "--trace-ids")) trace_ids = argv[i + 1];
            else return usage(false);
        }
        check(tokens >= 1, "route: --tokens must be positive");
        check(!trace_ids || (trace && strcmp(trace_ids, trace) && !file_exists(trace_ids)),
              "route: --trace-ids requires --trace and a separate, new output path");
        route(argv[2], corpora, split, (size_t)tokens, trace, trace_ids);
        return 0;
    }
    if (argc >= 3 && !strcmp(argv[1], "tokenize")) {
        if (argc > 3 && !strcmp(argv[3], "--segments")) {
            if (argc != 5) return usage(false);
            tokenize_segments_file(argv[2], argv[4]);
            return 0;
        }
        const bool ordinary = argc > 3 && !strcmp(argv[3], "--ordinary");
        const int file = 3 + ordinary;
        if (argc > file + 1) return usage(false);
        tokenize(argv[2], argc > file ? argv[file] : NULL, !ordinary);
        return 0;
    }
    const bool bits_command = !strcmp(argv[1], "bits"), lower_stage = !strcmp(argv[1], "lower");
    bool candidates = false, projections = false, require_pooled = false, corpora_selected = false;
    const bool teacher_command = !strcmp(argv[1], "gate-teacher");
    const bool gate_command = teacher_command || !strcmp(argv[1], "gate");
    const bool detached = argc > 2 && gate_command && !teacher_command && !strcmp(argv[2], "--teacher");
    const bool quantize_command = !strcmp(argv[1], "quantize") || lower_stage;
    if (argc >= 3 && (bits_command || quantize_command || gate_command || !strcmp(argv[1], "compile"))) {
        struct compile_options o = {
            .model = argv[2], .corpora = "data/corpora", .quality = 5, .target = "host", .stop = QUALITY_STOP, .focus = -1,
        };
        int i = 3;
        const char *teacher_pin = NULL, *candidate_report = NULL;
        if (detached) {
            if (argc < 5) return usage(false);
            teacher_pin = argv[i++];
            o.bits = argv[i++];
        } else if (quantize_command || gate_command) {
            if (argc < 4) return usage(false);
            o.bits = argv[i++];  // gate: binary; gate-teacher: output artifact
        }
        for (; i < argc; i += 2) {
            if (!strcmp(argv[1], "compile") && !strcmp(argv[i], "--standalone")) {
                check(!o.standalone, "duplicate --standalone");
                o.standalone = true;
                --i;
                continue;
            }
            check(i + 1 < argc, "%s: %s needs a value", argv[1], argv[i]);
            check(!teacher_command || !strcmp(argv[i], "--corpora") || !strcmp(argv[i], "--gate-rows") ||
                  !strcmp(argv[i], "--languages") || !strcmp(argv[i], "--memory"),
                  "gate-teacher: unsupported option %s", argv[i]);
            check(!detached || !strcmp(argv[i], "--candidate-report") || !strcmp(argv[i], "--quality") ||
                  !strcmp(argv[i], "--focus") || !strcmp(argv[i], "--memory"),
                  "gate: unsupported detached option %s", argv[i]);
            if (detached && !strcmp(argv[i], "--candidate-report")) {
                check(!candidate_report, "gate: --candidate-report must appear once");
                candidate_report = argv[i + 1];
                continue;
            }
            if (!strcmp(argv[i], "--corpora")) {
                check(!o.gate_rows, "--gate-rows cannot be combined with --corpora");
                o.corpora = argv[i + 1];
                corpora_selected = true;
            }
            else if (!strcmp(argv[i], "--reduction")) o.reduction = parse_percent(argv[i], argv[i + 1]);
            else if (!strcmp(argv[i], "--budget")) {
                char *end;
                errno = 0;
                o.budget = strtod(argv[i + 1], &end);
                check(!errno && end != argv[i + 1] && !*end && isfinite(o.budget) && o.budget > 0,
                      "--budget expects a positive number of bytes, got %s", argv[i + 1]);
            }
            else if (!strcmp(argv[i], "--quality")) o.quality = parse_percent(argv[i], argv[i + 1]);
            else if (!strcmp(argv[i], "--bits")) o.bits = argv[i + 1];
            else if (!strcmp(argv[i], "--qsa-context"))
                check(!setenv("MODELC_QSA_CONTEXT", argv[i + 1], 1), "--qsa-context: cannot set the indexed context");
            else if (!strcmp(argv[i], "--expert-rms") && !strcmp(argv[1], "compile")) {
                check(!o.expert_rms, "duplicate --expert-rms");
                o.expert_rms = parse_expert_rms(argv[i+1]);
            }
            else if (!strcmp(argv[i], "--weights") && !strcmp(argv[1], "compile")) {
                const char *mode = argv[i+1];
                check(!o.source_weights && !o.side_search, "duplicate --weights");
                if (!strcmp(mode, "search")) {
                    check(hybrid_source(o.model), "--weights search: requires a params.json checkpoint");
                    o.side_search = true;
                    continue;
                }
                if (!strcmp(mode, "q8")) o.hybrid_mode = HYBRID_Q8;
                else if (!strcmp(mode, "q4")) o.hybrid_mode = HYBRID_Q4;
                else if (!strcmp(mode, "mixed")) o.hybrid_mode = HYBRID_MIXED;
                else check(!strcmp(mode, "source"), "--weights expects source, q8, q4, mixed or search");
                o.source_weights = true;
            }
            else if (!strcmp(argv[i], "-o")) o.output = argv[i + 1];
            else if (!strcmp(argv[i], "--target")) o.target = argv[i + 1];
            else if (!strcmp(argv[i], "--report")) o.report = argv[i + 1];
            else if (!strcmp(argv[i], "--sensitivity")) o.sensitivity = argv[i + 1];
            else if (!strcmp(argv[i], "--prefer")) o.prefer = argv[i + 1];
            else if (!strcmp(argv[i], "--stop")) o.stop = parse_percent("--stop", argv[i + 1]);
            else if (!strcmp(argv[i], "--languages")) o.languages = languages_parse(argv[i + 1]);
            else if (!strcmp(argv[i], "--cache")) calibrate_cache = argv[i + 1];
            else if (!strcmp(argv[i], "--cache-only")) {
                check(lower_stage && (!strcmp(argv[i + 1], "on") || !strcmp(argv[i + 1], "off")),
                      "--cache-only: lower accepts on or off");
                calibrate_cache_only = !strcmp(argv[i + 1], "on");
            }
            else if (!strcmp(argv[i], "--keep-build") && !strcmp(argv[1], "compile")) o.keep_build = argv[i + 1];
            else if (!strcmp(argv[i], "--verification") && !strcmp(argv[1], "compile")) {
                const char *mode = argv[i + 1];
                if (!strcmp(mode, "full")) o.verification = COMPILE_VERIFY_FULL;
                else if (!strcmp(mode, "sample")) o.verification = COMPILE_VERIFY_SAMPLE;
                else if (!strcmp(mode, "search")) o.verification = COMPILE_VERIFY_SEARCH;
                else check(false, "--verification: full, sample or search");
            }
            else if (!strcmp(argv[i], "--gate-rows") && gate_command) {
                check(!corpora_selected, "--gate-rows cannot be combined with --corpora");
                o.gate_rows = argv[i + 1];
            }
            else if (!strcmp(argv[i], "--loop-passes") && !gate_command) o.loop_passes = parse_loop_passes(argv[i + 1]);
            else if (!strcmp(argv[i], "--domain-alloc")) {
                check(!quantize_command && !gate_command, "--domain-alloc: applies to compile and bits");
                candidates = bits_command && !strcmp(argv[i + 1], "candidates");
                check(candidates || !strcmp(argv[i + 1], "on") || !strcmp(argv[i + 1], "off"),
                      "--domain-alloc: on or off (bits also accepts candidates)");
                o.domain_alloc = candidates || !strcmp(argv[i + 1], "on");
            }
            else if (!strcmp(argv[i], "--projection-candidates")) {
                check(bits_command && (!strcmp(argv[i + 1], "on") || !strcmp(argv[i + 1], "off")),
                      "--projection-candidates: bits accepts on or off");
                projections = !strcmp(argv[i + 1], "on");
            } else if (!strcmp(argv[i], "--require-pooled")) {
                check(bits_command && (!strcmp(argv[i + 1], "on") || !strcmp(argv[i + 1], "off")),
                      "--require-pooled: bits accepts on or off");
                require_pooled = !strcmp(argv[i + 1], "on");
            }
            else if (!strcmp(argv[i], "--memory")) memory_budget = parse_memory_gib(argv[i + 1]);
            else if (!strcmp(argv[i], "--focus")) {
                const unsigned focus = languages_parse(argv[i + 1]);
                check(!(focus & (focus - 1)), "--focus: one language");
                o.focus = __builtin_ctz(focus);
            }
            else if (!strcmp(argv[i], "--reconstruct") && (!strcmp(argv[i + 1], "on") || !strcmp(argv[i + 1], "off")))
                o.reconstruct = !strcmp(argv[i + 1], "on");
            else return usage(false);
        }
        // Without --memory the compile takes physical memory less a fifth. MODEL_MEMORY (the tests' native limit) keeps
        // the unbudgeted, serial behaviour it had: a budget also sizes the native children (bench.c native_memory_room).
        if (!memory_budget && !getenv("MODEL_MEMORY")) memory_budget = memory_default();
        check(o.stop >= 0 && o.stop < 100, "--stop expects a percentage from 0 to below 100");
        check(!o.prefer || !strcmp(o.prefer, "speed") || !strcmp(o.prefer, "eco"), "--prefer: speed or eco");
        check(!o.domain_alloc || !o.bits, "--domain-alloc on: cannot be combined with --bits");
        check(!projections || candidates, "--projection-candidates on requires --domain-alloc candidates");
        check(!require_pooled || (projections && o.sensitivity), "--require-pooled on needs --projection-candidates on and --sensitivity");
        check(o.focus < 0 || ((o.languages ? o.languages : LANGUAGES_ALL) >> o.focus & 1),
              "--focus: one of the --languages");
        if (detached) {
            check(candidate_report, "gate: detached mode requires --candidate-report");
            return gate_pinned_teacher(&o, o.bits, teacher_pin, candidate_report);
        }
        if (teacher_command) return gate_export_teacher(&o, o.bits);
        if (gate_command) return gate_binary(&o, o.bits);
        if (bits_command) bits(&o, candidates, projections, require_pooled);
        else if (lower_stage) {
            check(o.output, "lower: -o DIRECTORY is required");
            check(!calibrate_cache_only || (calibrate_cache && !o.reconstruct),
                  "--cache-only on: requires --cache DIR and --reconstruct off");
            lower_command(&o);
        } else if (quantize_command) quantize(&o);
        else {
            check(o.output, "compile: -o OUTPUT is required");
            check(!o.standalone || (o.source_weights && o.hybrid_mode != HYBRID_SOURCE),
                  "--standalone requires --weights q4, q8 or mixed");
            check(!o.expert_rms || o.hybrid_mode == HYBRID_MIXED, "--expert-rms requires --weights mixed");
            check(!o.source_weights || argc == 7 + o.standalone + 2*(o.expert_rms > 0), "unexpected mapped option");
            if (o.side_search) {
                for (int j = 3; j < argc; j += 2)
                    check(!strcmp(argv[j], "-o") || !strcmp(argv[j], "--weights") || !strcmp(argv[j], "--quality") || !strcmp(argv[j], "--budget") ||
                          !strcmp(argv[j], "--corpora") || !strcmp(argv[j], "--cache") || !strcmp(argv[j], "--stop"), "compile: unsupported hybrid option %s", argv[j]);
            }
            check(*o.output, "compile: empty output path");
            char *output = program_path(o.output);
            o.output = output;
            int result = compile_model(&o);
            free(output);
            return result;
        }
        return 0;
    }
    if (argc >= 2 && !strcmp(argv[1], "probe")) {
        const char *output = NULL, *ssd = compiler_tmpdir();
        for (int i = 2; i < argc; i += 2) {
            check(i + 1 < argc, "probe: %s needs a value", argv[i]);
            if (!strcmp(argv[i], "-o")) output = argv[i + 1];
            else if (!strcmp(argv[i], "--ssd")) ssd = argv[i + 1];
            else return usage(false);
        }
        struct target t;
        target_probe(&t);
        if (strcmp(ssd, "off")) target_probe_ssd(&t, ssd);
        FILE *out = output ? fopen(output, "w") : stdout;
        check(out, "cannot write %s", output);
        target_json(out, &t);
        fputc('\n', out);
        check(out == stdout || fclose(out) == 0, "cannot write %s", output);
        return 0;
    }
    if (!strcmp(argv[1], "link-staged")) {
        if (argc < 6 || (argc - 6) % 2) return usage(false);
        unsigned domains = 0;
        const char *cpu = "native", *qsa_weights = NULL, *dflash = NULL, *draft_routes = NULL, *expert_order = NULL;
        bool mixed_hyper = false;
        unsigned compact = 0;
        struct target target;
        for (int i = 6; i < argc; i += 2) {
            if (!strcmp(argv[i], "--languages")) domains = languages_parse(argv[i + 1]);
            else if (!strcmp(argv[i], "--target")) target_for_link(&target, argv[i + 1]), cpu = target.cpu;
            else if (!strcmp(argv[i], "--qsa-context"))
                check(!setenv("MODELC_QSA_CONTEXT", argv[i + 1], 1), "--qsa-context: cannot set the indexed context");
            else if (!strcmp(argv[i], "--dflash") && !dflash) dflash = argv[i + 1];
            else if (!strcmp(argv[i], "--expert-order") && !expert_order) expert_order = argv[i + 1];
            else if (!strcmp(argv[i], "--draft-routes") && !draft_routes) draft_routes = argv[i + 1];
            else if (!strcmp(argv[i], "--dflash-format") && !compact) {
                const char *format = argv[i + 1];
                compact = !strcmp(format, "q4") ? 4 : !strcmp(format, "q3") ? 3 : !strcmp(format, "ternary") ? 2 : !strcmp(format, "mixed") ? 1 : 0;
                check(compact, "--dflash-format: expected q4, q3, ternary or mixed");
            } else if (!strcmp(argv[i], "--hyper") && !strcmp(argv[i + 1], "mixed")) mixed_hyper = true;
            else if (!strcmp(argv[i], "--qsa-weights")) qsa_weights = argv[i + 1];
            else return usage(false);
        }
        check(!draft_routes || dflash, "--draft-routes requires --dflash");
        check(!compact || dflash, "--dflash-format requires --dflash");
        run_link_stages(argv[2], argv[3], argv[4], argv[5], cpu, domains, qsa_weights, dflash, mixed_hyper, compact, draft_routes, expert_order);
        return 0;
    }
    if (!strcmp(argv[1], "link")) {
        if (argc != 5 && (argc != 7 || strcmp(argv[5], "--target"))) return usage(false);
        struct target target;
        if (argc == 7) target_for_link(&target, argv[6]);
        emit_binary(argv[2], argv[3], argv[4], argc == 7 ? target.cpu : "native");
        return 0;
    }
    return usage(false);
}
