#include "eval.h"
#include "bench.h"

#include <CommonCrypto/CommonDigest.h>
#include <ctype.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <libkern/OSByteOrder.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <mach-o/loader.h>
#include <mach-o/nlist.h>
#include <math.h>
#include <stddef.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <sys/utsname.h>
#include <unistd.h>

#include "../common/json.h"
#include "../common/util.h"
#include "../frontend/corpus.h"
#include "../frontend/hybrid.h"

const char *const panel_names[PANELS] = {"heldout", "second_test", "audit"};
const char *const language_names[LANGUAGES] = {"en", "it", "code", "math", "reasoning"};
static const char *const gate_splits[LANGUAGES] = {"test", "train", "test", "test", "test"};
static const size_t gate_from[LANGUAGES] = {32768, 0, 16384, 16384, 16384};  // past the search panels

unsigned languages_default(const struct model *m)
{
    return m->experts ? (1u << LANGUAGES) - 1 : (1u << LANGUAGES_PROSE) - 1;
}

unsigned languages_served(const struct model *m, unsigned selected)
{
    const unsigned defaults = languages_default(m), prose = (1u << LANGUAGES_PROSE) - 1;
    return selected ? selected | (defaults & ~prose) : defaults;
}

const char *gaps_text(const double *gap, unsigned mask)
{
    static char text[256];
    size_t n = 0;
    text[0] = 0;
    for (int lang = 0; lang < LANGUAGES; ++lang)
        if (mask >> lang & 1)
            n += (size_t)snprintf(text + n, sizeof(text) - n, "%s%s %+.2f%%", n ? ", " : "", lang < LANGUAGES_PROSE ?
                                  (lang ? "IT" : "EN") : language_names[lang], 100 * expm1(gap[lang]));
    return text;
}

// The search panels' rows: PANELS x PANEL_ROWS rows of PANEL_LENGTH spread evenly over the first SEARCH_SPAN tokens of
// the test split (English: below the gate rows; Italian: its whole test split, 15,506 tokens; the gate's Italian rows
// come from train), panel by panel. With 2 rows per panel (3,072 tokens per language) the search panels read Italian
// 0.8-1.6% under the gate panel on the 0.5B, and the size loop settled on widths the native gate failed. Code, math and
// reasoning: the first 16,384 tokens of their test splits, the gate rows after them.
static const size_t search_span[LANGUAGES] = {32768, 15506, 16384, 16384, 16384};

// count: the split's tokens; a tokenizer that packs the split into fewer tokens than the span spreads the rows over them.
static size_t start(int panel, int lang, int k, size_t count)
{
    const size_t span = count < search_span[lang] ? count : search_span[lang];
    const size_t rows = PANELS * PANEL_ROWS, step = (span - PANEL_LENGTH) / (rows - 1);
    return ((size_t)panel * PANEL_ROWS + k) * step;
}

// Gate rows spread evenly over the rest of the split, so they come from many documents.
static size_t gate_step(int lang, size_t count)
{
    return (count - gate_from[lang] - PANEL_LENGTH) / (GATE_ROWS - 1);
}

bool gate_near(int lang, const char *split, size_t count, size_t first, size_t length, size_t margin)
{
    if (strcmp(split, gate_splits[lang])) return false;
    for (size_t k = 0; k < GATE_ROWS; ++k) {
        const size_t start = gate_from[lang] + k * gate_step(lang, count);
        if (first < start + PANEL_LENGTH + margin && start < first + length + margin) return true;
    }
    return false;
}

static void panels_open_mode(struct panels *p, struct tokenizer *t, const char *corpora, unsigned mask, bool with_gate)
{
    memset(p, 0, sizeof(*p));
    p->mask = mask;
    for (int lang = 0; lang < LANGUAGES; ++lang) {
        if (!(mask >> lang & 1)) continue;
        p->ids[lang] = corpus_tokens(t, corpora, language_names[lang], "test", p->count + lang);
        check(p->count[lang] >= PANEL_LENGTH, "eval: %s test corpus too short", language_names[lang]);
        for (int panel = 0; panel < PANELS; ++panel)
            for (int k = 0; k < PANEL_ROWS; ++k)
                check(start(panel, lang, k, p->count[lang]) + PANEL_LENGTH <= p->count[lang], "eval: %s test corpus too short",
                      language_names[lang]);
        if (!with_gate) continue;
        size_t count = p->count[lang];
        uint32_t *ids = strcmp(gate_splits[lang], "test") ? corpus_tokens(t, corpora, language_names[lang], gate_splits[lang], &count)
                                                          : p->ids[lang];
        check(gate_from[lang] + GATE_ROWS * PANEL_LENGTH <= count, "eval: %s %s corpus too short for the gate panel",
              language_names[lang], gate_splits[lang]);
        const size_t step = gate_step(lang, count);
        p->gate[lang] = checked_malloc(GATE_ROWS * PANEL_LENGTH * sizeof(uint32_t));
        for (size_t k = 0; k < GATE_ROWS; ++k)
            memcpy(p->gate[lang] + k * PANEL_LENGTH, ids + gate_from[lang] + k * step, PANEL_LENGTH * sizeof(uint32_t));
        if (ids != p->ids[lang]) free(ids);
    }
    tokenizer_close(t);
}

void panels_open(struct panels *p, const char *directory, const char *corpora, unsigned mask)
{
    panels_open_mode(p, tokenizer_open(directory), corpora, mask, true);
}

void panels_open_search(struct panels *p, const char *directory, const char *corpora, unsigned mask)
{
    panels_open_mode(p, tokenizer_open(directory), corpora, mask, false);
}

void panels_open_model(struct panels *p, const struct model *model, const char *corpora, unsigned mask, bool with_gate)
{
    panels_open_mode(p, tokenizer_open_model(model), corpora, mask, with_gate);
}

static bool gate_id_row(char *line, uint32_t *ids, uint32_t vocabulary)
{
    char *end = strchr(line, '\n');
    if (!end) return false;
    *end = '\0';
    char *at = line;
    for (unsigned column = 0; column <= PANEL_LENGTH; ++column) {
        while (isspace((unsigned char)*at)) ++at;
        if (!isdigit((unsigned char)*at)) return false;
        const unsigned long token = strtoul(at, &end, 10);
        if (*end && !isspace((unsigned char)*end)) return false;
        if (column ? token >= vocabulary : token != PANEL_LENGTH) return false;
        if (column) ids[column - 1] = (uint32_t)token;
        at = end;
    }
    while (isspace((unsigned char)*at)) ++at;
    return !*at;
}

void panels_open_gate_ids(struct panels *p, const char *directory, unsigned mask, uint32_t vocabulary)
{
    memset(p, 0, sizeof(*p));
    p->mask = mask;
    for (unsigned lang = 0; lang < LANGUAGES; ++lang) {
        if (!(mask >> lang & 1)) continue;
        char name[32], line[(PANEL_LENGTH + 1) * 12 + 2];
        snprintf(name, sizeof(name), "%s.ids", language_names[lang]);
        char *path = path_join(directory, name);
        FILE *file = fopen(path, "r");
        check(file, "gate: cannot open %s", path);
        p->gate[lang] = checked_malloc(GATE_ROWS * PANEL_LENGTH * sizeof(uint32_t));
        for (size_t row = 0; row < GATE_ROWS; ++row)
            check(fgets(line, sizeof(line), file) && gate_id_row(line, p->gate[lang] + row * PANEL_LENGTH, vocabulary),
                  "gate: %s row %zu must contain %d and exactly %d in-vocabulary IDs", path, row + 1, PANEL_LENGTH, PANEL_LENGTH);
        check(fgetc(file) == EOF && !ferror(file), "gate: %s must have exactly %d rows", path, GATE_ROWS);
        check(!fclose(file), "gate: cannot close %s", path);
        free(path);
    }
}

void panels_close(struct panels *p)
{
    for (int lang = 0; lang < LANGUAGES; ++lang) free(p->ids[lang]), free(p->gate[lang]);
    free(p->top), free(p->logp);
    memset(p, 0, sizeof(*p));
}

static const uint32_t *row(const struct panels *p, int panel, int lang, int k)
{
    return p->ids[lang] + start(panel, lang, k, p->count[lang]);
}

static uint32_t *panel_ids(const struct panels *p, size_t *rows)
{
    *rows = PANELS * PANEL_ROWS * (size_t)__builtin_popcount(p->mask);
    uint32_t *ids = checked_malloc(*rows * PANEL_LENGTH * sizeof(uint32_t));
    for (int panel = 0, i = 0; panel < PANELS; ++panel)
        for (int lang = 0; lang < LANGUAGES; ++lang)
            for (int k = 0; p->mask >> lang & 1 && k < PANEL_ROWS; ++k, ++i)
                memcpy(ids + i * PANEL_LENGTH, row(p, panel, lang, k), PANEL_LENGTH * sizeof(uint32_t));
    return ids;
}

void readout_mask_sha256(const bool *keep, uint32_t readout, char digest[65])
{
    // Hash one byte per scored token ID. Exclude padding beyond the readout, and normalize NULL to all ones.
    const uint32_t header[] = {OSSwapHostToLittleInt32(SEARCH_COHORT_VERSION), OSSwapHostToLittleInt32(readout)};
    uint8_t *mask = checked_malloc(sizeof(header) + (size_t)readout);
    memcpy(mask, header, sizeof(header));
    for (size_t i = 0; i < readout; ++i) mask[sizeof(header) + i] = !keep || keep[i];
    sha256_bytes(mask, sizeof(header) + (size_t)readout, digest);
    free(mask);
}

void search_cohort_from_rows(struct rows ids, unsigned domains, const bool *keep, uint32_t readout, struct search_cohort *cohort)
{
    check(!(domains >> LANGUAGES) && ids.length == PANEL_LENGTH &&
          ids.count == PANELS * PANEL_ROWS * (size_t)__builtin_popcount(domains), "eval: invalid search cohort geometry");
    // Both headers are little-endian uint32 words. Input IDs follow in panel, domain, row, token order.
    const uint32_t shape[] = {SEARCH_COHORT_VERSION, PANELS, LANGUAGES, PANEL_ROWS, PANEL_LENGTH, domains, (uint32_t)ids.count};
    const size_t n = ids.count * PANEL_LENGTH, words = sizeof(shape) / sizeof(*shape);
    uint32_t *encoded = checked_malloc((words + n) * sizeof(*encoded));
    for (size_t i = 0; i < words; ++i) encoded[i] = OSSwapHostToLittleInt32(shape[i]);
    for (size_t i = 0; i < n; ++i) encoded[words + i] = OSSwapHostToLittleInt32(ids.ids[i]);
    sha256_bytes((const uint8_t *)encoded, (words + n) * sizeof(*encoded), cohort->ids);
    free(encoded);

    readout_mask_sha256(keep, readout, cohort->readout_mask);
}

void search_cohort_hash(const struct panels *p, uint32_t readout, struct search_cohort *cohort)
{
    size_t rows;
    uint32_t *ids = panel_ids(p, &rows);
    search_cohort_from_rows((struct rows){ids, rows, PANEL_LENGTH}, p->mask, p->keep, readout, cohort);
    free(ids);
}

static void workload_start(CC_SHA256_CTX *sha, unsigned kind, size_t rows, size_t length, unsigned domains)
{
    uint64_t shape[] = {WORKLOAD_COHORT_VERSION, kind, rows, length, domains};
    for (size_t i = 0; i < sizeof(shape) / sizeof(*shape); ++i) shape[i] = OSSwapHostToLittleInt64(shape[i]);
    CC_SHA256_Init(sha);
    CC_SHA256_Update(sha, shape, sizeof(shape));
}

static void workload_ids(CC_SHA256_CTX *sha, const uint32_t *ids, size_t count)
{
    uint32_t words[1024];
    const size_t chunk = sizeof(words) / sizeof(*words);
    while (count) {
        const size_t n = count < chunk ? count : chunk;
        for (size_t i = 0; i < n; ++i) words[i] = OSSwapHostToLittleInt32(ids[i]);
        CC_SHA256_Update(sha, words, (CC_LONG)(n * sizeof(*words)));
        ids += n, count -= n;
    }
}

static void workload_digest(CC_SHA256_CTX *sha, char hex[65])
{
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, sha);
    for (size_t i = 0; i < sizeof(digest); ++i) snprintf(hex + 2 * i, 3, "%02x", digest[i]);
}

void workload_cohort_hash(const struct panels *p, struct rows calibration, const uint8_t *language, struct workload_cohorts *cohorts)
{
    CC_SHA256_CTX sha;
    check(!calibration.count || calibration.length <= SIZE_MAX / calibration.count, "calibration row geometry overflows");
    // LE64 version, kind, rows, tokens per row and label flag/domain mask. LE32 IDs and then any calibration labels.
    workload_start(&sha, 1, calibration.count, calibration.length, language != NULL);
    workload_ids(&sha, calibration.ids, calibration.count * calibration.length);
    if (language)
        for (size_t at = 0; at < calibration.count;) {
            const size_t n = calibration.count - at < (1u << 28) ? calibration.count - at : 1u << 28;
            CC_SHA256_Update(&sha, language + at, (CC_LONG)n);
            at += n;
        }
    workload_digest(&sha, cohorts->calibration);

    cohorts->gate[0] = '\0';
    if (!p->mask) return;
    workload_start(&sha, 2, GATE_ROWS, PANEL_LENGTH, p->mask);
    for (unsigned l = 0; l < LANGUAGES; ++l)
        if (p->mask >> l & 1) {
            if (!p->gate[l]) return;
            workload_ids(&sha, p->gate[l], GATE_ROWS * PANEL_LENGTH);
        }
    workload_digest(&sha, cohorts->gate);
}

static size_t search_top_count(size_t rows) { return rows * (PANEL_LENGTH - 1) * REFERENCE_TOP; }

static void quality_rows(struct quality *q, struct panels *p, const struct reference *reference, const struct reference *model,
                         const uint32_t *ids, size_t rows)
{
    const size_t top = search_top_count(rows);
    q->mask = p->mask;
    struct score *a = reference ? checked_malloc(rows * sizeof(*a)) : NULL;
    struct score *b = model ? checked_malloc(rows * sizeof(*b)) : NULL;
    if (reference) {
        if (!p->top) p->top = checked_malloc(top * sizeof(uint32_t)), p->logp = checked_malloc(top * sizeof(float));
        reference_score_rows(reference, ids, rows, PANEL_LENGTH, a, p->top, p->logp);
    }
    if (model) reference_score_kept(model, ids, rows, PANEL_LENGTH, b, p->top, p->logp, p->keep);
    for (int panel = 0, i = 0; panel < PANELS; ++panel)
        for (int lang = 0; lang < LANGUAGES; ++lang) {
            if (!(p->mask >> lang & 1)) continue;
            if (reference) q->nll[panel][lang][0] = q->tokens[panel][lang] = 0;
            if (model) q->nll[panel][lang][1] = q->kl[panel][lang] = 0;
            for (int k = 0; k < PANEL_ROWS; ++k, ++i) {
                if (reference) q->nll[panel][lang][0] += a[i].nll, q->tokens[panel][lang] += a[i].tokens;
                if (model) q->nll[panel][lang][1] += b[i].nll, q->kl[panel][lang] += b[i].kl;
            }
        }
    free(a), free(b);
    timers_report("panels");
}

// Every search-panel row, layer-major (reference_score_rows), then the totals added row by row in panel order.
void quality_score(struct quality *q, struct panels *p, const struct reference *reference, const struct reference *model)
{
    size_t rows;
    uint32_t *ids = panel_ids(p, &rows);
    quality_rows(q, p, reference, model, ids, rows);
    free(ids);
}

extern const char modelc_reference_id[65] __attribute__((weak_import));

static bool fits(size_t size, uint64_t offset, uint64_t length)
{
    return offset <= size && length <= size - offset;
}

// Read the producer's exact compiled reference ID from the authenticated file image, without loading its code.
void producer_reference_id(const char *pinned, char id[65])
{
    static const char hex[] = "0123456789abcdef", name[] = "_modelc_reference_id";
    check(strspn(pinned, hex) == 64 && pinned[64] == ':' && pinned[65] == '/',
          "reference cache: expected SHA256:/absolute/path/to/producer");
    const char *path = pinned + 65;
    const int fd = open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
    struct stat status;
    check(fd >= 0 && !fstat(fd, &status) && S_ISREG(status.st_mode) && status.st_size >= (off_t)sizeof(struct mach_header_64),
          "reference cache producer: expected a regular Mach-O executable at %s", path);
    FILE *f = fdopen(fd, "rb");
    check(f, "reference cache producer: cannot open %s", path);
    const size_t size = (size_t)status.st_size;
    uint8_t *image = checked_malloc(size);
    check(fread(image, 1, size, f) == size && fgetc(f) == EOF && !ferror(f) && !fclose(f),
          "reference cache producer: cannot read %s", path);
    char digest[65];
    sha256_bytes(image, size, digest);
    check(!memcmp(pinned, digest, 64), "reference cache producer: SHA-256 mismatch for %s", path);

    struct mach_header_64 header;
    memcpy(&header, image, sizeof(header));
    check(header.magic == MH_MAGIC_64 && header.cputype == CPU_TYPE_ARM64 && header.filetype == MH_EXECUTE
          && fits(size, sizeof(header), header.sizeofcmds), "reference cache producer: invalid arm64 Mach-O at %s", path);
    struct symtab_command symbols = {0};
    struct section_64 constants = {0};
    size_t sections = 0, constant_section = 0, at = sizeof(header), end = sizeof(header) + (size_t)header.sizeofcmds;
    for (unsigned i = 0; i < header.ncmds; ++i) {
        struct load_command c;
        check(fits(end, at, sizeof(c)), "reference cache producer: truncated load command in %s", path);
        memcpy(&c, image + at, sizeof(c));
        check(c.cmdsize >= sizeof(c) && fits(end, at, c.cmdsize), "reference cache producer: invalid load command in %s", path);
        if (c.cmd == LC_SYMTAB) {
            check(!symbols.cmd && c.cmdsize >= sizeof(symbols), "reference cache producer: invalid symbol table in %s", path);
            memcpy(&symbols, image + at, sizeof(symbols));
        } else if (c.cmd == LC_SEGMENT_64) {
            struct segment_command_64 s;
            check(c.cmdsize >= sizeof(s), "reference cache producer: invalid segment in %s", path);
            memcpy(&s, image + at, sizeof(s));
            check(s.nsects <= (c.cmdsize - sizeof(s)) / sizeof(struct section_64),
                  "reference cache producer: invalid section table in %s", path);
            if (!strncmp(s.segname, "__TEXT", sizeof(s.segname)))
                for (unsigned j = 0; j < s.nsects; ++j) {
                    struct section_64 section;
                    memcpy(&section, image + at + sizeof(s) + j * sizeof(section), sizeof(section));
                    if (strncmp(section.sectname, "__const", sizeof(section.sectname))) continue;
                    check(!constant_section && fits(size, section.offset, section.size),
                          "reference cache producer: invalid constant section in %s", path);
                    constants = section, constant_section = sections + j + 1;
                }
            sections += s.nsects;
        }
        at += c.cmdsize;
    }
    check(at == end && constant_section && symbols.cmd && fits(size, symbols.stroff, symbols.strsize)
          && fits(size, symbols.symoff, (uint64_t)symbols.nsyms * sizeof(struct nlist_64)),
          "reference cache producer: missing or invalid symbol data in %s", path);
    bool found = false;
    for (unsigned i = 0; i < symbols.nsyms; ++i) {
        struct nlist_64 symbol;
        memcpy(&symbol, image + symbols.symoff + (size_t)i * sizeof(symbol), sizeof(symbol));
        const uint32_t index = symbol.n_un.n_strx;
        if ((symbol.n_type & (N_STAB | N_TYPE | N_EXT)) != (N_SECT | N_EXT) || symbol.n_sect != constant_section
            || !fits(symbols.strsize, index, sizeof(name)) || memcmp(image + symbols.stroff + index, name, sizeof(name))) continue;
        check(!found && symbol.n_value >= constants.addr && fits(constants.size, symbol.n_value - constants.addr, 65),
              "reference cache producer: invalid %s in %s", name, path);
        memcpy(id, image + constants.offset + (symbol.n_value - constants.addr), 65);
        check(id[64] == '\0' && strspn(id, hex) == 64, "reference cache producer: invalid reference ID in %s", path);
        found = true;
    }
    check(found, "reference cache producer: %s has no compiled reference ID", path);
    free(image);
}

bool local_reference_id(char id[65])
{
    char executable[PATH_MAX];
    uint32_t size = sizeof(executable);
    if (modelc_reference_id) memcpy(id, modelc_reference_id, 65);
    else {
        if (_NSGetExecutablePath(executable, &size)) return false;
        sha256_file(executable, id);
    }
    return true;
}

// The build UUID of the loaded library that defines symbol.
static bool library_uuid(const char *symbol, char text[33])
{
    Dl_info image;
    const void *address = dlsym(RTLD_DEFAULT, symbol);
    if (!address || !dladdr(address, &image)) return false;
    const struct mach_header_64 *header = image.dli_fbase;
    const struct load_command *c = (const struct load_command *)(header + 1);
    for (uint32_t i = 0; i < header->ncmds; ++i, c = (const struct load_command *)((const char *)c + c->cmdsize))
        if (c->cmd == LC_UUID) {
            const uint8_t *uuid = ((const struct uuid_command *)c)->uuid;
            for (unsigned b = 0; b < 16; ++b) snprintf(text + 2 * b, 3, "%02x", uuid[b]);
            return true;
        }
    return false;
}

enum { REFERENCE_VARIABLES = 4 };

// What outside this executable identifies its numbers.
// SETTINGS_TEACHER, the reference's own forward and scores: the CPU family (Accelerate picks its kernels by it) and the
// builds of BLAS and libm, the only system code that computes them. A call into another library must be added here. The
// kernel version changes with every OS update and cost hours of teacher for the same bits.
// SETTINGS_SYSTEM, for the caches and stages of other files, which also cover the sensitivity search (vDSP, vForce) and
// scores of native binaries: the whole OS version, and the CPU family in place of the host name, which follows the
// network. SETTINGS_LEGACY: the whole uname, as in records written before 2026-12-27; also when a part of the others
// cannot be identified.
enum settings { SETTINGS_TEACHER, SETTINGS_SYSTEM, SETTINGS_LEGACY };

static bool reference_settings(struct utsname *host, char (*environment)[65], enum settings scope)
{
    memset(host, 0, sizeof(*host));
    if (uname(host)) return false;
    uint32_t family;
    size_t size = sizeof(family);
    char blas[33], libm[33];
    if (scope != SETTINGS_LEGACY && !sysctlbyname("hw.cpufamily", &family, &size, NULL, 0) && size == sizeof(family) &&
        library_uuid("cblas_sgemm", blas) && library_uuid("expf", libm)) {
        memset(host->nodename, 0, sizeof(host->nodename));
        snprintf(host->nodename, sizeof(host->nodename), "cpu %08x", family);
        if (scope == SETTINGS_TEACHER) {
            memset(host->release, 0, sizeof(host->release));
            memset(host->version, 0, sizeof(host->version));
            snprintf(host->version, sizeof(host->version), "blas %s libm %s", blas, libm);
        }
    }
    static const char *const variables[REFERENCE_VARIABLES] = {
        "MODELC_ROPE_SCALING", "MODELC_THREADS", "VECLIB_MAXIMUM_THREADS", "VECLIB_NUM_THREADS"
    };
    for (size_t i = 0; i < REFERENCE_VARIABLES; ++i) {
        const char *value = getenv(variables[i]);
        sha256_bytes((const uint8_t *)(value ? value : ""), value ? strlen(value) + 1 : 0, environment[i]);
    }
    return true;
}

static void reference_index_context(char id[65])
{
    const char *context = getenv("MODELC_QSA_CONTEXT");
    if (!context) return;
    char indexed[128];
    const int size = snprintf(indexed, sizeof(indexed), "%s:qsa-v1:%s", id, context);
    check(size > 0 && (size_t)size < sizeof(indexed), "reference: invalid sparse attention context identity");
    sha256_bytes((const uint8_t *)indexed, (size_t)size, id);
}

bool reference_settings_id(char id[65])
{
    struct utsname host;
    char environment[REFERENCE_VARIABLES][65];
    uint8_t bytes[sizeof(host) + sizeof(environment)];
    if (!reference_settings(&host, environment, SETTINGS_SYSTEM)) return false;
    memcpy(bytes, &host, sizeof(host));
    memcpy(bytes + sizeof(host), environment, sizeof(environment));
    sha256_bytes(bytes, sizeof(bytes), id);
    reference_index_context(id);
    return true;
}

static bool reference_key(const struct reference *r, const struct panels *p, const struct gate_source_identity *source,
                          struct rows ids, const char *producer, bool legacy, char key[65])
{
    struct utsname host;
    char inputs[4 + REFERENCE_VARIABLES][65];
    if (!reference_settings(&host, inputs + 4, legacy ? SETTINGS_LEGACY : SETTINGS_TEACHER)) return false;
    const struct model *m = r->model;
    const unsigned metadata[] = {1, PANELS, LANGUAGES, PANEL_LENGTH, PANEL_ROWS, REFERENCE_TOP, p->mask, m->layers, m->vocab,
                                 m->composition->loop.passes, r->mapped, sizeof(struct quality)};
    if (source->config) memcpy(inputs[0], source->config, sizeof(inputs[0]));
    else {
        char *config = model_config_path(m->directory);
        sha256_file(config, inputs[0]);
        free(config);
    }
    if (producer) producer_reference_id(producer, inputs[1]);
    else if (!local_reference_id(inputs[1])) return false;
    sha256_bytes((const uint8_t *)ids.ids, ids.count * ids.length * sizeof(*ids.ids), inputs[2]);
    if (r->folds) sha256_bytes((const uint8_t *)r->folds, m->layers * 2 * sizeof(*r->folds), inputs[3]);
    else memset(inputs[3], 0, sizeof(inputs[3]));
    const size_t fixed = sizeof(metadata) + sizeof(host) + sizeof(inputs);
    check(source->files <= (SIZE_MAX - fixed) / sizeof(*source->checkpoint), "eval: too many source shards");
    const size_t files = source->files * sizeof(*source->checkpoint);
    uint8_t *bytes = checked_malloc(fixed + files);
    memcpy(bytes, metadata, sizeof(metadata));
    memcpy(bytes + sizeof(metadata), &host, sizeof(host));
    memcpy(bytes + sizeof(metadata) + sizeof(host), inputs, sizeof(inputs));
    if (files) memcpy(bytes + fixed, source->checkpoint, files);
    sha256_bytes(bytes, fixed + files, key);
    if (m->composition->indexed_attention) reference_index_context(key);
    free(bytes);
    return true;
}

struct search_record { char key[65], quality[65], top[65], logp[65]; };
struct search_scores { double nll[PANELS][LANGUAGES], tokens[PANELS][LANGUAGES]; };

static void search_checksums(struct search_record *record, const struct search_scores *scores, const struct panels *p, size_t count)
{
    sha256_bytes((const uint8_t *)scores, sizeof(*scores), record->quality);
    sha256_bytes((const uint8_t *)p->top, count * sizeof(*p->top), record->top);
    sha256_bytes((const uint8_t *)p->logp, count * sizeof(*p->logp), record->logp);
}

void quality_reference_cached(struct quality *q, struct panels *p, const struct reference *r, const char (*checkpoint)[65],
                              const char *directory)
{
    size_t rows;
    uint32_t *ids = panel_ids(p, &rows);
    const size_t count = search_top_count(rows);
    struct search_record expected, stored;
    const char *producer = getenv("MODELC_REFERENCE_CACHE_FROM");
    const struct gate_source_identity source = {.checkpoint = checkpoint, .files = r->model->file_count};
    const struct rows input = {ids, rows, PANEL_LENGTH};
    if (!reference_key(r, p, &source, input, producer, false, expected.key)) {
        check(!producer, "reference cache: cannot identify the original search rows");
        quality_rows(q, p, r, NULL, ids, rows);
        free(ids);
        return;
    }
    char *path = checked_malloc(strlen(directory) + sizeof("/search-.bin.XXXXXX") + 64);
    sprintf(path, "%s/search-%s.bin", directory, expected.key);
    // A pinned producer can predate the narrower key.
    if (producer && access(path, F_OK) && reference_key(r, p, &source, input, producer, true, expected.key))
        sprintf(path, "%s/search-%s.bin", directory, expected.key);
    const int fd = open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
    FILE *f = fd >= 0 ? fdopen(fd, "rb") : NULL;
    bool cached = false;
    struct search_scores scores = {0};
    if (f) {
        struct stat st;
        const size_t bytes = sizeof(stored) + sizeof(scores) + count * (sizeof(*p->top) + sizeof(*p->logp));
        if (!fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_size == (off_t)bytes && fread(&stored, sizeof(stored), 1, f) == 1 &&
            !memcmp(stored.key, expected.key, sizeof(stored.key))) {
            if (!p->top) p->top = checked_malloc(count * sizeof(*p->top)), p->logp = checked_malloc(count * sizeof(*p->logp));
            if (fread(&scores, sizeof(scores), 1, f) == 1 &&
                fread(p->top, sizeof(*p->top), count, f) == count && fread(p->logp, sizeof(*p->logp), count, f) == count) {
                search_checksums(&expected, &scores, p, count);
                cached = !memcmp(&stored, &expected, sizeof(stored));
            }
        }
        fclose(f);
    } else if (fd >= 0) close(fd);
    check(!producer || cached, "reference cache: pinned search record missing or invalid: %s", path);
    if (cached) {
        q->mask = p->mask;
        for (int panel = 0; panel < PANELS; ++panel)
            for (int lang = 0; lang < LANGUAGES; ++lang)
                if (p->mask >> lang & 1)
                    q->nll[panel][lang][0] = scores.nll[panel][lang], q->tokens[panel][lang] = scores.tokens[panel][lang];
        if (producer) fprintf(stderr, "compile: reused reference search panels from producer %.64s\n", producer);
        else fprintf(stderr, "compile: reused reference search panels\n");
    } else {
        quality_rows(q, p, r, NULL, ids, rows);
        for (int panel = 0; panel < PANELS; ++panel)
            for (int lang = 0; lang < LANGUAGES; ++lang)
                if (p->mask >> lang & 1)
                    scores.nll[panel][lang] = q->nll[panel][lang][0], scores.tokens[panel][lang] = q->tokens[panel][lang];
                else scores.nll[panel][lang] = scores.tokens[panel][lang] = 0;
        search_checksums(&expected, &scores, p, count);
        const size_t end = strlen(path);
        strcat(path, ".XXXXXX");
        const int output = mkstemp(path);
        f = output >= 0 ? fdopen(output, "wb") : NULL;
        if (f) {
            const bool written = fwrite(&expected, sizeof(expected), 1, f) == 1 && fwrite(&scores, sizeof(scores), 1, f) == 1 &&
                                 fwrite(p->top, sizeof(*p->top), count, f) == count && fwrite(p->logp, sizeof(*p->logp), count, f) == count &&
                                 fflush(f) == 0 && fsync(output) == 0;
            if (!fclose(f) && written) {
                char *destination = checked_strdup(path);
                destination[end] = '\0';
                rename(path, destination);
                free(destination);
            }
        } else if (output >= 0) close(output);
        if (output >= 0) unlink(path);
    }
    free(ids), free(path);
}

double quality_gap(const struct quality *q, int lang)
{
    double gap = 0, tokens = 0;
    for (int panel = 0; panel < PANELS; ++panel) gap += q->nll[panel][lang][1] - q->nll[panel][lang][0], tokens += q->tokens[panel][lang];
    return gap / tokens;
}

double quality_kl(const struct quality *q, int lang)
{
    double kl = 0, tokens = 0;
    for (int panel = 0; panel < PANELS; ++panel) kl += q->kl[panel][lang], tokens += q->tokens[panel][lang];
    return kl / tokens;
}

static void write_rows_to(FILE *f, const uint32_t *rows, size_t count)
{
    for (size_t k = 0; k < count; ++k) {
        fprintf(f, "%d", PANEL_LENGTH);
        for (int i = 0; i < PANEL_LENGTH; ++i) fprintf(f, " %u", rows[k * PANEL_LENGTH + i]);
        fputc('\n', f);
    }
}

static void write_rows(const char *work, const uint32_t *rows, size_t count)
{
    FILE *f = fopen(work, "w");
    check(f, "eval: cannot write %s", work);
    write_rows_to(f, rows, count);
    check(fclose(f) == 0, "eval: cannot write %s", work);
}

static void entry(FILE *out, int lang, bool first, double reference, double model, double tokens, double kl)
{
    fprintf(out, "%s\"%s\": {\"nll_reference\": %.6f, \"nll\": %.6f, \"tokens\": %.0f, \"delta_perplexity_pct\": %.3f",
            first ? "" : ", ", language_names[lang], reference / tokens, model / tokens, tokens,
            100 * expm1((model - reference) / tokens));
    if (kl > 0) fprintf(out, ", \"kl_nat\": %.6f", kl / tokens);
    fputc('}', out);
}

void quality_json(FILE *out, const struct quality *q)
{
    fputs("\"panels\": {", out);
    for (int panel = 0; panel < PANELS; ++panel) {
        fprintf(out, "%s\"%s\": {", panel ? ", " : "", panel_names[panel]);
        for (int lang = 0, first = 1; lang < LANGUAGES; ++lang)
            if (q->mask >> lang & 1)
                entry(out, lang, first, q->nll[panel][lang][0], q->nll[panel][lang][1], q->tokens[panel][lang], 0), first = 0;
        fputs("}", out);
    }
    fputs("},\n \"quality\": {", out);
    for (int lang = 0, first = 1; lang < LANGUAGES; ++lang) {
        if (!(q->mask >> lang & 1)) continue;
        double totals[4] = {0, 0, 0, 0};
        for (int panel = 0; panel < PANELS; ++panel)
            totals[0] += q->nll[panel][lang][0], totals[1] += q->nll[panel][lang][1], totals[2] += q->tokens[panel][lang],
            totals[3] += q->kl[panel][lang];
        entry(out, lang, first, totals[0], totals[1], totals[2], totals[3]), first = 0;
    }
    fputs("}", out);
}

static bool score_groups_independent(void)
{
    // Approximate expert skipping uses residency from earlier rows. Give each group fresh slots in that mode.
    const char *skip = getenv("MODEL_SKIP");
    if (!skip) skip = getenv("QWEN_SKIP");
    return !skip || !(strtof(skip, NULL) > 0);
}

// run_program and env look a name without a slash up on PATH, where the binary just linked in this directory is not.
static char *local_program(const char *binary)
{
    return strchr(binary, '/') ? checked_strdup(binary) : path_join(".", binary);
}

static void run_native_score(const char *binary, const char *work, size_t group, const char *top,
                             bool decode, size_t rows, char **output)
{
    const char *args[22] = {"/usr/bin/env", "-u", "MODELC_SCORE_GROUP_ROWS"};
    size_t i = 3;
    char row_setting[48];
    snprintf(row_setting, sizeof(row_setting), "MODELC_NATIVE_ROWS=%zu", rows);
    if (!top) args[i++] = "-u", args[i++] = "MODEL_SCORE_TOP";
    char top_setting[sizeof("MODEL_SCORE_TOP=") + (top ? strlen(top) : 0)], group_setting[48], memory[48];
    if (top) {
        args[i++] = "-u", args[i++] = "MODEL_SCORE_STEP";
        args[i++] = "-u", args[i++] = "QWEN_SCORE_STEP";
        snprintf(top_setting, sizeof(top_setting), "MODEL_SCORE_TOP=%s", top);
        args[i++] = top_setting;
    }
    if (group) {
        snprintf(group_setting, sizeof(group_setting), "MODELC_SCORE_GROUP_ROWS=%zu", group);
        args[i++] = group_setting;
    }
    args[i++] = row_setting;
    if (decode) args[i++] = "MODEL_SCORE_STEP=1";
    if (native_memory_setting(memory)) args[i++] = memory;
    char *program = local_program(binary);
    args[i++] = program;
    args[i] = "score";
    run_program(args, work, output);
    free(program);
}

void native_quality(struct quality *native, const struct quality *quality, const struct panels *p, const char *binary,
                    const char *work)
{
    *native = *quality;
    size_t rows;
    uint32_t *ids = panel_ids(p, &rows);
    const bool grouped = score_groups_independent();
    char *output = NULL;
    const char *line = NULL;
    if (grouped) {
        write_rows(work, ids, rows);
        run_native_score(binary, work, PANEL_ROWS, NULL, false, rows, &output);
        line = output;
    }
    size_t first = 0;
    for (int panel = 0; panel < PANELS; ++panel)
        for (int lang = 0; lang < LANGUAGES; ++lang) {
            if (!(p->mask >> lang & 1)) continue;
            if (!grouped) {
                free(output);
                write_rows(work, ids + first * PANEL_LENGTH, PANEL_ROWS);
                run_native_score(binary, work, 0, NULL, false, PANEL_ROWS, &output);
                line = output;
            }
            first += PANEL_ROWS;
            line = strstr(line, "SCORE ");
            double nll, tokens;
            check(line && sscanf(line, "SCORE %lf %lf", &nll, &tokens) == 2 && isfinite(nll) && nll >= 0 && tokens == quality->tokens[panel][lang],
                  "eval: incomplete native scores for panel %d, %s", panel, language_names[lang]);
            native->nll[panel][lang][1] = nll * tokens;
            ++line;
        }
    free(ids);
    free(output);
    remove(work);
}

static bool gate_record_read(int directory, const char *name, void *data, size_t bytes)
{
    const int fd = openat(directory, name, O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) return false;
    struct stat st;
    char stored[65], digest[65];
    FILE *f = fdopen(fd, "rb");
    if (!f) { close(fd); return false; }
    const bool read = !fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_size == (off_t)(bytes + sizeof(stored)) &&
                      fread(data, bytes, 1, f) == 1 && fread(stored, sizeof(stored), 1, f) == 1 && fgetc(f) == EOF && !ferror(f);
    fclose(f);
    if (!read) return false;
    sha256_bytes(data, bytes, digest);
    return !memcmp(stored, digest, sizeof(digest));
}

static void gate_record_write(int directory, const char *name, const void *data, size_t bytes)
{
    char temp[128], digest[65];
    uint64_t suffix;
    arc4random_buf(&suffix, sizeof(suffix));
    const int length = snprintf(temp, sizeof(temp), "%s.%016llx", name, (unsigned long long)suffix);
    check(length > 0 && (size_t)length < sizeof(temp), "gate: cache filename too long");
    const int fd = openat(directory, temp, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
    if (fd < 0) return;
    FILE *f = fdopen(fd, "wb");
    if (f) {
        sha256_bytes(data, bytes, digest);
        const bool written = fwrite(data, bytes, 1, f) == 1 && fwrite(digest, sizeof(digest), 1, f) == 1 &&
                             fflush(f) == 0 && fsync(fd) == 0;
        if (!fclose(f) && written) renameat(directory, temp, directory, name);
    } else close(fd);
    unlinkat(directory, temp, 0);
}

// A compact record contains one complete forward batch per served language, with scores, top IDs and log probabilities
// grouped by array so reference_score_rows can fill them directly. Its checksum covers the key and geometry too.
enum { GATE_PARTIAL_VERSION = 1, GATE_TOP = (PANEL_LENGTH - 1) * REFERENCE_TOP };
struct gate_partial {
    uint32_t version, mask, batch;
    char key[65];
    struct score scores[];
};

static void gate_ids(uint32_t *ids, const struct panels *p, const int *order, int n, size_t first, size_t rows)
{
    for (int i = 0; i < n; ++i)
        memcpy(ids + (size_t)i * rows * PANEL_LENGTH, p->gate[order[i]] + first * PANEL_LENGTH,
               rows * PANEL_LENGTH * sizeof(*ids));
}

static int gate_order(unsigned mask, int order[LANGUAGES])
{
    int n = 0;
    for (int lang = 0; lang < LANGUAGES; ++lang)
        if (mask >> lang & 1) order[n++] = lang;
    return n;
}

struct rows gate_teacher_rows(const struct panels *p)
{
    int order[LANGUAGES];
    const int n = gate_order(p->mask, order);
    check(n && !(p->mask >> LANGUAGES), "gate-teacher: expected a supported domain mask");
    for (int i = 0; i < n; ++i) check(p->gate[order[i]], "gate-teacher: missing rows for %s", language_names[order[i]]);
    const size_t count = (size_t)n * GATE_ROWS;
    uint32_t *ids = checked_malloc(count * PANEL_LENGTH * sizeof(*ids));
    gate_ids(ids, p, order, n, 0, GATE_ROWS);
    return (struct rows){ids, count, PANEL_LENGTH};
}

static void gate_place_scores(struct gate *g, const int *order, int n, size_t first, size_t rows, const struct score *a)
{
    uint32_t *top = g->top[0][0][0];
    float *logp = g->logp[0][0][0];
    // The returned rows are packed together. Move them backwards to make room for the original language gaps.
    for (int i = n - 1; i >= 0; --i) {
        const int lang = order[i];
        const size_t at = (size_t)i * rows;
        memmove(g->top[lang][first], top + at * GATE_TOP, rows * sizeof(g->top[lang][0]));
        memmove(g->logp[lang][first], logp + at * GATE_TOP, rows * sizeof(g->logp[lang][0]));
        for (size_t k = 0; k < rows; ++k) {
            g->nll[lang][first + k][GATE_REFERENCE] = a[at + k].nll;
            g->tokens[lang][first + k] = a[at + k].tokens;
        }
    }
    // Packed-output staging can leave duplicates in unserved languages.
    for (unsigned lang = 0; lang < LANGUAGES; ++lang)
        if (!(g->mask >> lang & 1)) memset(g->top[lang], 0, sizeof(g->top[lang])), memset(g->logp[lang], 0, sizeof(g->logp[lang]));
}

void gate_teacher_score_carry(struct gate *g, const struct panels *p, const struct reference *r, struct rows ids,
                              void (*read_carry)(void *, size_t, float *), void *context)
{
    int order[LANGUAGES];
    const int n = gate_order(p->mask, order);
    check(n && !(p->mask >> LANGUAGES) && ids.count == (size_t)n * GATE_ROWS && ids.length == PANEL_LENGTH && !p->keep,
          "gate-teacher: expected the complete original-reference cohort");
    memset(g, 0, sizeof(*g));
    g->mask = p->mask;
    struct score *scores = checked_malloc(ids.count * sizeof(*scores));
    reference_score_bound_carry(r, ids, read_carry, context, scores, g->top[0][0][0], g->logp[0][0][0], NULL);
    gate_place_scores(g, order, n, 0, GATE_ROWS, scores);
    free(scores);
}

static void gate_partial_into(struct gate *g, const struct gate_partial *part, const int *order, int n, size_t rows)
{
    const size_t count = (size_t)n * part->batch;
    const uint32_t *top = (const uint32_t *)(part->scores + count);
    const float *logp = (const float *)(top + count * GATE_TOP);
    for (int i = 0; i < n; ++i) {
        const int lang = order[i];
        const size_t at = (size_t)i * part->batch;
        for (size_t k = 0; k < rows; ++k) {
            g->nll[lang][k][GATE_REFERENCE] = part->scores[at + k].nll;
            g->tokens[lang][k] = part->scores[at + k].tokens;
        }
        memcpy(g->top[lang], top + at * GATE_TOP, rows * sizeof(g->top[lang][0]));
        memcpy(g->logp[lang], logp + at * GATE_TOP, rows * sizeof(g->logp[lang][0]));
    }
}

static void gate_names(const char *key, char full[96], char partial[96])
{
    snprintf(full, 96, "gate-%s.bin", key);
    snprintf(partial, 96, "gate-partial-%s.bin", key);
}

// The tokenizer file the checkpoint's token IDs come from, chosen as tokenizer_open does.
static void tokenizer_hash(const struct model *m, char digest[65])
{
    if (m->tokenizer_source) {
        memcpy(digest, m->tokenizer_source->assets[TOKENIZER_JSON].sha256, 65);
        return;
    }
    char *path = path_join(m->directory, tokenizer_asset_names[TOKENIZER_JSON]);
    if (!file_exists(path)) free(path), path = path_join(m->directory, "tekken.json");
    check(file_exists(path), "gate-teacher: %s has neither tokenizer.json nor tekken.json", m->directory);
    sha256_file(path, digest);
    free(path);
}

static struct gate_teacher gate_reference_mode(struct gate *g, const struct panels *p, const struct reference *reference,
                                               const char (*checkpoint)[65], const char *directory, bool sample)
{
    int order[LANGUAGES];
    const int n = gate_order(p->mask, order);
    const size_t batch = reference_score_batch(reference, PANEL_LENGTH - 1);
    const bool partial_ok = batch && batch < GATE_ROWS && GATE_ROWS % batch == 0;
    check(!sample || partial_ok, "eval: the gate sample must begin on a teacher batch boundary");
    // An identified checkpoint without a cache is an export: a missing tokenizer must stop it before hours of scoring.
    char tokenizer[65];
    if (checkpoint && !directory) tokenizer_hash(reference->model, tokenizer);
    uint32_t *ids = checked_malloc((size_t)n * GATE_ROWS * PANEL_LENGTH * sizeof(*ids));
    const size_t full_bytes = offsetof(struct gate, decode_rows);
    char key[65] = {0}, full[96] = "", partial[96] = "";
    const char *producer = getenv("MODELC_REFERENCE_CACHE_FROM");
    int cache = -1;
    if (directory) {
        gate_ids(ids, p, order, n, 0, GATE_ROWS);
        const struct gate_source_identity source = {.checkpoint = checkpoint, .files = reference->model->file_count};
        const struct rows input = {ids, (size_t)n * GATE_ROWS, PANEL_LENGTH};
        if (reference_key(reference, p, &source, input, producer, false, key)) {
            if (!producer) mkdir(directory, 0755);
            cache = open(directory, O_RDONLY | O_DIRECTORY | O_NOFOLLOW);
        }
        gate_names(key, full, partial);
        // A pinned producer can predate the narrower key.
        if (producer && cache >= 0 && faccessat(cache, full, F_OK, 0) && faccessat(cache, partial, F_OK, 0) &&
            reference_key(reference, p, &source, input, producer, true, key)) gate_names(key, full, partial);
    }
    check(!producer || key[0], "reference cache: cannot identify the original gate rows");
    if (cache >= 0 && gate_record_read(cache, full, g, full_bytes) && g->mask == p->mask) {
        g->decode_rows = 0;
        if (producer) fprintf(stderr, "compile: reused gate reference from producer %.64s\n", producer);
        else fprintf(stderr, "compile: reused gate reference\n");
        close(cache), free(ids);
        return (struct gate_teacher){"full_cache", 0};
    }
    check(!producer || sample, "reference cache: pinned gate record missing or invalid: %s/%s (full gate required)", directory, full);

    memset(g, 0, sizeof(*g));
    g->mask = p->mask;
    const size_t part_rows = partial_ok ? (size_t)n * batch : 0;
    const size_t top_count = part_rows * GATE_TOP;
    const size_t part_bytes = offsetof(struct gate_partial, scores) + part_rows * sizeof(struct score) +
                              top_count * (sizeof(uint32_t) + sizeof(float));
    struct gate_partial *part = partial_ok && (sample || cache >= 0) ? checked_malloc(part_bytes) : NULL;
    const bool hit = part && cache >= 0 && gate_record_read(cache, partial, part, part_bytes) &&
                     part->version == GATE_PARTIAL_VERSION && part->mask == p->mask && part->batch == batch &&
                     !memcmp(part->key, key, sizeof(key));
    check(!producer || hit, "reference cache: pinned gate record missing or invalid: %s/%s or %s", directory, full, partial);
    if (hit) {
        fprintf(stderr, "compile: reused gate reference batch (%zu/%u rows per language)", batch, GATE_ROWS);
        if (producer) fprintf(stderr, " from producer %.64s", producer);
        fputc('\n', stderr);
    }
    if (sample) {
        if (!hit) {
            memset(part, 0, part_bytes);
            part->version = GATE_PARTIAL_VERSION, part->mask = p->mask, part->batch = (uint32_t)batch;
            memcpy(part->key, key, sizeof(part->key));
            uint32_t *top = (uint32_t *)(part->scores + part_rows);
            float *logp = (float *)(top + top_count);
            gate_ids(ids, p, order, n, 0, batch);
            reference_score_rows(reference, ids, part_rows, PANEL_LENGTH, part->scores, top, logp);
            if (cache >= 0) gate_record_write(cache, partial, part, part_bytes);
        }
        gate_partial_into(g, part, order, n, 1);
        free(part), free(ids);
        if (cache >= 0) close(cache);
        return hit ? (struct gate_teacher){"partial_cache", 0} : (struct gate_teacher){"scored", batch};
    }

    if (!hit) free(part), part = NULL;
    const size_t first = hit ? batch : 0, rows = GATE_ROWS - first;
    gate_ids(ids, p, order, n, first, rows);
    struct score *a = checked_malloc((size_t)n * rows * sizeof(*a));
    reference_score_rows(reference, ids, (size_t)n * rows, PANEL_LENGTH, a, g->top[0][0][0], g->logp[0][0][0]);
    gate_place_scores(g, order, n, first, rows, a);
    if (hit) gate_partial_into(g, part, order, n, batch);
    free(part), free(ids), free(a);
    if (cache >= 0) {
        gate_record_write(cache, full, g, full_bytes);
        close(cache);
    }
    return (struct gate_teacher){hit ? "partial_cache" : "scored", rows};
}

struct gate_teacher gate_reference(struct gate *g, const struct panels *p, const struct reference *reference,
                                   const char (*checkpoint)[65], const char *directory)
{
    return gate_reference_mode(g, p, reference, checkpoint, directory, false);
}

struct gate_teacher gate_sample_reference(struct gate *g, const struct panels *p, const struct reference *reference,
                                          const char (*checkpoint)[65], const char *directory)
{
    return gate_reference_mode(g, p, reference, checkpoint, directory, true);
}

static bool teacher_write(FILE *file, CC_SHA256_CTX *sha, const void *data, size_t bytes)
{
    if (fwrite(data, 1, bytes, file) != bytes) return false;
    CC_SHA256_Update(sha, data, (CC_LONG)bytes);
    return true;
}

void checkpoint_index_hash(const struct model *m, char digest[65])
{
    // read_shards' order: model.safetensors[.index.json], else the consolidated pair (a params.json checkpoint).
    digest[0] = '\0';
    for (unsigned i = 0; i < 4 && !digest[0]; ++i) {
        static const char *const names[] = {"model.safetensors", "model.safetensors.index.json", "consolidated.safetensors",
                                            "consolidated.safetensors.index.json"};
        char *source = path_join(m->directory, names[i]);
        const bool found = file_exists(source);
        if (found && i % 2) sha256_file(source, digest);
        free(source);
        if (found) break;
    }
}

void gate_binding_json(FILE *out, const struct model *m, const char *binary, unsigned domains, size_t readout_rows,
                       const char *readout_mask)
{
    char *text, *program = local_program(binary);
    run_program((const char *const[]){program, "info", NULL}, NULL, &text);
    free(program);
    const char *error;
    struct json *info = json_parse(text, &error);
    check(info && info->type == JSON_OBJECT, "compile: invalid binary info: %s", error ? error : "expected an object");
    const char *mask = json_string(info, "readout_mask_sha256", "");
    if (*mask) {
        const double context = json_number(info, "context_limit", 0);
        check(context > 0 && context <= UINT32_MAX && context == floor(context) &&
              json_number(info, "vocab_size", 0) == m->composition->readout &&
              json_number(info, "readout_rows", 0) == readout_rows && !strcmp(mask, readout_mask),
              "compile: linked context or readout does not match the candidate");
        fprintf(out, ",\n \"gate_binding\": {\"version\":1,\"domain_mask\":%u,\"context_limit\":%u,"
                     "\"source_readout\":%u,\"prefill_rows\":%u,\"decode_rows\":%u,\"tokens_per_row\":%u,"
                     "\"reference_top\":%u}",
                domains, (unsigned)context, m->composition->readout, GATE_ROWS, DECODE_ROWS, PANEL_LENGTH, REFERENCE_TOP);
    }
    json_free(info);
    free(text);
}

void gate_teacher_export_source(const char *path, const struct gate *g, const struct panels *p, const struct reference *r,
                                const struct gate_source_identity *source, char digest[65])
{
    const struct model *m = r->model;
    const uint32_t readout = m->composition->readout;
    check(!getenv("MODELC_ROPE_SCALING"), "gate-teacher: the original reference requires MODELC_ROPE_SCALING to be unset");
    check(p->mask && g->mask == p->mask && !(p->mask >> LANGUAGES) && source->files && source->checkpoint &&
          source->config && source->index && source->tokenizer && source->codec &&
          readout && readout <= m->vocab && r->mapped && !r->packed && !r->folds && !p->keep,
          "gate-teacher: expected a complete original-checkpoint teacher");
    int order[LANGUAGES];
    const int n = gate_order(p->mask, order);
    for (int i = 0; i < n; ++i) {
        const int lang = order[i];
        for (unsigned row = 0; row < GATE_ROWS; ++row)
            check(g->tokens[lang][row] == PANEL_LENGTH - 1 && isfinite(g->nll[lang][row][GATE_REFERENCE]),
                  "gate-teacher: invalid or incomplete scores for %s", language_names[lang]);
    }
    const struct rows ids = gate_teacher_rows(p);
    char key[65], reference[65];
    check(reference_key(r, p, source, ids, NULL, false, key) && local_reference_id(reference),
          "gate-teacher: cannot identify the original teacher");
    free((void *)ids.ids);
    struct workload_cohorts cohorts;
    workload_cohort_hash(p, (struct rows){0}, NULL, &cohorts);
    char *manifest = NULL;
    size_t length;
    FILE *header = open_memstream(&manifest, &length);
    check(header, "gate-teacher: cannot allocate metadata");
    fprintf(header, "{\"format\":\"c2si-gate-teacher-v1\",\"gate_ids_sha256\":\"%s\","
                    "\"reference_key\":\"%s\",\"reference_id\":\"%s\",\"config_sha256\":\"%s\","
                    "\"index_sha256\":\"%s\",\"tokenizer_json_sha256\":\"%s\","
                    "\"tokenizer_fingerprint_sha256\":\"%s\",\"vocabulary\":%u,\"source_readout\":%u,"
                    "\"domain_mask\":%u,\"prefill_rows\":%u,\"decode_rows\":%u,\"tokens_per_row\":%u,"
                    "\"reference_top\":%u,\"reference_batch_rows\":%zu,\"checkpoint_sha256\":[",
            cohorts.gate, key, reference, source->config, source->index, source->tokenizer, source->codec, m->vocab, readout,
            p->mask, GATE_ROWS, DECODE_ROWS, PANEL_LENGTH, REFERENCE_TOP, reference_score_batch(r, PANEL_LENGTH - 1));
    for (size_t i = 0; i < source->files; ++i) fprintf(header, "%s\"%s\"", i ? "," : "", source->checkpoint[i]);
    fputs("]}\n", header);
    const bool rendered = !ferror(header);
    check(!fclose(header) && rendered && length <= UINT32_MAX, "gate-teacher: cannot render metadata");

    char *temp = checked_malloc(strlen(path) + sizeof(".XXXXXX"));
    sprintf(temp, "%s.XXXXXX", path);
    const int fd = mkstemp(temp);
    check(fd >= 0, "gate-teacher: cannot create %s: %s", temp, strerror(errno));
    FILE *file = fdopen(fd, "wb");
    CC_SHA256_CTX sha;
    CC_SHA256_Init(&sha);
    const uint32_t bytes = OSSwapHostToLittleInt32((uint32_t)length);
    bool ok = file && teacher_write(file, &sha, &bytes, sizeof(bytes)) && teacher_write(file, &sha, manifest, length);
    // Per served language in canonical order: IDs, FP64 NLLs and counts, then top IDs and FP32 log probabilities.
    // The target is little-endian arm64. Serialize only the teacher arrays, with no C struct padding.
    for (int i = 0; i < n && ok; ++i) {
        const int lang = order[i];
        double nll[GATE_ROWS];
        for (unsigned row = 0; row < GATE_ROWS; ++row) nll[row] = g->nll[lang][row][GATE_REFERENCE];
        ok = teacher_write(file, &sha, p->gate[lang], (size_t)GATE_ROWS * PANEL_LENGTH * sizeof(uint32_t)) &&
             teacher_write(file, &sha, nll, sizeof(nll)) &&
             teacher_write(file, &sha, g->tokens[lang], sizeof(g->tokens[lang])) &&
             teacher_write(file, &sha, g->top[lang], sizeof(g->top[lang])) &&
             teacher_write(file, &sha, g->logp[lang], sizeof(g->logp[lang]));
    }
    free(manifest);
    ok = ok && fflush(file) == 0 && fsync(fd) == 0;
    ok = (file ? fclose(file) : close(fd)) == 0 && ok;
    if (ok) ok = renamex_np(temp, path, RENAME_EXCL) == 0;
    if (!ok) {
        const int saved = errno;
        unlink(temp);
        check(false, "gate-teacher: cannot publish %s: %s", path, strerror(saved));
    }
    free(temp);
    workload_digest(&sha, digest);
}

void gate_teacher_export(const char *path, const struct gate *g, const struct panels *p, const struct reference *r,
                         const char (*checkpoint)[65], char digest[65])
{
    const struct model *m = r->model;
    char config[65], index[65], tokenizer[65];
    char *file = model_config_path(m->directory);
    sha256_file(file, config);
    free(file);
    checkpoint_index_hash(m, index);
    tokenizer_hash(m, tokenizer);
    const struct gate_source_identity source = {
        .checkpoint = checkpoint, .files = m->file_count, .config = config, .index = index, .tokenizer = tokenizer,
        .codec = m->tokenizer_source ? m->tokenizer_source->profile.fingerprint : ""
    };
    gate_teacher_export_source(path, g, p, r, &source, digest);
}

static size_t side_rows(const struct gate *g, int side)
{
    return side == GATE_DECODE ? g->decode_rows : GATE_ROWS;
}

// Match the input's language and row order in MODEL_SCORE_TOP. Its per-token ids and log-probabilities follow one header.
static void write_gate_inputs(const char *work, const char *top, const struct gate *g, const struct panels *p,
                              const int *languages, unsigned count, size_t first, size_t end)
{
    FILE *ids = fopen(work, "w"), *ref = fopen(top, "wb");
    check(ids && ref, "eval: cannot write gate inputs %s and %s", work, top);
    const uint32_t entries = REFERENCE_TOP;
    bool written = fwrite(&entries, sizeof(entries), 1, ref) == 1;
    for (unsigned l = 0; l < count; ++l) {
        const int lang = languages[l];
        write_rows_to(ids, p->gate[lang] + first * PANEL_LENGTH, end - first);
        for (size_t k = first; k < end; ++k)
            for (size_t t = 0; t < PANEL_LENGTH - 1; ++t)
                written = written && fwrite(g->top[lang][k][t], sizeof(uint32_t), REFERENCE_TOP, ref) == REFERENCE_TOP
                          && fwrite(g->logp[lang][k][t], sizeof(float), REFERENCE_TOP, ref) == REFERENCE_TOP;
    }
    check(fclose(ids) == 0, "eval: cannot write %s", work);
    check(fclose(ref) == 0 && written, "eval: cannot write %s", top);
}

static bool gate_process(struct gate *g, const struct panels *p, const char *binary, const char *work, const char *top,
                         int side, size_t first, size_t end, const int *languages, unsigned count, bool grouped)
{
    write_gate_inputs(work, top, g, p, languages, count, first, end);
    char *output;
    run_native_score(binary, work, grouped ? end - first : 0, top, side == GATE_DECODE, count*(end-first), &output);
    const char *line = output;
    bool same = true;
    for (unsigned l = 0; l < count; ++l) {
        const int lang = languages[l];
        double group_tokens = 0;
        for (size_t k = first; k < end; ++k) {
            double nll, tokens, kl, agree;
            check(sscanf(line, "ROW %lf %lf %lf %lf", &nll, &tokens, &kl, &agree) == 4 && tokens == g->tokens[lang][k] &&
                  isfinite(nll) && nll >= 0 && isfinite(kl) && agree >= 0 && agree <= tokens && agree == floor(agree),
                  "eval: %s score printed \"%.60s\" for %s gate row %zu", binary, line, language_names[lang], k);
            g->nll[lang][k][side] = nll, g->kl[lang][k][side] = kl, g->agree[lang][k][side] = agree;
            group_tokens += tokens;
            if (side == GATE_DECODE)
                same = same && nll == g->nll[lang][k][GATE_PREFILL] && kl == g->kl[lang][k][GATE_PREFILL]
                            && agree == g->agree[lang][k][GATE_PREFILL];
            const char *newline = strchr(line, '\n');
            check(newline, "eval: truncated gate row %zu", k);
            line = newline + 1;
        }
        if (grouped) {
            double nll, tokens;
            unsigned hits;
            const char *newline = strchr(line, '\n');
            check(newline && sscanf(line, "SCORE %lf %lf %u", &nll, &tokens, &hits) == 3 && tokens == group_tokens,
                  "eval: %s score printed \"%.60s\" for %s gate group", binary, line, language_names[lang]);
            line = newline + 1;
        }
    }
    check(!grouped || !*line, "eval: %s printed extra grouped gate scores", binary);
    free(output);
    return same;
}

static bool gate_batch(struct gate *g, const struct panels *p, const char *binary, const char *work, const char *top,
                       int side, size_t first, size_t end, bool grouped)
{
    int languages[LANGUAGES];
    unsigned count = 0;
    for (int lang = 0; lang < LANGUAGES; ++lang)
        if (g->mask >> lang & 1) languages[count++] = lang;
    const unsigned per_process = grouped ? count : 1;
    bool same = true;
    for (unsigned l = 0; l < count; l += per_process)
        same = gate_process(g, p, binary, work, top, side, first, end, languages + l, per_process, grouped) && same;
    return same;
}

// Whether the first rows decode rows (4 or 8) settle the DECODE_ROWS verdict in every domain. Prefill and decode score the
// same rows, so what is uncertain is only their paired difference per row d, far steadier than either's gap to the
// reference. Required, with u = |mean d| + t * SE(d): the two paths agree (u within NATIVE_NLL_TOLERANCE), the prefill
// gap over the DECODE_ROWS rows, measured, plus mean d + t * SE(d) is inside limit, and so is the gap of the decode
// rows scored, which the caller judges. t is Student's one-sided quantile at rows - 1 degrees of freedom for 0.005:
// 5% over at most LANGUAGES domains x 2 looks. It assumes the rows' differences are close to normal and that the first
// rows represent the rest (the panel spreads them over the split). Anything not finite fails a comparison: not settled.
static bool decode_settled(const struct gate *g, size_t rows, double limit)
{
    const double t = rows == 4 ? 5.841 : 3.499;
    for (int lang = 0; lang < LANGUAGES; ++lang) {
        if (!(g->mask >> lang & 1)) continue;
        double prefill = 0, mean = 0, squares = 0, decode = 0;
        for (size_t k = 0; k < DECODE_ROWS; ++k)
            prefill += (g->nll[lang][k][GATE_PREFILL] - g->nll[lang][k][GATE_REFERENCE]) / g->tokens[lang][k] / DECODE_ROWS;
        for (size_t k = 0; k < rows; ++k) {
            mean += (g->nll[lang][k][GATE_DECODE] - g->nll[lang][k][GATE_PREFILL]) / g->tokens[lang][k] / rows;
            decode += (g->nll[lang][k][GATE_DECODE] - g->nll[lang][k][GATE_REFERENCE]) / g->tokens[lang][k] / rows;
        }
        for (size_t k = 0; k < rows; ++k)
            squares += pow((g->nll[lang][k][GATE_DECODE] - g->nll[lang][k][GATE_PREFILL]) / g->tokens[lang][k] - mean, 2);
        const double noise = t * sqrt(squares / (rows - 1) / rows);
        if (!(fabs(mean) + noise <= NATIVE_NLL_TOLERANCE && prefill + mean + noise <= limit && decode <= limit)) return false;
    }
    return true;
}

// sample: stop decode after 2 rows when they equal prefill's exactly. paired (nats per token, 0: off): instead stop
// after 4 or 8 rows once decode_settled.
static void gate_native_mode(struct gate *g, const struct panels *p, const char *binary, const char *work, int side,
                             bool grouped, bool sample, double paired)
{
    grouped = grouped && score_groups_independent();
    char *top = checked_malloc(strlen(work) + 5);
    sprintf(top, "%s.top", work);
    size_t rows = side == GATE_PREFILL ? GATE_ROWS : paired > 0 ? 4 : sample ? 2 : DECODE_ROWS;
    const bool same = gate_batch(g, p, binary, work, top, side, 0, rows, grouped);
    if (paired > 0) {
        while (rows < DECODE_ROWS && !decode_settled(g, rows, paired)) {
            fprintf(stderr, "gate: %zu decode rows per panel do not settle the verdict; scoring %zu\n", rows, 2 * rows);
            gate_batch(g, p, binary, work, top, side, rows, 2 * rows, grouped);
            rows *= 2;
        }
        if (rows < DECODE_ROWS)
            fprintf(stderr, "gate: paired with prefill, %zu of %u decode rows per panel settle the verdict\n", rows, DECODE_ROWS);
    } else if (sample && !same) {
        fprintf(stderr, "gate: sampled decode differs from prefill; scoring all %u decode rows per panel\n", DECODE_ROWS);
        gate_batch(g, p, binary, work, top, side, rows, DECODE_ROWS, grouped);
        rows = DECODE_ROWS;
    }
    if (side == GATE_DECODE) g->decode_rows = rows;
    remove(work), remove(top);
    free(top);
}

// Decode rows, one token at a time and hours on a large model:
//   default                                       all DECODE_ROWS. What the detached gate and the certificate require.
//   MODELC_GATE_PARITY=1                          2 rows if bit-exact with prefill (never on SME, which rounds apart), else all.
//   MODELC_GATE_PARITY=1 MODELC_GATE_PAIRED=PCT   4, 8 or all rows, by decode_settled. PCT is the run's own --quality:
//                                                 this function is not told it, and the caller still applies its limit.
// Fewer rows are opt-in: the statistics assume a trained model whose rows behave alike, while the fixtures' random
// weights give differences that say nothing about one, and the report's "rows" states what was measured. Both
// shortcuts need PARITY=1, which the detached gate refuses.
void gate_native(struct gate *g, const struct panels *p, const char *binary, const char *work, int side, bool grouped)
{
    const char *mode = getenv("MODELC_GATE_PARITY"), *setting = getenv("MODELC_GATE_PAIRED");
    bool sample = side == GATE_DECODE && mode && !strcmp(mode, "1");
    double paired = 0;
    if (side == GATE_DECODE && setting) {
        char *end;
        const double percent = strtod(setting, &end);
        check(end != setting && !*end && percent > 0 && percent <= 100,
              "MODELC_GATE_PAIRED: the gate's limit in percent (the --quality of this run), not \"%s\"", setting);
        // Expert skipping makes a row's score depend on the rows before it, so a part does not stand for the whole.
        if (sample && score_groups_independent()) paired = log1p(percent / 100);
        else fprintf(stderr, "gate: MODELC_GATE_PAIRED needs MODELC_GATE_PARITY=1 and no expert skipping; scoring all %u decode rows "
                             "per panel\n", DECODE_ROWS), sample = false;
    }
    gate_native_mode(g, p, binary, work, side, grouped, sample, paired);
}

void gate_sample_native(struct gate *g, const struct panels *p, const char *binary, const char *work, int side)
{
    char *top = checked_malloc(strlen(work) + sizeof(".top"));
    sprintf(top, "%s.top", work);
    gate_batch(g, p, binary, work, top, side, 0, 1, score_groups_independent());
    remove(work), remove(top);
    free(top);
}

double gate_sample_gap(const struct gate *g, int lang, int side)
{
    return (g->nll[lang][0][side] - g->nll[lang][0][GATE_REFERENCE]) / g->tokens[lang][0];
}

void gate_sample_json(FILE *out, const struct gate *g, const double limits[LANGUAGES])
{
    fprintf(out, "\"gate_sample\": {\"row_index\": 0, \"input_tokens_per_row\": %d", PANEL_LENGTH);
    for (int side = GATE_PREFILL; side < GATE_SIDES; ++side) {
        fprintf(out, ", \"%s\": {\"rows\": 1", side == GATE_PREFILL ? "prefill" : "decode");
        for (int lang = 0; lang < LANGUAGES; ++lang) {
            if (!(g->mask >> lang & 1)) continue;
            const double n = g->tokens[lang][0], gap = gate_sample_gap(g, lang, side);
            fprintf(out, ", \"%s\": {\"nll_reference\": %.6f, \"nll\": %.6f, \"tokens\": %.0f, "
                         "\"delta_perplexity_pct\": %.3f, \"limit_pct\": %.3f, \"within_limit\": %s, "
                         "\"kl_nat\": %.6f, \"top1_agreement_pct\": %.3f}",
                    language_names[lang], g->nll[lang][0][GATE_REFERENCE] / n, g->nll[lang][0][side] / n, n,
                    100 * expm1(gap), 100 * expm1(limits[lang]), gap <= limits[lang] ? "true" : "false",
                    g->kl[lang][0][side] / n, 100 * g->agree[lang][0][side] / n);
        }
        fputc('}', out);
    }
    fputc('}', out);
}

double gate_gap(const struct gate *g, int lang, int side, double *error)
{
    const size_t rows = side_rows(g, side);
    double gap = 0, tokens = 0, squares = 0;
    for (size_t k = 0; k < rows; ++k) gap += g->nll[lang][k][side] - g->nll[lang][k][0], tokens += g->tokens[lang][k];
    const double mean = gap / tokens;
    for (size_t k = 0; k < rows; ++k) {
        const double d = (g->nll[lang][k][side] - g->nll[lang][k][0]) / g->tokens[lang][k] - mean;
        squares += d * d;
    }
    if (error) *error = sqrt(squares / (rows - 1) / rows);
    return mean;
}

static char *mapped_rows_path;

static void clear_mapped_rows(void)
{
    if (mapped_rows_path) unlink(mapped_rows_path);
    free(mapped_rows_path);
    mapped_rows_path = NULL;
}

static unsigned mapped_info(const char *binary, char layout[65], bool reference)
{
    char *text, *program = local_program(binary);
    run_program((const char *const[]){program,"info",NULL}, NULL, &text);
    free(program);
    const char *why = NULL;
    struct json *info = json_parse(text, &why);
    const char *id = json_string(info, "layout_sha256", "");
    double vocab = json_number(info, "vocab", 0);
    check(info && !strcmp(json_string(info, "backend", ""), "mapped-text") &&
          strlen(id) == 64 && strspn(id, "0123456789abcdef") == 64 &&
          json_number(info, "context", 0) >= PANEL_LENGTH && vocab >= 1 && vocab <= UINT32_MAX && floor(vocab) == vocab,
          "gate-mapped: expected a compatible decoder with score support and context >= %u", PANEL_LENGTH);
    if (reference) {
        check(json_number(info,"hot_bytes",-1) == 0 && json_number(info,"shards",0) > 0,
              "gate-mapped: expected --weights source as reference");
        memcpy(layout, id, 65);
    } else {
        check(!strcmp(layout,id), "gate-mapped: different checkpoint layouts");
        check(json_number(info,"hot_bytes",0) > 0, "gate-mapped: expected a packed candidate");
    }
    json_free(info);
    free(text);
    return (unsigned)vocab;
}

static void mapped_scores(const char *binary, const char *directory, const struct panels *p, int side,
                          struct quality *q, struct gate *g, struct mapped_routes *routes, const char *teacher)
{
    check(!atexit(clear_mapped_rows), "mapped: cannot register cleanup");
    mapped_rows_path = path_join(compiler_tmpdir(), "mapped-rows-XXXXXX");
    int fd = mkstemp(mapped_rows_path);
    if (fd < 0) {
        free(mapped_rows_path);
        mapped_rows_path = NULL;
        fail("mapped: cannot create inputs");
    }
    FILE *input = fdopen(fd, "w");
    check(input, "mapped: cannot open inputs");
    size_t count = g ? side_rows(g,side) : PANEL_ROWS;
    if (g) {
        for (int lang = 0; lang < LANGUAGES; ++lang) write_rows_to(input,p->gate[lang],count);
    } else {
        size_t rows;
        uint32_t *ids = panel_ids(p, &rows);
        write_rows_to(input, ids, rows);
        free(ids);
    }
    check(!ferror(input) && !fclose(input), "mapped: cannot write inputs");
    const char *batch = side == GATE_DECODE ? "MODEL_BATCH=1" : "MODEL_BATCH=8";
    char window[64];
    snprintf(window, sizeof(window), "MODEL_SCORE_ROWS=%zu", side == GATE_DECODE ? 0 : count*LANGUAGES*(g ? 1 : PANELS));
    char *output, *program = local_program(binary);
    char write_top[sizeof("MODELC_WRITE_TOP=")+(teacher ? strlen(teacher) : 0)];
    const char *args[14] = {"/usr/bin/env","-u","MODELC_NATIVE_ROWS","-u","MODELC_WRITE_TOP",
                            batch,window,"MODEL_VERIFY=full","MODEL_SCORE_PROGRESS=1"};
    size_t arg = 9;
    if (teacher) {
        snprintf(write_top, sizeof(write_top), "MODELC_WRITE_TOP=%s", teacher);
        args[arg++] = write_top;
    }
    args[arg++] = program;
    args[arg++] = routes ? "score-routes" : "score";
    args[arg] = directory;
    run_program(args, mapped_rows_path, &output);
    free(program);
    clear_mapped_rows();
    const char *line = output;
    for (int panel = 0; panel < (g ? 1 : PANELS); ++panel)
        for (int lang = 0; lang < LANGUAGES; ++lang) {
            double total = 0;
            for (size_t r = 0; r < count; ++r) {
                double nll;
                unsigned tokens;
                int used = 0;
                check(sscanf(line,"ROW %lf %u%n",&nll,&tokens,&used) == 2 && used && line[used] == '\n' &&
                      isfinite(nll) && nll >= 0 && tokens == PANEL_LENGTH-1, "mapped: invalid score row");
                if (g) {
                    g->nll[lang][r][side] = nll;
                    g->tokens[lang][r] = tokens;
                }
                total += nll;
                line += used+1;
                if (routes) {
                    check(!strncmp(line, "ROUTES", 6), "mapped: missing routing counts");
                    line += 6;
                    for (size_t e = 0; e < routes->experts; ++e) {
                        unsigned uses;
                        check(*line == ' ' && sscanf(line, " %u%n", &uses, &used) == 1 &&
                              uses <= tokens, "mapped: invalid routing counts");
                        routes->counts[lang*routes->experts+e] += uses;
                        line += used;
                    }
                    check(*line == '\n', "mapped: extra routing counts");
                    ++line;
                }
            }
            if (q) {
                q->nll[panel][lang][side] = total;
                q->tokens[panel][lang] = count*(PANEL_LENGTH-1);
            }
        }
    check(!*line, "mapped: extra output");
    free(output);
}

void mapped_search(const char *binary, const char *directory, const struct panels *p, struct quality *q,
                   struct mapped_routes *routes, const struct score_cache *cache)
{
    char layout[65];
    mapped_info(binary, layout, true);
    check(p->mask == (1u<<LANGUAGES)-1, "mapped: incomplete search panels");
    struct profile { struct quality scores; unsigned counts[]; };
    size_t count_bytes = LANGUAGES*routes->experts*sizeof(unsigned), bytes = sizeof(struct profile)+count_bytes;
    struct profile *record = checked_malloc(bytes);
    if (cache->fd >= 0 && gate_record_read(cache->fd, cache->search, record, bytes) && record->scores.mask == p->mask) {
        *q = record->scores;
        memcpy(routes->counts, record->counts, count_bytes);
        fprintf(stderr, "compile: reused reference search panels and routes\n");
    } else {
        q->mask = p->mask;
        mapped_scores(binary, directory, p, GATE_REFERENCE, q, NULL, routes, NULL);
        hybrid_check_source(cache->source);
        record->scores = *q;
        memcpy(record->counts, routes->counts, count_bytes);
        if (cache->fd >= 0) gate_record_write(cache->fd, cache->search, record, bytes);
    }
    free(record);
}

int mapped_gate_panels(const char *directory, const char *source, const char *candidate, const struct panels *p,
                       double limit, double z, FILE *report, const char *work, const struct score_cache *cache)
{
    char layout[65];
    unsigned vocab = mapped_info(source, layout, true);
    check(mapped_info(candidate, layout, false) == vocab, "gate-mapped: different vocabularies");
    struct workload_cohorts cohorts;
    workload_cohort_hash(p, (struct rows){0}, NULL, &cohorts);
    struct gate *g = calloc(1,sizeof(*g));
    check(g, "gate-mapped: cannot allocate scores");
    g->decode_rows = DECODE_ROWS;
    g->mask = p->mask;
    if (work) {
        const size_t bytes = offsetof(struct gate, decode_rows);
        if (cache->fd >= 0 && gate_record_read(cache->fd, cache->gate, g, bytes) && g->mask == p->mask) {
            fprintf(stderr, "compile: reused gate reference\n");
        } else {
            memset(g, 0, bytes);
            g->mask = p->mask;
            fprintf(stderr, "compile: scoring gate teacher with top-%u distributions\n", REFERENCE_TOP);
            mapped_scores(source, directory, p, GATE_REFERENCE, NULL, g, NULL, work);
            FILE *top = fopen(work, "rb");
            check(top, "gate: cannot open teacher");
            for (int lang = 0; lang < LANGUAGES; ++lang)
                for (size_t r = 0; r < GATE_ROWS; ++r)
                    for (size_t t = 0; t < PANEL_LENGTH-1; ++t)
                        check(fread(g->top[lang][r][t], sizeof(uint32_t), REFERENCE_TOP, top) == REFERENCE_TOP &&
                              fread(g->logp[lang][r][t], sizeof(float), REFERENCE_TOP, top) == REFERENCE_TOP, "gate: truncated teacher");
            check(fgetc(top) == EOF && !ferror(top) && !fclose(top) && !unlink(work), "gate: invalid teacher");
            hybrid_check_source(cache->source);
            if (cache->fd >= 0) gate_record_write(cache->fd, cache->gate, g, bytes);
        }
        for (int side = GATE_PREFILL; side < GATE_SIDES; ++side) {
            fprintf(stderr, "compile: native gate %s\n", side == GATE_PREFILL ? "prefill" : "decode");
            gate_native_mode(g, p, candidate, work, side, true, false, 0);
        }
        check(g->decode_rows == DECODE_ROWS, "compile: full decode gate required");
    } else {
        for (int side = GATE_REFERENCE; side < GATE_SIDES; ++side)
            mapped_scores(side == GATE_REFERENCE ? source : candidate, directory, p, side, NULL, g, NULL, NULL);
    }
    bool passed = true;
    fprintf(report, "{\"gate_input_ids_sha256\":\"%s\",\"layout_sha256\":\"%s\",\"limit_pct\":%g,\"z\":%g", cohorts.gate, layout, limit, z);
    for (int side = GATE_PREFILL; side < GATE_SIDES; ++side) {
        fprintf(report, ",\"%s\":{\"rows\":%zu", side == GATE_PREFILL ? "prefill" : "decode", side_rows(g,side));
        for (int lang = 0; lang < LANGUAGES; ++lang) {
            double error, gap = gate_gap(g,lang,side,&error);
            double bound = gap + z*error;
            check(isfinite(expm1(bound)) && isfinite(expm1(gap)), "gate-mapped: invalid perplexity");
            if (bound > log1p(limit/100)) passed = false;
            fprintf(report, ",\"%s\":{\"delta_pct\":%.9g,\"bound_pct\":%.9g",language_names[lang],100*expm1(gap),100*expm1(bound));
            if (work) {
                double agree, kl = gate_kl(g, lang, side, &agree);
                fprintf(report, ",\"kl_nat\":%.9g,\"top1_agreement_pct\":%.9g", kl, 100*agree);
            }
            fputc('}', report);
        }
        fputc('}', report);
    }
    fprintf(report, ",\"passed\":%s}\n",passed ? "true" : "false");
    free(g);
    return passed ? 0 : 1;
}

int mapped_gate(const char *directory, const char *source, const char *candidate, const char *corpora,
                const char *rows, double z)
{
    struct panels p;
    const unsigned mask = (1u<<LANGUAGES)-1;
    if (rows) {
        char layout[65];
        panels_open_gate_ids(&p, rows, mask, mapped_info(source, layout, true));
    } else panels_open(&p, directory, corpora, mask);
    int status = mapped_gate_panels(directory, source, candidate, &p, 5, z, stdout, NULL, NULL);
    panels_close(&p);
    return status;
}

double gate_kl(const struct gate *g, int lang, int side, double *agreement)
{
    double kl = 0, agree = 0, tokens = 0;
    for (size_t k = 0; k < side_rows(g, side); ++k)
        kl += g->kl[lang][k][side], agree += g->agree[lang][k][side], tokens += g->tokens[lang][k];
    if (agreement) *agreement = agree / tokens;
    return kl / tokens;
}

void gate_json(FILE *out, const struct gate *g, double z)
{
    fprintf(out, "\"gate\": {\"z\": %g", z);
    for (int side = GATE_PREFILL; side < GATE_SIDES; ++side) {
        fprintf(out, ", \"%s\": {\"rows\": %zu", side == GATE_PREFILL ? "prefill" : "decode", side_rows(g, side));
        for (int lang = 0; lang < LANGUAGES; ++lang) {
            if (!(g->mask >> lang & 1)) continue;
            double reference = 0, tokens = 0, error, agreement;
            for (size_t k = 0; k < side_rows(g, side); ++k) reference += g->nll[lang][k][0], tokens += g->tokens[lang][k];
            const double gap = gate_gap(g, lang, side, &error), kl = gate_kl(g, lang, side, &agreement);
            fprintf(out, ", \"%s\": {\"nll_reference\": %.6f, \"nll\": %.6f, \"tokens\": %.0f, \"delta_perplexity_pct\": %.3f,"
                         " \"standard_error_nat\": %.6f, \"bound_pct\": %.3f, \"kl_nat\": %.6f, \"top1_agreement_pct\": %.3f}",
                    language_names[lang], reference / tokens, reference / tokens + gap, tokens, 100 * expm1(gap), error,
                    100 * expm1(gap + z * error), kl, 100 * agreement);
        }
        fputc('}', out);
    }
    fputc('}', out);
}
