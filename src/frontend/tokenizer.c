#include "tokenizer.h"

#include <CoreFoundation/CoreFoundation.h>
#include <copyfile.h>
#include <errno.h>
#include <fcntl.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "../common/json.h"
#include "../common/table.h"
#include "../common/util.h"
#include "../ir/model.h"
#include "unicode_tables.h"

// The pre-split patterns we implement by hand. Qwen2 and Llama 3 differ only in how many digits a number piece takes;
// O200K (Inkling 2, GPT-4o style) splits letters by case and attaches contractions to the word before them.
static const char QWEN2_PATTERN[] = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
static const char LETTER_MARK_PATTERN[] = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
static const char LLAMA3_PATTERN[] = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
static const char TEKKEN_PATTERN[] = "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))|\\p{N}{1,2}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
static const char O200K_PATTERN[] = "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

struct added { char *text; size_t length; uint32_t id; };

struct tokenizer {
    struct table vocab;   // byte-level token string -> id
    struct table merges;  // "left right" -> rank
    struct table cache;   // pre-split piece -> (offset in cached << 16 | count)
    char **strings;       // id -> token string (byte-level form, or the added token's text)
    size_t *lengths, count;
    struct added *added;  // longest first
    size_t added_count;
    bool added_first[256], nfc, o200k, word_marks, ignore_merges;  // ignore_merges: a piece in the vocabulary is one token
    bool ordinary_corpus, byte_ranks;
    unsigned digits;      // most digits per number piece
    char byte_char[256][3];  // byte -> UTF-8 of its byte-level character
    uint8_t byte_length[256];
    int16_t char_byte[0x200];  // byte-level code point -> byte, -1 when none
    uint32_t *cached;
    size_t cached_count, cached_capacity;
};

static bool in_ranges(const uint32_t (*ranges)[2], size_t count, uint32_t cp)
{
    size_t low = 0, high = count;
    while (low < high) {
        size_t mid = (low + high) / 2;
        if (cp < ranges[mid][0]) high = mid;
        else if (cp > ranges[mid][1]) low = mid + 1;
        else return true;
    }
    return false;
}
#define COUNT(array) (sizeof(array) / sizeof(*(array)))
static bool is_letter(uint32_t cp) { return in_ranges(unicode_letter_ranges, COUNT(unicode_letter_ranges), cp); }
static bool is_number(uint32_t cp) { return in_ranges(unicode_number_ranges, COUNT(unicode_number_ranges), cp); }
static bool is_upper(uint32_t cp) { return in_ranges(unicode_upper_ranges, COUNT(unicode_upper_ranges), cp); }
static bool is_lower(uint32_t cp) { return in_ranges(unicode_lower_ranges, COUNT(unicode_lower_ranges), cp); }
// The upper ranges already contain all marks alongside a subset of letters.
static bool is_word(uint32_t cp, bool marks) { return is_letter(cp) || (marks && is_upper(cp)); }
static bool is_newline(uint32_t cp) { return cp == '\r' || cp == '\n'; }
// \s: the Unicode White_Space characters.
static bool is_space(uint32_t cp)
{
    return (cp >= 0x09 && cp <= 0x0D) || cp == 0x20 || cp == 0x85 || cp == 0xA0 || cp == 0x1680
           || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F
           || cp == 0x3000;
}
static bool is_symbol(uint32_t cp, bool marks) { return !is_space(cp) && !is_word(cp, marks) && !is_number(cp); }

// Simple case folding for the contraction letters (s also matches U+017F, as in the regex engines).
static bool folds_to(uint32_t cp, char letter)
{
    return cp == (uint32_t)letter || cp == (uint32_t)(letter - 32) || (letter == 's' && cp == 0x17F);
}

// (?i:'s|'t|'re|'ve|'m|'ll|'d) at i: the end of the match, or i.
static size_t contraction(const uint32_t *cps, size_t n, size_t i)
{
    if (i >= n || cps[i] != '\'') return i;
    static const char *const SUFFIXES[] = {"s", "t", "re", "ve", "m", "ll", "d"};
    for (size_t s = 0; s < COUNT(SUFFIXES); ++s) {
        size_t length = strlen(SUFFIXES[s]), k = 0;
        while (k < length && i + 1 + k < n && folds_to(cps[i + 1 + k], SUFFIXES[s][k])) ++k;
        if (k == length) return i + 1 + length;
    }
    return i;
}

// \s*[\r\n]+|\s+(?!\S)|\s+ at i: the end of the match, or i.
static size_t space_run(const uint32_t *cps, size_t n, size_t i)
{
    size_t end = i;
    while (end < n && is_space(cps[end])) ++end;
    if (end == i) return i;
    for (size_t p = end; p-- > i;)  // \s*[\r\n]+: through the last newline of the run
        if (is_newline(cps[p])) return p + 1;
    if (end == n || end - i == 1) return end;  // \s+(?!\S), else \s+
    return end - 1;
}

// End of the regex match starting at code point i of cps[0..n), or i when nothing matches.
static size_t match(const uint32_t *cps, size_t n, size_t i, unsigned digits, bool marks)
{
    const uint32_t c = cps[i];
    if (contraction(cps, n, i) > i) return contraction(cps, n, i);
    size_t k = i;  // The optional prefix excludes letters, numbers and line breaks in both patterns.
    if (!is_letter(c) && !is_number(c) && !is_newline(c) && i + 1 < n && is_word(cps[i + 1], marks)) k = i + 1;
    if (is_word(cps[k], marks)) {
        while (k < n && is_word(cps[k], marks)) ++k;
        return k;
    }
    if (is_number(c)) {  // \p{N} or \p{N}{1,digits}
        k = i;
        while (k < n && k - i < digits && is_number(cps[k])) ++k;
        return k;
    }
    k = c == ' ' && i + 1 < n && is_symbol(cps[i + 1], marks) ? i + 1 : i;
    if (is_symbol(cps[k], marks)) {
        while (k < n && is_symbol(cps[k], marks)) ++k;
        while (k < n && is_newline(cps[k])) ++k;
        return k;
    }
    return space_run(cps, n, i);
}

// O200K's two word alternatives at i: [^\r\n\p{L}\p{N}]? then upper* lower+ (lower_first) or upper+ lower*, then an
// optional contraction; upper and lower overlap (Lm, Lo, M), so upper* gives back characters until lower+ can match.
static size_t o200k_word(const uint32_t *cps, size_t n, size_t i, bool lower_first, bool suffix)
{
    const bool prefix = !is_letter(cps[i]) && !is_number(cps[i]) && !is_newline(cps[i]);
    for (int with = prefix; with >= 0; --with) {  // the optional prefix is greedy: taken first
        const size_t s = i + (size_t)with;
        size_t u = s;
        while (u < n && is_upper(cps[u])) ++u;
        for (size_t j = u + 1; j-- > s;) {  // lower_first: upper* backs off; else upper+ keeps its whole run
            if (!lower_first && (j != u || u == s)) break;
            if (lower_first && !(j < n && is_lower(cps[j]))) continue;
            size_t end = j;
            while (end < n && is_lower(cps[end])) ++end;
            return suffix ? contraction(cps, n, end) : end;
        }
    }
    return i;
}

static size_t match_o200k(const uint32_t *cps, size_t n, size_t i, bool byte_ranks)
{
    size_t end = o200k_word(cps, n, i, true, !byte_ranks);
    if (end == i) end = o200k_word(cps, n, i, false, !byte_ranks);
    if (end > i) return end;
    if (is_number(cps[i])) {  // \p{N}{1,3}
        if (byte_ranks) {  // group digits from the right
            while (end < n && is_number(cps[end])) ++end;
            return i + (end-i-1)%3 + 1;
        }
        while (end < n && end - i < 3 && is_number(cps[end])) ++end;
        return end;
    }
    size_t k = cps[i] == ' ' && i + 1 < n && is_symbol(cps[i + 1], false) ? i + 1 : i;  // ' ?[^\s\p{L}\p{N}]+[\r\n/]*'
    if (is_symbol(cps[k], false)) {
        while (k < n && is_symbol(cps[k], false)) ++k;
        while (k < n && (is_newline(cps[k]) || cps[k] == '/')) ++k;
        return k;
    }
    return space_run(cps, n, i);
}

static void byte_level_tables(struct tokenizer *t)
{
    // GPT-2 bytes_to_unicode: printable Latin-1 bytes map to themselves, the rest to 256, 257, ...
    unsigned next = 256;
    memset(t->char_byte, 0xFF, sizeof(t->char_byte));
    for (unsigned b = 0; b < 256; ++b) {
        bool printable = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
        unsigned cp = printable ? b : next++;
        t->char_byte[cp] = (int16_t)b;
        if (cp < 0x80) t->byte_char[b][0] = (char)cp, t->byte_length[b] = 1;
        else t->byte_char[b][0] = (char)(0xC0 | cp >> 6), t->byte_char[b][1] = (char)(0x80 | (cp & 0x3F)), t->byte_length[b] = 2;
    }
}

static void expect(const struct json *object, const char *key, const char *value, const char *what)
{
    const char *found = json_string(object, key, "");
    check(!strcmp(found, value), "tokenizer.json: unsupported %s \"%s\"", what, found);
}

const char *const tokenizer_asset_names[TOKENIZER_ASSETS] = {"tokenizer.json", "tokenizer_config.json", "chat_template.jinja"};

static bool source_file_exists(const char *path)
{
    struct stat status;
    if (!lstat(path, &status)) return true;
    check(errno == ENOENT, "cannot inspect %s: %s", path, strerror(errno));
    return false;
}

static char *read_codec_file(const char *path, size_t *length)
{
    struct stat status;
    const int fd = open(path, O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    check(fd >= 0 && !fstat(fd, &status) && S_ISREG(status.st_mode), "cannot open regular codec file %s", path);
    check(status.st_size >= 0 && (uint64_t)status.st_size < SIZE_MAX, "codec file is too large: %s", path);
    *length = (size_t)status.st_size;
    char *bytes = checked_malloc(*length + 1);
    for (size_t done = 0; done < *length;) {
        const ssize_t n = read(fd, bytes + done, *length - done);
        if (n < 0 && errno == EINTR) continue;
        check(n > 0, "cannot read complete codec file %s", path);
        done += (size_t)n;
    }
    close(fd);
    bytes[*length] = '\0';
    return bytes;
}

static bool relative_codec_directory(const struct json *directory)
{
    if (!directory || directory->type != JSON_STRING || strlen(directory->string) != directory->count) return false;
    if (!strcmp(directory->string, ".")) return true;
    for (const char *p = directory->string;;) {
        const size_t n = strcspn(p, "/");
        if (!n || (n == 1 && p[0] == '.') || (n == 2 && p[0] == '.' && p[1] == '.')) return false;
        if (!p[n]) return true;
        p += n + 1;
    }
}

void tokenizer_fingerprint(bool ordinary, const char hashes[TOKENIZER_ASSETS][65], char digest[65])
{
    char identity[sizeof("c2si-tokenizer-source-v1") + 1 + TOKENIZER_ASSETS * 65] = "c2si-tokenizer-source-v1";
    const size_t policy_offset = sizeof("c2si-tokenizer-source-v1");
    identity[policy_offset] = ordinary;
    memcpy(identity + policy_offset + 1, hashes, TOKENIZER_ASSETS * 65);
    sha256_bytes((const uint8_t *)identity, sizeof(identity), digest);
}

struct tokenizer_source *tokenizer_source_load(const char *checkpoint_directory)
{
    char *path = path_join(checkpoint_directory, "tokenizer-source.json");
    if (!source_file_exists(path)) return free(path), NULL;
    size_t length;
    char *text = read_codec_file(path, &length);
    const char *error = NULL;
    struct json *root = json_parse(text, &error);
    check(!memchr(text, '\0', length) && root && root->type == JSON_OBJECT && root->count == 3 &&
          json_number(root, "version", 0) == 1 && relative_codec_directory(json_get(root, "directory")),
          "%s: expected version 1, a relative directory and corpus policy", path);
    const struct json *policy = json_get(root, "corpus");
    check(policy && policy->type == JSON_STRING && policy->count == strlen(policy->string) &&
          (!strcmp(policy->string, "ordinary") || !strcmp(policy->string, "legacy")),
          "%s: corpus policy must be ordinary or legacy", path);
    struct tokenizer_source *source = calloc(1, sizeof(*source));
    check(source, "out of memory");
    source->profile.ordinary_corpus = !strcmp(policy->string, "ordinary");
    char *directory = path_join(checkpoint_directory, json_string(root, "directory", ""));
    json_free(root);
    free(path), free(text);

    char hashes[TOKENIZER_ASSETS][65] = {{0}};
    for (unsigned i = 0; i < TOKENIZER_ASSETS; ++i) {
        path = path_join(directory, tokenizer_asset_names[i]);
        if (i == TOKENIZER_JSON || source_file_exists(path)) {
            struct tokenizer_asset_data *asset = &source->assets[i];
            asset->bytes = read_codec_file(path, &asset->length);
            if (i != TOKENIZER_TEMPLATE)
                check(!memchr(asset->bytes, '\0', asset->length), "%s: NUL inside tokenizer JSON", path);
            sha256_bytes((const uint8_t *)asset->bytes, asset->length, asset->sha256);
            memcpy(hashes[i], asset->sha256, 65);
        }
        free(path);
    }
    tokenizer_fingerprint(source->profile.ordinary_corpus, (const char (*)[65])hashes, source->profile.fingerprint);
    free(directory);
    return source;
}

void tokenizer_source_free(struct tokenizer_source *source)
{
    if (!source) return;
    for (unsigned i = 0; i < TOKENIZER_ASSETS; ++i) free(source->assets[i].bytes);
    free(source);
}

void tokenizer_profile_json(FILE *out, const struct tokenizer_profile *profile)
{
    fprintf(out, "{\"corpus\":\"%s\",\"fingerprint_sha256\":\"%s\"}",
            profile->ordinary_corpus ? "ordinary" : "legacy", profile->fingerprint);
}

static void save_tokenizer_asset(const char *path, const struct tokenizer_asset_data *asset)
{
    char *tmp = checked_malloc(strlen(path) + sizeof(".XXXXXX"));
    sprintf(tmp, "%s.XXXXXX", path);
    const int fd = mkstemp(tmp);
    check(fd >= 0, "cannot stage %s", path);
    FILE *f = fdopen(fd, "wb");
    bool complete = f && fwrite(asset->bytes, 1, asset->length, f) == asset->length;
    complete = (f ? fclose(f) : close(fd)) == 0 && complete;
    if (complete) complete = rename(tmp, path) == 0;
    if (!complete) unlink(tmp);
    check(complete, "cannot write %s", path);
    free(tmp);
}

static void write_metadata(FILE *out, const char *name, const char *path, const struct tokenizer_asset_data *asset,
                           const char *output_prefix)
{
    char sha[65];
    if (asset) memcpy(sha, asset->sha256, sizeof(sha));
    else sha256_file(path, sha);
    fprintf(out, ", \"%s\": \"%s\"", name, sha);
    if (!output_prefix) return;
    char *copy = checked_malloc(strlen(output_prefix) + strlen(name) + 2);
    sprintf(copy, "%s.%s", output_prefix, name);
    if (asset) save_tokenizer_asset(copy, asset);
    else check(copyfile(path, copy, NULL, COPYFILE_DATA) == 0, "cannot copy %s to %s", path, copy);
    free(copy);
}

static void metadata_artifacts(FILE *out, const struct model *model, const char *output_prefix, bool export_legacy)
{
    const struct tokenizer_source *source = model->tokenizer_source;
    static const char *const configs[] = {"config.json", "generation_config.json"};
    for (unsigned i = 0; i < COUNT(configs); ++i) {
        char *path = path_join(model->directory, configs[i]);
        if (file_exists(path)) {
            if ((source || export_legacy) && output_prefix) {
                struct tokenizer_asset_data asset;
                asset.bytes = read_codec_file(path, &asset.length);
                sha256_bytes((const uint8_t *)asset.bytes, asset.length, asset.sha256);
                write_metadata(out, configs[i], path, &asset, output_prefix);
                free(asset.bytes);
            } else write_metadata(out, configs[i], path, NULL, NULL);
        }
        free(path);
    }
    for (unsigned i = 0; i < TOKENIZER_ASSETS; ++i) {
        const char *name = tokenizer_asset_names[i];
        if (source) {
            if (source->assets[i].bytes) write_metadata(out, name, NULL, &source->assets[i], output_prefix);
        } else {
            char *path = path_join(model->directory, name);
            if (file_exists(path)) write_metadata(out, name, path, NULL, output_prefix);
            free(path);
        }
    }
}

void model_metadata_artifacts(FILE *out, const struct model *model, const char *output_prefix)
{
    metadata_artifacts(out, model, output_prefix, false);
}

void model_metadata_bundle(FILE *out, const struct model *model, const char *output_prefix)
{
    metadata_artifacts(out, model, output_prefix, true);
}

static void add_control(struct tokenizer *t, const char *content, uint32_t id)
{
    struct added a = {checked_strdup(content), strlen(content), id};
    size_t at = t->added_count++;  // insertion sort, longest first
    while (at && t->added[at - 1].length < a.length) t->added[at] = t->added[at - 1], --at;
    t->added[at] = a;
    t->added_first[(uint8_t)content[0]] = true;
    free(t->strings[a.id]);
    t->strings[a.id] = checked_strdup(content);
    t->lengths[a.id] = a.length;
}

static void read_byte_ranks(struct tokenizer *t, const struct json *root, size_t vocabulary)
{
    const struct json *config = json_get(root, "config"), *v = json_get(root, "vocab"), *special = json_get(root, "special_tokens");
    expect(config, "pattern", TEKKEN_PATTERN, "byte-rank split");
    check(v && v->type == JSON_ARRAY && v->count >= 256 && special && special->type == JSON_ARRAY &&
          special->count && special->count <= 8192 && v->count + special->count <= vocabulary &&
          json_number(config, "default_num_special_tokens", -1) == special->count &&
          json_number(config, "default_vocab_size", -1) == v->count + special->count, "invalid byte-rank vocabulary");
    t->count = v->count + special->count;
    t->strings = calloc(t->count, sizeof(*t->strings));
    check(t->strings, "token allocation failed");
    t->lengths = checked_malloc(t->count * sizeof(*t->lengths));
    t->added = checked_malloc(special->count * sizeof(*t->added));
    t->ordinary_corpus = t->o200k = t->ignore_merges = t->byte_ranks = true;
    table_init(&t->vocab);
    table_init(&t->merges);
    table_init(&t->cache);
    for (size_t i = 0; i < special->count; ++i) {
        const struct json *item = special->items+i;
        const char *s = json_string(item, "token_str", "");
        check(*s && strlen(s) == json_get(item, "token_str")->count && json_number(item, "rank", -1) == i,
              "bad control token %zu", i);
        add_control(t, s, (uint32_t)i);
    }
    const char *alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (size_t i = 0; i < v->count; ++i) {
        const struct json *item = v->items+i;
        const char *s = json_string(item, "token_bytes", "");
        size_t n = strlen(s), id = special->count+i;
        check(n && n <= 65536 && n % 4 == 0 && n == json_get(item, "token_bytes")->count &&
              json_number(item, "rank", -1) == i, "bad byte rank %zu", i);
        size_t pad = (s[n-1] == '=') + (s[n-2] == '=');
        char *mapped = checked_malloc(2*n+1);
        unsigned bits = 0, acc = 0;
        size_t used = 0;
        for (size_t j = 0; j < n-pad; ++j) {
            const char *digit = strchr(alphabet, s[j]);
            check(digit, "bad base64 in byte rank %zu", i);
            acc = (acc << 6) | (unsigned)(digit-alphabet);
            bits += 6;
            if (bits >= 8) {
                bits -= 8;
                uint8_t c = (uint8_t)(acc >> bits);
                memcpy(mapped+used, t->byte_char[c], t->byte_length[c]);
                used += t->byte_length[c];
            }
        }
        check(!(acc & ((1u << bits)-1)) &&
              (!pad || s[n-1] == '='), "bad base64 padding");
        mapped[used] = 0;
        table_put(&t->vocab, mapped, used, (int64_t)id);
        check(t->vocab.count == i+1, "duplicate byte token");
        t->strings[id] = mapped;
        t->lengths[id] = used;
    }
    for (unsigned i = 0; i < 256; ++i) {
        int64_t id;
        check(table_get(&t->vocab, t->byte_char[i], t->byte_length[i], &id), "missing byte token %u", i);
    }
}

static struct tokenizer *read_tokenizer(const char *text, const char *path, size_t vocabulary, bool ordinary_corpus)
{
    const char *error = NULL;
    struct json *root = json_parse(text, &error);
    check(root, "%s: %s", path, error);
    struct tokenizer *t = checked_malloc(sizeof(*t));
    memset(t, 0, sizeof(*t));
    t->ordinary_corpus = ordinary_corpus;
    byte_level_tables(t);
    if (json_get(root, "special_tokens") && json_get(root, "vocab")) {
        read_byte_ranks(t, root, vocabulary);
        json_free(root);
        return t;
    }

    const struct json *normalizer = json_get(root, "normalizer");
    t->nfc = normalizer && normalizer->type == JSON_OBJECT;
    if (t->nfc) expect(normalizer, "type", "NFC", "normalizer");
    const struct json *pre = json_get(root, "pre_tokenizer"), *steps = json_get(pre, "pretokenizers");
    expect(pre, "type", "Sequence", "pre_tokenizer");
    check(steps && steps->type == JSON_ARRAY && steps->count == 2, "tokenizer.json: unsupported pre_tokenizer sequence");
    expect(steps->items + 0, "type", "Split", "pre_tokenizer step");
    expect(steps->items + 0, "behavior", "Isolated", "split behavior");
    check(!json_bool(steps->items + 0, "invert", false), "tokenizer.json: inverted split");
    const char *pattern = json_string(json_get(steps->items + 0, "pattern"), "Regex", "");
    t->word_marks = !strcmp(pattern, LETTER_MARK_PATTERN);
    check(t->word_marks || !strcmp(pattern, QWEN2_PATTERN) || !strcmp(pattern, LLAMA3_PATTERN) || !strcmp(pattern, O200K_PATTERN),
          "tokenizer.json: unsupported split pattern %s", pattern);
    t->digits = t->word_marks || !strcmp(pattern, QWEN2_PATTERN) ? 1 : 3;
    t->o200k = !strcmp(pattern, O200K_PATTERN);
    expect(steps->items + 1, "type", "ByteLevel", "pre_tokenizer step");
    check(!json_bool(steps->items + 1, "add_prefix_space", false) && !json_bool(steps->items + 1, "use_regex", true),
          "tokenizer.json: unsupported ByteLevel options");

    const struct json *model = json_get(root, "model"), *vocab = json_get(model, "vocab"), *merges = json_get(model, "merges");
    expect(model, "type", "BPE", "model");
    t->ignore_merges = json_bool(model, "ignore_merges", false);
    check(!json_bool(model, "byte_fallback", false) && !*json_string(model, "continuing_subword_prefix", "")
          && !*json_string(model, "end_of_word_suffix", ""), "tokenizer.json: unsupported BPE options");
    check(vocab && vocab->type == JSON_OBJECT && merges && merges->type == JSON_ARRAY, "tokenizer.json: no vocab or merges");
    table_init(&t->vocab);
    const struct json *added = json_get(root, "added_tokens");
    size_t added_count = added && added->type == JSON_ARRAY ? added->count : 0;
    for (size_t i = 0; i < vocab->count; ++i) {
        double id = vocab->items[i].number;
        check(vocab->items[i].type == JSON_NUMBER && id >= 0 && id < vocabulary && id == (uint32_t)id,
              "tokenizer.json: bad id for %s", vocab->items[i].key);
        if ((size_t)id >= t->count) t->count = (size_t)id + 1;
    }
    for (size_t i = 0; i < added_count; ++i) {
        const double number = json_number(added->items + i, "id", -1);
        check(number >= 0 && number < vocabulary && number == (uint32_t)number, "tokenizer.json: bad added token id");
        size_t id = (size_t)number;
        if (id + 1 > t->count) t->count = id + 1;
    }
    t->strings = checked_malloc(t->count * sizeof(*t->strings));
    t->lengths = checked_malloc(t->count * sizeof(*t->lengths));
    memset(t->strings, 0, t->count * sizeof(*t->strings));
    for (size_t i = 0; i < vocab->count; ++i) {
        const char *key = vocab->items[i].key;
        size_t id = (size_t)vocab->items[i].number, length = strlen(key);
        table_put(&t->vocab, key, length, (int64_t)id);
        t->strings[id] = checked_strdup(key);
        t->lengths[id] = length;
    }
    table_init(&t->merges);
    char *key = NULL;
    size_t key_capacity = 0;
    for (size_t i = 0; i < merges->count; ++i) {  // "left right" or ["left", "right"]
        const struct json *m = merges->items + i;
        const char *left, *right = NULL;
        size_t left_length;
        if (m->type == JSON_STRING) {
            const char *space = strchr(m->string, ' ');
            check(space, "tokenizer.json: bad merge %s", m->string);
            left = m->string, left_length = (size_t)(space - m->string), right = space + 1;
        } else {
            check(m->type == JSON_ARRAY && m->count == 2, "tokenizer.json: bad merge %zu", i);
            left = m->items[0].string, left_length = m->items[0].count, right = m->items[1].string;
        }
        size_t length = left_length + 1 + strlen(right);
        if (length > key_capacity) key = checked_realloc(key, key_capacity = 2 * length);
        memcpy(key, left, left_length);
        key[left_length] = ' ';
        memcpy(key + left_length + 1, right, strlen(right));
        int64_t old;
        if (!table_get(&t->merges, key, length, &old)) table_put(&t->merges, key, length, (int64_t)i);
    }
    free(key);

    t->added = checked_malloc((added_count ? added_count : 1) * sizeof(*t->added));
    for (size_t i = 0; i < added_count; ++i) {
        const char *content = json_string(added->items + i, "content", "");
        check(*content, "tokenizer.json: empty added token");
        check(!json_bool(added->items + i, "normalized", false) && !json_bool(added->items + i, "lstrip", false)
              && !json_bool(added->items + i, "rstrip", false) && !json_bool(added->items + i, "single_word", false),
              "tokenizer.json: unsupported options on added token %s", content);
        add_control(t, content, (uint32_t)json_number(added->items + i, "id", 0));
    }
    table_init(&t->cache);
    json_free(root);
    return t;
}

static struct tokenizer *open_tokenizer(const struct tokenizer_source *source, const char *directory, size_t vocabulary)
{
    if (source)
        return read_tokenizer(source->assets[TOKENIZER_JSON].bytes, "selected tokenizer.json", vocabulary,
                              source->profile.ordinary_corpus);
    char *path = path_join(directory, tokenizer_asset_names[TOKENIZER_JSON]);
    if (!file_exists(path)) {
        free(path);
        path = path_join(directory, "tekken.json");
    }
    char *text = read_text(path, NULL);
    struct tokenizer *t = read_tokenizer(text, path, (size_t)UINT32_MAX + 1, false);
    free(text);
    free(path);
    return t;
}

struct tokenizer *tokenizer_open(const char *directory)
{
    struct tokenizer_source *source = tokenizer_source_load(directory);
    struct tokenizer *t = open_tokenizer(source, directory, (size_t)UINT32_MAX + 1);
    tokenizer_source_free(source);
    return t;
}

struct tokenizer *tokenizer_open_path(const char *path)
{
    struct stat status;
    if (stat(path, &status) || !S_ISREG(status.st_mode)) return tokenizer_open(path);
    size_t length;
    char *text = read_codec_file(path, &length);
    check(!memchr(text, '\0', length), "%s: NUL inside tokenizer JSON", path);
    struct tokenizer *t = read_tokenizer(text, path, (size_t)UINT32_MAX + 1, false);
    free(text);
    return t;
}

struct tokenizer *tokenizer_open_model(const struct model *model)
{
    return open_tokenizer(model->tokenizer_source, model->directory, model->vocab);
}

void tokenizer_close(struct tokenizer *t)
{
    if (!t) return;
    table_free(&t->vocab);
    table_free(&t->merges);
    table_free(&t->cache);
    for (size_t i = 0; i < t->count; ++i) free(t->strings[i]);
    for (size_t i = 0; i < t->added_count; ++i) free(t->added[i].text);
    free(t->strings);
    free(t->lengths);
    free(t->added);
    free(t->cached);
    free(t);
}

size_t tokenizer_vocabulary(const struct tokenizer *t) { return t->count; }
bool tokenizer_known(const struct tokenizer *t, uint32_t id) { return id < t->count && t->strings[id]; }
void tokenizer_keep_added(const struct tokenizer *t, bool *keep, size_t count)
{
    for (size_t i = 0; i < t->added_count; ++i)
        if (t->added[i].id < count) keep[t->added[i].id] = true;
}
bool unicode_letter(uint32_t cp) { return is_letter(cp); }

struct output { uint32_t *ids; size_t count, capacity; };

static void emit(struct output *out, uint32_t id)
{
    if (out->count == out->capacity) out->ids = checked_realloc(out->ids, (out->capacity = out->capacity * 2 + 64) * sizeof(*out->ids));
    out->ids[out->count++] = id;
}

// BPE on one pre-split piece: its bytes become byte-level characters, and the adjacent pair with the lowest merge
// rank is merged (leftmost first) until no pair has a rank.
// This scan is quadratic in piece length. Long pieces are usually rare whitespace runs.
static void encode_piece(struct tokenizer *t, const uint8_t *bytes, size_t length, struct output *out)
{
    int64_t found;
    if (table_get(&t->cache, (const char *)bytes, length, &found)) {
        for (size_t i = 0; i < (size_t)(found & 0xFFFF); ++i) emit(out, t->cached[(found >> 16) + i]);
        return;
    }
    char *mapped = checked_malloc(2 * length + 1), *key = checked_malloc(4 * length + 2);
    size_t *start = checked_malloc((length + 1) * sizeof(*start)), symbols = length, used = 0;
    for (size_t i = 0; i < length; ++i) {
        start[i] = used;
        memcpy(mapped + used, t->byte_char[bytes[i]], t->byte_length[bytes[i]]);
        used += t->byte_length[bytes[i]];
    }
    start[length] = used;  // symbol s spans mapped[start[s], start[s + 1])
    int64_t whole;
    if (t->ignore_merges && table_get(&t->vocab, mapped, used, &whole)) start[1] = used, symbols = 1;
    while (symbols > 1) {
        int64_t best_rank = INT64_MAX;
        size_t best = 0;
        for (size_t s = 0; s + 1 < symbols; ++s) {
            size_t a = start[s + 1] - start[s], b = start[s + 2] - start[s + 1];
            if (t->byte_ranks) {
                int64_t rank;
                if (table_get(&t->vocab, mapped + start[s], a+b, &rank) && rank < best_rank)
                    best_rank = rank, best = s;
                continue;
            }
            memcpy(key, mapped + start[s], a);
            key[a] = ' ';
            memcpy(key + a + 1, mapped + start[s + 1], b);
            int64_t rank;
            if (table_get(&t->merges, key, a + 1 + b, &rank) && rank < best_rank) best_rank = rank, best = s;
        }
        if (best_rank == INT64_MAX) break;
        memmove(start + best + 1, start + best + 2, (symbols - best - 1) * sizeof(*start));
        --symbols;
    }
    size_t first = t->cached_count;
    for (size_t s = 0; s < symbols; ++s) {
        int64_t id;
        check(table_get(&t->vocab, mapped + start[s], start[s + 1] - start[s], &id), "tokenizer: no token for a merged piece");
        emit(out, (uint32_t)id);
        if (t->cached_count == t->cached_capacity)
            t->cached = checked_realloc(t->cached, (t->cached_capacity = t->cached_capacity * 2 + 1024) * sizeof(*t->cached));
        t->cached[t->cached_count++] = (uint32_t)id;
    }
    if (symbols < 0x10000) table_put(&t->cache, (const char *)bytes, length, (int64_t)first << 16 | (int64_t)symbols);
    free(mapped);
    free(key);
    free(start);
}

// NFC through CoreFoundation; the input is returned unchanged when it is ASCII or not valid UTF-8.
static char *normalize(const char *text, size_t length, size_t *out_length)
{
    if (length >= 3 && !memcmp(text, "\xEF\xBB\xBF", 3)) {  // CoreFoundation drops a leading U+FEFF: keep it
        char *rest = normalize(text + 3, length - 3, out_length), *result = checked_malloc(*out_length + 4);
        memcpy(result, text, 3);
        memcpy(result + 3, rest, *out_length + 1);
        *out_length += 3;
        free(rest);
        return result;
    }
    bool ascii = true;
    for (size_t i = 0; i < length && ascii; ++i) ascii = !((uint8_t)text[i] & 0x80);
    CFStringRef source = ascii ? NULL : CFStringCreateWithBytes(NULL, (const UInt8 *)text, (CFIndex)length, kCFStringEncodingUTF8, false);
    if (!source) {
        char *copy = checked_malloc(length + 1);
        memcpy(copy, text, length);
        copy[length] = '\0';
        *out_length = length;
        return copy;
    }
    CFMutableStringRef mutable = CFStringCreateMutableCopy(NULL, 0, source);
    CFStringNormalize(mutable, kCFStringNormalizationFormC);
    CFRange all = CFRangeMake(0, CFStringGetLength(mutable));
    CFIndex bytes = 0;
    CFStringGetBytes(mutable, all, kCFStringEncodingUTF8, 0, false, NULL, 0, &bytes);
    char *result = checked_malloc((size_t)bytes + 1);
    CFStringGetBytes(mutable, all, kCFStringEncodingUTF8, 0, false, (UInt8 *)result, bytes, NULL);
    result[bytes] = '\0';
    CFRelease(mutable);
    CFRelease(source);
    *out_length = (size_t)bytes;
    return result;
}

// Code points of UTF-8 text with their byte offsets; an invalid byte stands alone (as an unclassified symbol).
static size_t decode_utf8(const uint8_t *s, size_t length, uint32_t *cps, size_t *offsets)
{
    size_t n = 0;
    for (size_t i = 0; i < length;) {
        uint8_t c = s[i];
        bool ok = c < 0x80 || (c >= 0xC2 && c < 0xF5);
        size_t extra = !ok || c < 0x80 ? 0 : c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : 1;
        uint32_t cp = extra == 3 ? c & 0x07 : extra == 2 ? c & 0x0F : extra == 1 ? c & 0x1F : c;
        for (size_t k = 1; ok && k <= extra; ++k) {
            ok = i + k < length && (s[i + k] & 0xC0) == 0x80;
            if (ok) cp = cp << 6 | (s[i + k] & 0x3F);
        }
        if (!ok) cp = 0xFFFF, extra = 0;  // a non-character: neither letter, number nor space
        offsets[n] = i;
        cps[n++] = cp;
        i += extra + 1;
    }
    offsets[n] = length;
    return n;
}

static void encode_text(struct tokenizer *t, const char *text, size_t length, struct output *out)
{
    size_t normal_length;
    char *normal = t->nfc ? normalize(text, length, &normal_length) : NULL;
    const uint8_t *s = (const uint8_t *)(normal ? normal : text);
    if (!normal) normal_length = length;
    uint32_t *cps = checked_malloc((normal_length + 1) * sizeof(*cps));
    size_t *offsets = checked_malloc((normal_length + 1) * sizeof(*offsets));
    size_t n = decode_utf8(s, normal_length, cps, offsets);
    for (size_t i = 0; i < n;) {
        size_t end = t->o200k ? match_o200k(cps, n, i, t->byte_ranks) : match(cps, n, i, t->digits, t->word_marks);
        if (end == i) end = i + 1;  // unmatched text is its own piece
        encode_piece(t, s + offsets[i], offsets[end] - offsets[i], out);
        i = end;
    }
    free(cps);
    free(offsets);
    free(normal);
}

static void encode_with_added(struct tokenizer *t, const char *text, size_t length, struct output *out)
{
    size_t from = 0;
    for (size_t i = 0; i < length;) {  // added tokens split the text first and are never normalized
        const struct added *hit = NULL;
        if (t->added_first[(uint8_t)text[i]])
            for (size_t a = 0; a < t->added_count && !hit; ++a)
                if (t->added[a].length <= length - i && !memcmp(text + i, t->added[a].text, t->added[a].length)) hit = t->added + a;
        if (!hit) { ++i; continue; }
        if (i > from) encode_text(t, text + from, i - from, out);
        emit(out, hit->id);
        i += hit->length;
        from = i;
    }
    if (length > from) encode_text(t, text + from, length - from, out);
}

size_t tokenizer_encode_segments(struct tokenizer *t, const struct tokenizer_segment *segments, size_t count, uint32_t **ids)
{
    struct output out = {0};
    for (size_t i = 0; i < count; ++i) {
        const struct tokenizer_segment *s = segments + i;
        if (!s->length) continue;
        if (s->allow_added) encode_with_added(t, s->text, s->length, &out);
        else encode_text(t, s->text, s->length, &out);
    }
    *ids = out.ids;
    return out.count;
}

size_t tokenizer_encode(struct tokenizer *t, const char *text, size_t length, uint32_t **ids)
{
    const struct tokenizer_segment segment = {text, length, true};
    return tokenizer_encode_segments(t, &segment, 1, ids);
}

size_t tokenizer_encode_corpus(struct tokenizer *t, const char *text, size_t length, uint32_t **ids)
{
    const struct tokenizer_segment segment = {text, length, !t->ordinary_corpus};
    return tokenizer_encode_segments(t, &segment, 1, ids);
}

char *tokenizer_decode(const struct tokenizer *t, const uint32_t *ids, size_t count, size_t *length)
{
    size_t capacity = 64, n = 0;
    char *text = checked_malloc(capacity);
    for (size_t i = 0; i < count; ++i) {
        check(ids[i] < t->count && t->strings[ids[i]], "tokenizer: unknown id %u", ids[i]);
        const char *s = t->strings[ids[i]];
        size_t s_length = t->lengths[ids[i]];
        bool added = false;
        for (size_t a = 0; a < t->added_count && !added; ++a) added = t->added[a].id == ids[i];
        if (n + s_length + 1 > capacity) text = checked_realloc(text, capacity = 2 * (n + s_length + 1));
        if (added) { memcpy(text + n, s, s_length); n += s_length; continue; }
        for (size_t k = 0; k < s_length;) {  // byte-level characters back to bytes
            uint32_t cp = (uint8_t)s[k];
            size_t step = 1;
            if (cp >= 0xC0) cp = (cp & 0x1F) << 6 | ((uint8_t)s[k + 1] & 0x3F), step = 2;
            check(cp < 0x200 && t->char_byte[cp] >= 0, "tokenizer: token %u is not byte-level", ids[i]);
            text[n++] = (char)t->char_byte[cp];
            k += step;
        }
    }
    text[n] = '\0';
    *length = n;
    return text;
}
