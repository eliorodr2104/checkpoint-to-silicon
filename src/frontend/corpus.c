#include "corpus.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../common/json.h"
#include "../common/util.h"
#include "../ir/model.h"

uint32_t *corpus_tokens(struct tokenizer *t, const char *directory, const char *language, const char *split,
                        size_t *count)
{
    char name[64];
    const bool english = !strcmp(language, "en"), italian = !strcmp(language, "it");
    if (english || italian) snprintf(name, sizeof(name), english ? "wiki-%s.txt" : "it-%s.conllu", italian && !strcmp(split, "valid") ? "dev" : split);
    else snprintf(name, sizeof(name), "%s-%s.txt", language, split);  // code, math, reasoning (tools/make_corpora.py)
    char *path = path_join(directory, name);
    size_t length;
    char *text = read_text(path, &length);
    if (italian) {  // keep the sentence text lines, joined by newlines
        static const char prefix[] = "# text = ";
        size_t out = 0;
        for (char *line = text; line < text + length;) {
            char *end = memchr(line, '\n', text + length - line);
            if (!end) end = text + length;
            if ((size_t)(end - line) >= sizeof(prefix) - 1 && !memcmp(line, prefix, sizeof(prefix) - 1)) {
                if (out) text[out++] = '\n';
                memmove(text + out, line + sizeof(prefix) - 1, end - line - (sizeof(prefix) - 1));
                out += end - line - (sizeof(prefix) - 1);
            }
            line = end + 1;
        }
        length = out;
    }
    uint32_t *ids;
    *count = tokenizer_encode(t, text, length, &ids);
    check(*count, "corpus: %s has no text", path);
    free(text);
    free(path);
    return ids;
}

const char *const corpus_language_names[CORPUS_LANGUAGES] = {"en", "it", "code", "math", "reasoning"};

unsigned languages_parse(const char *list)
{
    unsigned mask = 0;
    for (const char *at = list; *at;) {
        const size_t length = strcspn(at, ",");
        int l = 0;
        while (l < CORPUS_LANGUAGES && (strlen(corpus_language_names[l]) != length || strncmp(at, corpus_language_names[l], length))) ++l;
        check(l < CORPUS_LANGUAGES, "--languages: %.*s is not one of en, it, code, math, reasoning", (int)length, at);
        mask |= 1u << l;
        at += length + (at[length] == ',');
    }
    check(mask, "--languages: empty list");
    return mask;
}

// Whether every complete UTF-8 character of s that is a letter is below limit (incomplete sequences pass).
static bool letters_below(const uint8_t *s, size_t length, uint32_t limit)
{
    for (size_t i = 0; i < length;) {
        const unsigned n = s[i] < 0x80 ? 1 : s[i] >= 0xF0 ? 4 : s[i] >= 0xE0 ? 3 : s[i] >= 0xC0 ? 2 : 0;
        uint32_t cp = n == 1 ? s[i] : s[i] & (0x7F >> n);
        bool whole = n && i + n <= length;
        for (unsigned k = 1; whole && k < n; ++k) whole = (s[i + k] & 0xC0) == 0x80, cp = cp << 6 | (s[i + k] & 0x3F);
        if (!whole) { ++i; continue; }
        if (cp >= limit && unicode_letter(cp)) return false;
        i += n;
    }
    return true;
}

static void keep_ids(bool *keep, const uint32_t *ids, size_t count, size_t vocab)
{
    for (size_t i = 0; i < count; ++i)
        if (ids[i] < vocab) keep[ids[i]] = true;
}

bool *vocabulary_keep(const struct model *m, const char *corpora, unsigned languages, size_t *seen)
{
    static const uint32_t limits[CORPUS_LANGUAGES] = {0x80, 0x180, 0x80, 0x80, 0x80};
    static const char *const splits[CORPUS_LANGUAGES] = {"train", "valid", "train", "train", "train"};
    const char *directory = m->directory;
    const size_t vocab = m->composition->readout;
    struct tokenizer *t = tokenizer_open(directory);
    bool *keep = checked_malloc(vocab), *corpus = calloc(vocab, 1);
    check(corpus, "out of memory");
    for (uint32_t id = 0; id < vocab; ++id) {
        keep[id] = false;
        if (!tokenizer_known(t, id)) continue;
        size_t length;
        char *text = tokenizer_decode(t, &id, 1, &length);
        for (int l = 0; l < CORPUS_LANGUAGES; ++l)
            if (languages >> l & 1) keep[id] = keep[id] || letters_below((const uint8_t *)text, length, limits[l]);
        free(text);
    }
    tokenizer_keep_added(t, keep, vocab);
    for (unsigned i = 0; i < m->stop_count; ++i) {
        check(m->stop_ids[i] < vocab, "--languages: stop token %u is outside the readout", m->stop_ids[i]);
        keep[m->stop_ids[i]] = true;
    }
    for (int l = 0; l < CORPUS_LANGUAGES; ++l) {
        if (!(languages >> l & 1)) continue;
        size_t count;
        uint32_t *ids = corpus_tokens(t, corpora, corpus_language_names[l], splits[l], &count);
        keep_ids(corpus, ids, count, vocab);
        free(ids);
    }
    char *path = path_join(directory, "tokenizer_config.json");
    bool template_found = false;
    if (file_exists(path)) {
        char *config = read_text(path, NULL);
        const char *error = NULL;
        struct json *root = json_parse(config, &error);
        check(root, "%s: %s", path, error);
        const struct json *template = json_get(root, "chat_template");
        if (template && template->type == JSON_STRING) {
            uint32_t *ids;
            const size_t count = tokenizer_encode(t, template->string, template->count, &ids);
            keep_ids(keep, ids, count, vocab);
            free(ids);
            template_found = true;
        }
        json_free(root);
        free(config);
    }
    free(path);
    if (!template_found) {
        path = path_join(directory, "chat_template.jinja");
        if (file_exists(path)) {
            size_t length;
            char *text = read_text(path, &length);
            uint32_t *ids;
            const size_t count = tokenizer_encode(t, text, length, &ids);
            keep_ids(keep, ids, count, vocab);
            free(ids), free(text);
        }
        free(path);
    }
    *seen = 0;
    for (size_t id = 0; id < vocab; ++id) keep[id] = keep[id] || corpus[id], *seen += corpus[id];
    free(corpus);
    tokenizer_close(t);
    return keep;
}
