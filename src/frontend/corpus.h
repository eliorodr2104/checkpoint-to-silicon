// The calibration and evaluation text: English from wiki-SPLIT.txt, Italian from the "# text = " lines of
// it-SPLIT.conllu (Universal Dependencies), joined by newlines; code, math and reasoning from NAME-SPLIT.txt
// (tools/make_corpora.py: CPython's standard library, GSM8K, QASC). SPLIT is train, valid or test (Italian valid is "dev").
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "tokenizer.h"

uint32_t *corpus_tokens(struct tokenizer *tokenizer, const char *directory, const char *language, const char *split,
                        size_t *count);

// Languages as a compile option (--languages): bit l stands for corpus_language_names[l], the order of the corpora and panels.
enum { CORPUS_LANGUAGES = 5, LANGUAGES_ALL = 31 };  // en, it, code, math, reasoning: eval.h's languages
extern const char *const corpus_language_names[CORPUS_LANGUAGES];
// Parses "en,it" into a mask; fails on an unknown name.
unsigned languages_parse(const char *list);

// The vocabulary a set of languages uses (vocabulary pruning), as keep[vocab]. A token is kept when its text has no
// letter outside the kept languages' alphabets (English: ASCII letters; Italian: Latin-1 and Latin Extended-A, below
// U+0180): digits, punctuation, symbols, whitespace, control and added tokens, and pieces of a UTF-8 character all
// pass. Also kept: every token seen in a kept language's corpus (English train, Italian valid: Italian train holds the
// gate rows) and in the chat template. Ids past the tokenizer's (padding rows) are dropped. seen gets how many kept
// tokens the corpora contain.
struct model;
bool *vocabulary_keep(const struct model *model, const char *corpora, unsigned languages, size_t *seen);
