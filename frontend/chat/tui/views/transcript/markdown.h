// Markdown in answers, drawn with the theme's attributes: headings, **bold**, *italic*, `code`, fenced code blocks
// (with their language as a label, no syntax colors), lists, quotes, rules, links and simple tables.
// Agents can color text with {name}text{/} on one line, where name is accent, success, warning, danger, muted,
// strong or code: colors come only from the theme, never from the text. The text itself holds no control
// characters: core/buffer.c replaces them when it arrives.
#pragma once

#include <stddef.h>
#include <wchar.h>

#include "views/shared/viewport.h"

// Lays out text through the view, like viewport_wrap, in attr for plain text. Stops once the view is full when it
// paints.
void markdown_render(struct viewport *view, const wchar_t *text, size_t length, int attr);
