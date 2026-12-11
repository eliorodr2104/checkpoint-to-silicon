// The frame every popup shares: a rounded border with the title in its top edge and key hints in its bottom edge.
// Popups are sized from their content, within a minimum and a maximum, and scroll past their maximum height.
#pragma once

#include <stddef.h>
#include <wchar.h>

#include "views/shared/draw.h"

struct rect { int y, x, height, width; };

enum { POPUP_MIN_WIDTH = 32, POPUP_MAX_WIDTH = 84, POPUP_PAD = 2 };

// Clears r, then draws its border, the title at the top left and the hints at the bottom right.
void popup_frame(struct rect r, const wchar_t *title, const struct hint *hints, size_t count);
// The content area: inside the border, with POPUP_PAD cells of padding left and right.
struct rect popup_inside(struct rect r);
// A popup at (y, x) for rows of content content_width cells wide, between the minimum and maximum width and kept
// on the screen.
struct rect popup_sized(int y, int x, int rows, int content_width);
// The same, centered on the screen. Content taller than the screen leaves a row free above and below.
struct rect popup_centered(int rows, int content_width);
// The scroll position on the right border: a thumb sized and placed for rows first .. first+visible of total.
// Draws nothing when everything is visible.
void popup_scrollbar(struct rect r, size_t first, size_t visible, size_t total);
// A muted rule across the content area at row y, with an optional label: "── About ──".
void popup_rule(struct rect inside, int y, const wchar_t *label);
// Text wider than the popup can show still fits in it: the width the frame needs for hints and title.
int popup_chrome_width(const wchar_t *title, const struct hint *hints, size_t count);
