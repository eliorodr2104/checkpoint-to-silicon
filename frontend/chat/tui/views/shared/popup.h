// The frame every popup shares: a rounded border with the title in its top edge and key hints in its bottom edge.
#pragma once

#include <stddef.h>
#include <wchar.h>

#include "views/shared/draw.h"

struct rect { int y, x, height, width; };

// Clears r, then draws its border, the title at the top left and the hints at the bottom right.
void popup_frame(struct rect r, const wchar_t *title, const struct hint *hints, size_t count);
// The content area: inside the border, with one cell of padding left and right.
struct rect popup_inside(struct rect r);
// A popup of at most height x width, centered and kept one cell inside the screen.
struct rect popup_centered(int height, int width);
