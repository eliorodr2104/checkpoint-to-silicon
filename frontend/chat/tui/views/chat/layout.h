// Where each part of the main screen goes, computed once per frame from the screen size. Top to bottom: header,
// gap, transcript, status line, composer box. DESIGN.md shows it.
#pragma once

#include <stdbool.h>
#include <stddef.h>

#include "views/shared/popup.h"

struct app;

struct layout {
    bool fits;                       // false below 8 rows or 12 columns: nothing but "Resize terminal"
    int header, transcript, transcript_rows, status;
    int box, composer, composer_rows;  // the box's top border, its first text row and its text rows; the bottom
                                       // border is the last screen row
};

struct layout layout_compute(const struct app *app);
// The popup for a list of count entries, content_width cells wide, over the transcript and one row clear of the
// status line: the command suggestions. height 0 when there is no room.
struct rect layout_menu(const struct layout *layout, size_t count, int content_width);
