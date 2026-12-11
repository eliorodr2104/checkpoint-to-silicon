// Where each part of the main screen goes, computed once per frame from the screen size. Top to bottom: header,
// gap, transcript, status line, rule, composer, footer. DESIGN.md shows it.
#pragma once

#include <stdbool.h>
#include <stddef.h>

#include "views/shared/popup.h"

struct app;

struct layout {
    bool fits;                         // false below 8 rows or 12 columns: nothing but "Resize terminal"
    int header, transcript, transcript_rows, status, rule, composer, composer_rows;
    int footer;                        // -1 when the screen is too short for it
};

struct layout layout_compute(const struct app *app);
// The popup for a list of count entries above the status line: the command suggestions or the model picker.
// height 0 when there is no room.
struct rect layout_menu(const struct layout *layout, size_t count);
