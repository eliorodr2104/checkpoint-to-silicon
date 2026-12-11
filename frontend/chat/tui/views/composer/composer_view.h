// The prompt at the bottom, in a rounded box, or the allow/decline question while a tool call waits for the user.
// The box's bottom border carries the keys of the current state (stop, allow, cancel), and nothing at rest.
// The prompt grows with its text up to half the screen, then scrolls. Editing is in prompt_editor, the
// slash-command suggestions are in command_menu.
#pragma once

struct app;
struct layout;

// Rows the composer wants for its text now; the layout caps them.
int composer_view_rows(const struct app *app);
// Cells available to the text of one row.
int composer_view_width(void);
// Draws the box and the rows, and places the cursor. Call it last, so the cursor stays in the prompt.
void composer_view_draw(struct app *app, const struct layout *layout);
