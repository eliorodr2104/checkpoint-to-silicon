// The prompt at the bottom, or the allow/decline question while a tool action waits for confirmation.
// The prompt grows with its text up to half the screen, then scrolls. Editing is in prompt_editor, the
// slash-command suggestions are in command_menu.
#pragma once

struct app;

// Rows the composer takes now: 1 to half the screen, fewer as text is deleted.
int composer_view_rows(const struct app *app);
// Cells available to the text of one row.
int composer_view_width(void);
// Draws the rows and places the cursor.
void composer_view_draw(struct app *app);
