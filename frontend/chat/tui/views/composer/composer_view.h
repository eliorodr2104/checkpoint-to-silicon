// The prompt line at the bottom, or the allow/decline question while a tool action waits for confirmation.
// Editing the prompt is in prompt_editor, the slash-command suggestions are in command_menu.
#pragma once

struct app;

// Draws the line and places the cursor.
void composer_view_draw(struct app *app);
