// The scrolling conversation. Lazy: each message's height is cached under a key of what changes it (its lengths,
// tool states, the width and the view toggles), so a frame only lays out messages that changed and draws only the
// ones on screen. app->top is the first visible line, app->shown the last top that fills the view, app->follow
// keeps the view at the bottom as text arrives.
#pragma once

struct app;

void transcript_view_draw(struct app *app, int row, int rows, int width);
// Moves the view by lines (negative: up). Reaching the bottom follows new text again; leaving it stops following.
void transcript_view_scroll(struct app *app, int lines);
