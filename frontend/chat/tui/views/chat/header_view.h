// The top row: the product name, the workspace (cut on the left when it does not fit) and what the session can do
// in it ("file tools" or "chat only", from READY).
#pragma once

struct app;

void header_view_draw(const struct app *app);
