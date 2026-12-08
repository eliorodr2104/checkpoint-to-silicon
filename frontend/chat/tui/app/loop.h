// The event loop: waits for keys, backend output and signals, then redraws.
#pragma once

struct app;

// Runs until the user quits and the backend process is gone.
void app_run(struct app *app);
