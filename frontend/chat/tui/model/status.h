// What the status line and the /status popup show. Speed and runtime facts come from the backend, the machine part
// is read from the OS (core/machine).
#pragma once

#include <stdbool.h>
#include <stddef.h>

#include "core/machine.h"

struct status {
    // The last reply the backend reported. NAN where it did not say.
    double decode_tps, prefill_tps;       // tokens per second
    double prompt_tokens, reused_tokens;  // how many of the prompt's tokens a cache already held
    double ttft_ms;                       // from the prompt to the first token
    double ssd_wait_ms;                   // time the reply waited for weights read from the SSD
    double cache_hit;                     // percent of expert reads served from memory
    double kv_hot, kv_cold;               // bytes of the KV cache in RAM and on the SSD
    bool live;                            // decode_tps is the speed of the running reply
    int sme;                              // 1 on, 0 off, -1 unknown
    struct machine machine;
};

// Everything unknown.
void status_init(struct status *status);
// Forgets what the backend reported and keeps the machine: a new report, another conversation or another model.
void status_forget(struct status *status);
// Applies a STATUS frame: "key value" lines. Keys: decode_tps, prefill_tps, prompt_tokens, reused_tokens, ttft_ms,
// ssd_wait_ms, cache_hit_pct, kv_hot_bytes, kv_cold_bytes, sme (on|off). Unknown keys are ignored, so the backend can
// add more. NUL-terminates wire[size]. False if a known key has a malformed value.
bool status_parse(struct status *status, char *wire, size_t size);
