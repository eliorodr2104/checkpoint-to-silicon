// What the status line and the /status popup show. Speed and runtime facts come from the backend, the machine part
// is read from the OS (core/machine). NAN or -1 means not reported.
#pragma once

#include <stdbool.h>
#include <stddef.h>

#include "core/machine.h"

struct status {
    double decode_tps, prefill_tps;  // tokens per second of the last reply (STATS) or of this one (STATUS)
    bool live;                       // decode_tps came from a STATUS frame of the running reply
    int sme;                         // 1 on, 0 off, -1 unknown
    double ssd_wait_ms;              // time the reply waited for weights read from the SSD
    double cache_hit;                // percent of expert reads served from memory
    struct machine machine;
};

// Everything unknown.
void status_init(struct status *status);
// Reads the speeds from a STATS line: "Prefill 12 tok · 128.0 tok/s   Decode 40 tok · 16.0 tok/s". Either part
// may be missing. False if neither is there.
bool status_read_stats(struct status *status, const char *text, size_t size);
// Applies a STATUS frame: "key value" lines. Keys: decode_tps, prefill_tps, sme (on|off), ssd_wait_ms,
// cache_hit_pct. Unknown keys are ignored, so the backend can add more. NUL-terminates wire[size]. False if a
// known key has a malformed value.
bool status_parse(struct status *status, char *wire, size_t size);
