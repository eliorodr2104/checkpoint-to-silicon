#include "core/platform.h"
#include "model/status.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

void status_init(struct status *status)
{
    status_forget(status);
    machine_init(&status->machine);
}

void status_forget(struct status *status)
{
    const struct machine machine = status->machine;
    *status = (struct status){.decode_tps = NAN, .prefill_tps = NAN, .prompt_tokens = NAN, .reused_tokens = NAN,
                              .ttft_ms = NAN, .ssd_wait_ms = NAN, .cache_hit = NAN, .kv_hot = NAN, .kv_cold = NAN,
                              .sme = -1, .machine = machine};
}

bool status_parse(struct status *status, char *wire, size_t size)
{
    const struct { const char *key; double *value, most; } numbers[] = {
        {"decode_tps", &status->decode_tps, DBL_MAX}, {"prefill_tps", &status->prefill_tps, DBL_MAX},
        {"prompt_tokens", &status->prompt_tokens, DBL_MAX}, {"reused_tokens", &status->reused_tokens, DBL_MAX},
        {"ttft_ms", &status->ttft_ms, DBL_MAX}, {"ssd_wait_ms", &status->ssd_wait_ms, DBL_MAX},
        {"cache_hit_pct", &status->cache_hit, 100},
        {"kv_hot_bytes", &status->kv_hot, DBL_MAX}, {"kv_cold_bytes", &status->kv_cold, DBL_MAX},
    };
    wire[size] = '\0';
    for (char *line = wire, *next; line && *line; line = next) {
        next = strchr(line, '\n');
        if (next) *next++ = '\0';
        char *value = strchr(line, ' ');
        if (!value) continue;
        *value++ = '\0';
        if (!strcmp(line, "sme")) {
            if (strcmp(value, "on") && strcmp(value, "off")) return false;
            status->sme = !strcmp(value, "on");
        }
        for (size_t i = 0; i < sizeof(numbers) / sizeof(*numbers); i++) {
            if (strcmp(line, numbers[i].key)) continue;
            char *end;
            const double n = strtod(value, &end);
            if (end == value || *end || !(n >= 0 && n <= numbers[i].most)) return false;
            *numbers[i].value = n;
        }
        if (!strcmp(line, "decode_tps")) status->live = true;
    }
    return true;
}
