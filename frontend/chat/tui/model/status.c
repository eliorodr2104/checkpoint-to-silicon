#include "core/platform.h"
#include "model/status.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

void status_init(struct status *status)
{
    *status = (struct status){.decode_tps = NAN, .prefill_tps = NAN, .sme = -1, .ssd_wait_ms = NAN, .cache_hit = NAN};
    machine_init(&status->machine);
}

// The rate after "label N tok · " in a STATS line, or NAN.
static double rate_after(const char *text, size_t size, const char *label)
{
    char line[256];
    if (size >= sizeof(line)) size = sizeof(line) - 1;
    memcpy(line, text, size);
    line[size] = '\0';
    const char *at = strstr(line, label), *dot = at ? strstr(at, "· ") : NULL;
    if (!dot) return NAN;
    char *end;
    const double rate = strtod(dot + strlen("· "), &end);
    return end != dot + strlen("· ") && !strncmp(end, " tok/s", 6) && rate >= 0 ? rate : NAN;
}

bool status_read_stats(struct status *status, const char *text, size_t size)
{
    const double prefill = rate_after(text, size, "Prefill "), decode = rate_after(text, size, "Decode ");
    if (!isnan(prefill)) status->prefill_tps = prefill;
    if (!isnan(decode)) status->decode_tps = decode;
    status->live = false;
    return !isnan(prefill) || !isnan(decode);
}

static bool number(const char *value, double *out)
{
    char *end;
    const double n = strtod(value, &end);
    if (end == value || *end || !isfinite(n) || n < 0) return false;
    *out = n;
    return true;
}

bool status_parse(struct status *status, char *wire, size_t size)
{
    wire[size] = '\0';
    for (char *line = wire, *next; line && *line; line = next) {
        next = strchr(line, '\n');
        if (next) *next++ = '\0';
        char *value = strchr(line, ' ');
        if (!value) continue;
        *value++ = '\0';
        bool ok = true;
        if (!strcmp(line, "decode_tps")) { ok = number(value, &status->decode_tps); status->live = ok; }
        else if (!strcmp(line, "prefill_tps")) ok = number(value, &status->prefill_tps);
        else if (!strcmp(line, "ssd_wait_ms")) ok = number(value, &status->ssd_wait_ms);
        else if (!strcmp(line, "cache_hit_pct")) ok = number(value, &status->cache_hit) && status->cache_hit <= 100;
        else if (!strcmp(line, "sme")) {
            ok = !strcmp(value, "on") || !strcmp(value, "off");
            if (ok) status->sme = !strcmp(value, "on");
        }
        if (!ok) return false;
    }
    return true;
}
