#pragma once
#include "../lower/lower.h"

void emit_dflash(const struct composition *target, const char *pin, struct payload *payload, FILE *schedule, char config_sha[65], unsigned compact);
