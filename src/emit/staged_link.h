#pragma once
#include <stdbool.h>

struct model;
struct gate_source_identity;

struct staged_link_request {
    const struct model *model;
    const struct gate_source_identity *source;
    const char *manifest, *generation, *lower, *output, *cpu;
    unsigned domains;
    const char *qsa_weights, *dflash;
    bool mixed_hyper;
    unsigned compact;  // 0 original, 1 mixed, otherwise FFN width with Q4 selector tables
    const char *draft_routes, *expert_order;
};

void link_staged_package(const struct staged_link_request *request);
