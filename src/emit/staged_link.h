#pragma once

struct model;
struct gate_source_identity;

struct staged_link_request {
    const struct model *model;
    const struct gate_source_identity *source;
    const char *manifest, *generation, *lower, *output, *cpu;
    unsigned domains;
    const char *qsa_weights;
};

void link_staged_package(const struct staged_link_request *request);
