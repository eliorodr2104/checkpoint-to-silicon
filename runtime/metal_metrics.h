#pragma once
#include <stdio.h>
#include <string.h>

// The legacy mask occupies bits 0..7. The two independent switches follow, then the dense stages.
enum metal_op {
    M_RESIDUAL, M_MESSAGE, M_BF16, M_CONV, M_EXPERT, M_QK, M_MESSAGE_FULL, M_ATTENTION, M_SHARED, M_HYPER,
    M_Q, M_K, M_V, M_O, M_GATE, M_UP, M_DOWN, M_PREPARE, M_ROPE, M_ATTEND, M_ADD, M_COUNT
};
struct gpu_hybrid_metrics {
    unsigned commands, dispatch[M_COUNT], rejected[M_COUNT], split;
    double device_ms, wait_ms;
    size_t expert_rows, weight_stage, activation_stage;
    const char *failure;
};
struct metal_request {
    const char *backend, *reason;
    unsigned mask, available;
};
static inline void metal_report(FILE *f, struct metal_request request, struct gpu_hybrid_metrics m)
{
    static const char *const names[M_COUNT] = {
        "residual","message","bf16","conv","expert","qk","message_full","attention","shared","hyper",
        "q","k","v","o","gate","up","down","prepare","rope","attend","add"
    };
    unsigned coverage = 0, dispatches = 0;
    fprintf(f, ",\"metal_op_coverage\":{");
    for (unsigned i = 0; i < M_COUNT; ++i) {
        fprintf(f, "%s\"%s\":%u", i ? "," : "", names[i], m.dispatch[i]);
        dispatches += m.dispatch[i];
        if (m.dispatch[i]) coverage |= 1u << i;
    }
    fprintf(f, "},\"metal_op_fallbacks\":{");
    unsigned refused = 0;
    for (unsigned i = 0; i < M_Q; ++i) {
        fprintf(f, "%s\"%s\":%u", i ? "," : "", names[i], m.rejected[i]);
        refused += m.rejected[i];
    }
    const unsigned hybrid = coverage & ((1u << M_Q) - 1);
    const char *ran = !m.commands || !dispatches ? "cpu" : m.split ? "split" : hybrid ? "hybrid" : "gpu";
    const char *why = m.failure ? m.failure : request.reason;
    const int requested = !strcmp(request.backend, "gpu") || !strcmp(request.backend, "split") || !strcmp(request.backend, "hybrid");
    if (!why && requested) {
        if (!request.available) why = "unavailable";
        else if (!strcmp(ran, "cpu")) why = "no-work";
        else if (refused || strcmp(ran,request.backend) || (coverage & request.mask) != request.mask) why = "partial";
    }
    fprintf(f, "},\"metal_requested_backend\":\"%s\",\"metal_available\":%s,\"metal_executed_backend\":\"%s\","
            "\"metal_requested_mask\":%u,\"metal_executed_mask\":%u,\"metal_fallback_reason\":\"%s\","
            "\"metal_commands\":%u,\"metal_dispatches\":%u,\"metal_device_ms\":%.6f,\"metal_cpu_wait_ms\":%.6f,"
            "\"metal_expert_rows\":%zu,\"metal_weight_stage_bytes\":%zu,\"metal_activation_stage_bytes\":%zu",
            request.backend, request.available ? "true" : "false", ran, request.mask, hybrid,
            why ? why : "", m.commands, dispatches, m.device_ms, m.wait_ms, m.expert_rows, m.weight_stage, m.activation_stage);
}
