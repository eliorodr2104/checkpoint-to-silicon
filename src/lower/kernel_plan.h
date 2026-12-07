#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

struct kernel_tile { size_t columns; unsigned rows; };

// NEON i8mm, affine Q4 x int8 for one token. USDOT accumulates in int32 before the FP32 epilogue.
struct q4_kernel_plan { struct kernel_tile tile[3]; unsigned count; };
// NEON on the SME2 target, four FP32 vector accumulators per token. Scale storage selects the epilogue.
enum rms_weights { RMS_WEIGHTS_F16, RMS_WEIGHTS_F32 };
struct rms_kernel_plan { struct kernel_tile tile; enum rms_weights weights; };
struct driver_kernel_plan { struct q4_kernel_plan q4; struct rms_kernel_plan rms; };

enum { EMITTED_Q4_GROUP = 64, EMITTED_Q4_ROWS = 4, EMITTED_RMS_COLUMNS = 16 };

static bool kernel_emission_enabled(const char *setting)
{
    const char *enable = getenv(setting);
    return enable && !strcmp(enable, "1");
}

static struct q4_kernel_plan plan_q4(size_t width, size_t query, size_t hidden)
{
    struct q4_kernel_plan plan = {0};
    if (!kernel_emission_enabled("MODELC_EMIT_Q4")) return plan;
    const size_t widths[] = {width, query, hidden};
    for (unsigned i = 0; i < 3; ++i) {
        const size_t n = widths[i];
        if (!n || n % EMITTED_Q4_GROUP || (i && n == width) || (i == 2 && n == query)) continue;
        plan.tile[plan.count++] = (struct kernel_tile){n, EMITTED_Q4_ROWS};
    }
    return plan;
}

static struct rms_kernel_plan plan_rms(size_t width, enum rms_weights weights)
{
    const bool emitted = kernel_emission_enabled("MODELC_EMIT_RMS") && width && width % EMITTED_RMS_COLUMNS == 0;
    // Keep the simple driver's existing per-token residual and norm worker.
    const unsigned rows = weights == RMS_WEIGHTS_F32 ? 2 : 1;
    return (struct rms_kernel_plan){{width, emitted ? rows : 0}, weights};
}

static struct driver_kernel_plan plan_driver_kernels(size_t width, size_t query, size_t hidden, enum rms_weights weights)
{
    return (struct driver_kernel_plan){plan_q4(width, query, hidden), plan_rms(width, weights)};
}
