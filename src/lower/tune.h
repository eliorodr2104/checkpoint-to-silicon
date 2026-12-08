// Runtime thresholds and constants measured on the target with the linked binary (the lowering's autotuning): which
// prefill path from how many tokens, for speed and for energy; how many threads; whether the E cluster's SME unit
// helps; the pool, SME and Metal constants; the cost of a verification pass per draft depth. Written into schedule.h
// as TUNE_* and the runtime's own names.
#pragma once

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#include "../emit/link.h"
#include "../eval/eval.h"
#include "../target/target.h"

enum { TUNE_LENGTHS = 14, TUNE_THREAD_COUNTS = 4, TUNE_STEPS = 8, TUNE_SHARES = 4 };

// Constants chosen by A/B runs against the runtime's default (tune.c lists the candidates), in env units.
enum { KNOB_UNIT, KNOB_PREFETCH, KNOB_SMALL, KNOB_ATTEND, KNOB_SPIN, KNOB_SME_WIDE, KNOB_SME_INT16,
       KNOB_GPU_GROUPS, KNOB_GPU_SHORT, KNOB_GPU_SPLIT, KNOB_GPU_STAGING, KNOB_KV, KNOB_KIVI_FROM,
       KNOB_EXPERT_PREFETCH, KNOB_EXPERT_SLOTS, TUNE_KNOBS };

struct tuning {
    bool measured;               // false: M4 defaults for targets without host measurements
    bool speed;                  // TUNE_PREFER: the preference auto starts with (compile --prefer), false: eco
    bool sweeps_cached;           // pool, KV, SME and applicable expert streaming choices came from the cache
    bool expert_tuned;             // the expert settings were compared under expert_budget
    bool complete_cached;         // all tuning measurements came from a completed run
    bool serial_abba;             // a shared --memory cap requires one measurement server at a time
    unsigned sme_tokens, sme_tokens_eco, sme_units, threads;
    unsigned gpu_tokens, gpu_tokens_serve, gpu_tokens_eco, gpu_tokens_eco_serve;  // 0: never the GPU
    unsigned split_tokens, split_tokens_serve, split_tokens_eco, split_tokens_eco_serve;  // 0: never SME + GPU
    double split_share;                                        // the GPU's share of a split pass's tokens
    size_t expert_budget;                                      // MODEL_BUDGET of every measurement (0: the default)
    size_t native_memory;                                      // full --memory room after the compiler footprint (0: uncapped)
    size_t native_memory_limit;                                // optional smaller inherited per-process cap
    unsigned knobs[TUNE_KNOBS];
    // What the choices came from (milliseconds and joules, the process's plus the GPU's, unless noted).
    unsigned lengths[TUNE_LENGTHS];
    double neon_ms[TUNE_LENGTHS], sme_ms[TUNE_LENGTHS], gpu_ms[TUNE_LENGTHS], gpu_mapping_ms;
    double neon_j[TUNE_LENGTHS], sme_j[TUNE_LENGTHS], gpu_j[TUNE_LENGTHS], gpu_mapping_j;
    double split_ms[TUNE_LENGTHS], split_j[TUNE_LENGTHS], shares[TUNE_SHARES], share_ms[TUNE_SHARES];  // at 512 tokens
    double units_ms[2], units_joules[2];                      // 512-token prefill with 1 and 2 SME units
    unsigned thread_counts[TUNE_THREAD_COUNTS];
    double decode_ms[TUNE_THREAD_COUNTS], decode_mj[TUNE_THREAD_COUNTS];  // per token
    unsigned steps[TUNE_STEPS];
    double verify_cost[TUNE_STEPS];  // a K-token verification pass over one decode token (TUNE_VERIFY_COST)
    double verify_cost_long[TUNE_STEPS];  // the same at LONG_CONTEXT positions (TUNE_VERIFY_COST_LONG)
    double seconds;
    double cached_seconds;                                    // runtime of the completed measurements being reused
    char sweeps[4096];                                         // the A/B runs per constant, as JSON members
};

// Inputs that identify the model and its measured runtime choices.
struct tune_inputs {
    const char *schedule, *weights, *runtime_id;
    const char *metallib;  // compiled library passed to the linker, NULL for CPU-only builds
    struct file_hash **payload_hash, **experts_hash;
};

struct tune_cache {
    char id[65];
    char *sweeps, *complete;
    int sweep_fd, complete_fd;  // exact receipts used during this tune, retained through native validation
    bool save_sweeps, save_complete, initial_gpu;
};

// panels: the test split's ids; tune scores rows from the first 8192 tokens of each language.
bool tuning_runtime_id(char id[65]);
void tune(const char *binary, const struct target *target, const struct panels *panels, const struct tune_inputs *inputs,
          struct tuning *tuning, struct tune_cache *cache);
void tuning_finish_cache(struct tune_cache *cache, const struct tuning *tuning, bool agrees, const char *runtime_id);
void tuning_defaults(struct tuning *tuning, bool sme2);
void tuning_defines(FILE *out, const struct tuning *tuning);
void tuning_json(FILE *out, const struct tuning *tuning);
