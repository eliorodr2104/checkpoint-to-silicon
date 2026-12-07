// Speed and energy of a compiled binary: it runs in `serve` (weights mapped once) and answers `bench` requests; the
// energy of a request is the change of the process's ri_energy_nj (CPU and SME) and, apart, of the GPU energy channel
// of IOReport (whole system); neither needs privileges.
#pragma once

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <sys/types.h>

// For one native child, measure the compiler's footprint and format its remaining --memory allowance for env.
// When a smaller MODEL_MEMORY (or QWEN_MEMORY) is already set, keep it. False when --memory is not set.
bool native_memory_setting(char out[48]);
size_t native_memory_room(void);  // bytes available under --memory, or 0 when uncapped
size_t native_memory_limit(void); // explicit MODEL_MEMORY or QWEN_MEMORY, in bytes, or 0 when unset

// gpu_energy: measure the GPU's energy per request (false after server_open: tuning reads only times, and a sample
// waits for the GPU counter to settle, 30 ms to ~1 s per request).
struct server {
    pid_t pid;
    int in, out;
    char *buffer;
    size_t used, capacity;
    bool gpu_energy, retry_memory, memory_failed;
};

// settings: "NAME=VALUE" strings (NULL-terminated, or NULL) added to an environment cleared of MODEL_* and QWEN_*.
void server_open(struct server *server, const char *binary, const char *const *settings);
void server_close(struct server *server);

struct measurement {
    double prefill_ms, decode_ms, joules, gpu_joules;  // joules: the process (CPU, SME); gpu_joules: the GPU (NAN: unknown)
    unsigned decode_steps, accepted_drafts;
    unsigned reused_tokens;
    bool verify_reusable;
};
// Prefill of ids[0..prompt), then count - prompt teacher-forced decode steps (MODEL_BENCH_STEP tokens each).
struct measurement server_bench(struct server *server, const uint32_t *ids, unsigned count, unsigned prompt);
// The same teacher-forced suffix with a per-request depth. The runtime may keep an identical, rewindable prompt.
struct measurement server_verify(struct server *server, const uint32_t *ids, unsigned count, unsigned prompt, unsigned step);
// Greedy generation of up to limit tokens after ids[0..prompt) (MODEL_DRAFT applies): decode_ms, decode_steps and
// accepted_drafts cover the generated tokens.
struct measurement server_generate(struct server *server, const uint32_t *ids, unsigned prompt, unsigned limit);
// The process's energy since it started (CPU and SME), joules.
double server_joules(const struct server *server);
// The best (fastest by prefill + decode) of repeats runs, after one warm-up run.
struct measurement server_best(struct server *server, const uint32_t *ids, unsigned count, unsigned prompt, int repeats);

// What the report shows: prefill at 128, 512 and 1024 prompt tokens and decode after a 128-token prompt, in the
// binary's default configuration. Energy is the process's (CPU and SME), and the GPU's apart (whole system, IOReport).
enum { PERFORMANCE_PROMPTS = 3, PERFORMANCE_DECODE = 256 };
struct performance {
    unsigned prompts[PERFORMANCE_PROMPTS];
    double prefill_tps[PERFORMANCE_PROMPTS], prefill_mj[PERFORMANCE_PROMPTS];  // tokens per second, mJ per token
    double prefill_gpu_mj[PERFORMANCE_PROMPTS];                                 // GPU, NAN where unknown
    double decode_tps, decode_mj, decode_gpu_mj;
};
// ids: at least 1024 + 1 tokens.
void performance_measure(const char *binary, const uint32_t *ids, size_t count, struct performance *performance);
void performance_json(FILE *out, const struct performance *performance);
