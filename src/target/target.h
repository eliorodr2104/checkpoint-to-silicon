// Target profile: the facts about the Mac a binary is compiled for. Measured on the host (`modelc probe`, a few seconds)
// or loaded from a saved profile or a named one. Model-dependent costs (prefill crossovers, decode threads) are not
// here: compile measures them on the linked binary (src/lower/tune.c).
#pragma once

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

struct target {
    char name[48];          // the chip ("Apple M4"), or the profile it came from
    char cpu[16];           // clang -mcpu value
    char source[96];        // "probe", "named profile m2 (published values)" or the JSON file it was loaded from
    bool sme2, i8mm, bf16;
    unsigned p_cores, e_cores, gpu_cores, line, page;
    uint64_t l2_p, l2_e, memory;
    // Measured peaks; 0 when unknown (named profiles hold only published facts).
    // [1] of each pair is the E cluster in the Darwin background band (eco mode, `taskpolicy -b`), whose clock is low.
    double smopa[2];        // SME int8 outer products, GOPS, one thread on the P / E cluster (0: no SME)
    double smopa_two;       // two full-priority threads together: the scheduler spreads them over both clusters' units
    double fmopa;           // SME fp32, GFLOPS, one P thread
    double usdot[2];        // NEON USDOT, GOPS per P / E core
    double bandwidth[5];    // memory read, GB/s: 1, 2 and 4 full-priority threads, all cores, the E cluster alone
    // The SSD, for expert streaming: only `modelc probe` measures it (target_probe_ssd); all 0 otherwise, and profiles
    // do not load it back yet. Extents of 1.31 and 3.21 MB (80 and 196 pages: a Qwen4 and an Inkling expert) at random
    // page-aligned offsets, queue depth 1, 4, 8, 16 (threads in blocking pread). GB/s over all threads; ms per read.
    struct {
        double gbs[3][2][4], ms[3][2][4];  // pread: cold with F_NOCACHE, cold through the page cache, page-cache hits
        double fault_gbs[3], fault_ms[3];  // cold faults of a mapping: sequential, random 1.31 MB extents on 1 and 8 threads
        double batch_ms[2];     // 16 parallel 16 KB reads (dispatch_apply, F_NOCACHE): median, 99th percentile
        double rdadvise_gbs;    // one thread: F_RDADVISE on 8 cold 3.21 MB extents, then pread them
        // The KV tier: cold F_NOCACHE random reads of 8, 16 and 64 KB at queue depth 1, 4, 16, 64 (GB/s, median and
        // 99th percentile ms of one read), then the prefill read-back: sequential 16 KB pages at depth 1 and 4.
        double kv_gbs[3][4], kv_p50_ms[3][4], kv_p99_ms[3][4];
        double prefill_gbs[2], prefill_p50_ms[2], prefill_p99_ms[2];
        double write_gbs;       // writing the test file, F_NOCACHE
        double file_gb, seconds;
    } ssd;
};

void target_probe(struct target *target);
// Adds the SSD measurements, on a temporary file of 2 GiB in dir (unlinked once open: gone even if probe dies).
void target_probe_ssd(struct target *target, const char *dir);
// spec: "host" (probe), a named profile ("m2", "m3", "m4"), or a JSON file written by target_json.
void target_load(struct target *target, const char *spec);
// Resolve the linker's CPU using the same profile rules. "host" identifies the chip without benchmarking it.
void target_for_link(struct target *target, const char *spec);
void target_json(FILE *out, const struct target *target);
