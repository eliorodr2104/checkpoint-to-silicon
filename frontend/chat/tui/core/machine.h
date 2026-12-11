// The machine as macOS reports it to an ordinary user: memory and CPU of the backend process and its children,
// system memory and pressure, CPU and GPU load, SME hardware. No privileges and no subprocess.
#pragma once

#include <stdbool.h>
#include <stdint.h>
#include <sys/types.h>

struct machine {
    bool backend_known;           // backend_bytes and backend_cpu describe a running backend
    uint64_t backend_bytes;       // physical footprint of the backend and all its descendants
    double backend_cpu;           // percent of one core, summed over those processes
    uint64_t system_used, system_total, swap_used;  // bytes; used as Activity Monitor counts it
    int pressure;                 // 1 normal, 2 warn, 4 critical, 0 unknown
    double system_cpu;            // percent of all cores, NAN until two samples exist
    double gpu;                   // device utilization percent, NAN if unavailable
    int sme_hardware;             // 1 the CPU has SME, 0 it does not, -1 unknown

    // Counters of the previous sample, for the rates
    int64_t sampled_ms;
    uint64_t backend_cpu_ns, cpu_busy, cpu_total;
};

void machine_init(struct machine *machine);
// Takes a sample. backend <= 0 means no backend runs. now_ms is clock_ms().
void machine_sample(struct machine *machine, pid_t backend, int64_t now_ms);
