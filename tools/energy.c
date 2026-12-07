/* Build: xcrun clang -O2 energy.c -o energy -lIOReport -framework CoreFoundation
 * Energy meter without sudo: energy [--json] [--idle SECONDS] [--pid PID] -- command [args...]
 * Samples the IOReport "Energy Model" group (as macmon does) before and after the command and
 * reports joules and watts for CPU, GPU, ANE, DRAM. These are SYSTEM-WIDE: other load counts too.
 *   cpu  = "CPU Energy" (PMGR total = ECPU + PCPU clusters = cores + ECPM/PCPM; the *DTL channels
 *          repeat the cores and *_SRAM read 0 on M4, so none of them is added again)
 *   gpu  = "GPU Energy" (AGX driver, nJ); if absent, PMGR "GPU" + "GPU SRAM"
 *   ane  = "ANE",  dram = "DRAM";  total = cpu + gpu + ane + dram (not DISP, AMCC, SOC_*, PCIe)
 * Per process: proc_pid_rusage(RUSAGE_INFO_V6) ri_energy_nj of the command (its own threads, not
 * grandchildren) and, with --pid, of an existing process such as Ollama's llama-server.
 * energy [--json] [--idle S] [--pid PID] --wait: no command; measures from the line "ready" on stdout
 * until stdin closes, for a request sent meanwhile to a persistent process such as `qwen serve`.
 * Text report goes to stderr; --json prints one "ENERGY {...}" line to stdout after the command.
 * Caveat (M4, macOS 27): unprivileged readers may see the PMGR mJ channels (CPU, ANE, DRAM) frozen
 * between rare updates; "GPU Energy" and ri_energy_nj stay live. pmgr_live flags a frozen run.
 */
#include <CoreFoundation/CoreFoundation.h>
#include <libproc.h>
#include <mach/mach_time.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

typedef struct __IOReportSubscriptionCF *IOReportSubscriptionRef;
CFMutableDictionaryRef IOReportCopyChannelsInGroup(CFStringRef, CFStringRef, uint64_t, uint64_t, uint64_t);
IOReportSubscriptionRef IOReportCreateSubscription(void *, CFMutableDictionaryRef, CFMutableDictionaryRef *, uint64_t, CFTypeRef);
CFDictionaryRef IOReportCreateSamples(IOReportSubscriptionRef, CFMutableDictionaryRef, CFTypeRef);
CFDictionaryRef IOReportCreateSamplesDelta(CFDictionaryRef, CFDictionaryRef, CFTypeRef);
int64_t IOReportSimpleGetIntegerValue(CFDictionaryRef, int32_t);
CFStringRef IOReportChannelGetChannelName(CFDictionaryRef);
CFStringRef IOReportChannelGetUnitLabel(CFDictionaryRef);
extern char **environ;

enum { CPU, GPU, ANE, DRAM, TOTAL, N };
static const char *names[N] = {"cpu", "gpu", "ane", "dram", "total"};
typedef struct { double j[N]; } Energy;
typedef struct { double t; CFDictionaryRef s; } Sample;

static IOReportSubscriptionRef sub;
static CFMutableDictionaryRef chans;

static double now(void) { return clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) / 1e9; }
static Sample sample(void) { return (Sample){now(), IOReportCreateSamples(sub, chans, NULL)}; }

static double unit_scale(CFStringRef u) {   /* to joules */
    if (!u) return 0;
    if (CFStringCompare(u, CFSTR("mJ"), 0) == 0) return 1e-3;
    if (CFStringCompare(u, CFSTR("uJ"), 0) == 0) return 1e-6;
    if (CFStringCompare(u, CFSTR("nJ"), 0) == 0) return 1e-9;
    return 0;
}

static Energy delta(Sample a, Sample b) {
    Energy e = {0};
    double gpu_pmgr = 0;
    int have_gpu_energy = 0;
    CFDictionaryRef d = IOReportCreateSamplesDelta(a.s, b.s, NULL);
    CFArrayRef arr = CFDictionaryGetValue(d, CFSTR("IOReportChannels"));
    for (CFIndex i = 0; arr && i < CFArrayGetCount(arr); i++) {
        CFDictionaryRef it = CFArrayGetValueAtIndex(arr, i);
        char n[128] = "";
        CFStringGetCString(IOReportChannelGetChannelName(it), n, sizeof n, kCFStringEncodingUTF8);
        double v = IOReportSimpleGetIntegerValue(it, 0) * unit_scale(IOReportChannelGetUnitLabel(it));
        if (!strcmp(n, "CPU Energy")) e.j[CPU] += v;
        else if (!strcmp(n, "GPU Energy")) e.j[GPU] += v, have_gpu_energy = 1;
        else if (!strcmp(n, "GPU") || !strcmp(n, "GPU SRAM")) gpu_pmgr += v;
        else if (!strcmp(n, "ANE")) e.j[ANE] += v;
        else if (!strcmp(n, "DRAM")) e.j[DRAM] += v;
    }
    if (!have_gpu_energy) e.j[GPU] = gpu_pmgr;
    e.j[TOTAL] = e.j[CPU] + e.j[GPU] + e.j[ANE] + e.j[DRAM];
    CFRelease(d);
    return e;
}

typedef struct { int ok; double j, user, sys; } Proc;
static double tick_s;   /* ri_*_time are mach absolute time units */
static Proc proc(pid_t pid) {
    struct rusage_info_v6 r;
    if (proc_pid_rusage(pid, RUSAGE_INFO_V6, (rusage_info_t *)&r)) return (Proc){0};
    return (Proc){1, r.ri_energy_nj / 1e9, r.ri_user_time * tick_s, r.ri_system_time * tick_s};
}
static Proc proc_sub(Proc a, Proc b) { return (Proc){a.ok && b.ok, a.j - b.j, a.user - b.user, a.sys - b.sys}; }

static void jobj(FILE *f, const char *key, Energy e, double div) {
    fprintf(f, ",\"%s\":{", key);
    for (int k = 0; k < N; k++) fprintf(f, "%s\"%s\":%.4f", k ? "," : "", names[k], e.j[k] / div);
    fprintf(f, "}");
}
static void jproc(FILE *f, const char *key, Proc p, double secs) {
    if (p.ok) fprintf(f, ",\"%s\":{\"joules\":%.4f,\"watts\":%.4f,\"user_s\":%.4f,\"sys_s\":%.4f}",
                      key, p.j, p.j / secs, p.user, p.sys);
    else fprintf(f, ",\"%s\":null", key);
}
static void trow(const char *label, Energy e, double div, const char *unit) {
    fprintf(stderr, "%-18s", label);
    for (int k = 0; k < N; k++) fprintf(stderr, " %s %8.3f", names[k], e.j[k] / div);
    fprintf(stderr, "  %s\n", unit);
}
static void tproc(const char *label, Proc p, double secs) {
    if (p.ok) fprintf(stderr, "%-18s %.3f J  %.3f W  user %.3f s  sys %.3f s%s\n", label, p.j, p.j / secs,
                      p.user, p.sys, p.j == 0 ? "  (ri_energy_nj is 0: not filled)" : "");
    else fprintf(stderr, "%-18s unavailable\n", label);
}

int main(int argc, char **argv) {
    int json = 0, wait = 0, i = 1;
    double idle = 0;
    pid_t xpid = 0;
    for (; i < argc && strcmp(argv[i], "--"); i++) {
        if (!strcmp(argv[i], "--json")) json = 1;
        else if (!strcmp(argv[i], "--idle") && i + 1 < argc) idle = atof(argv[++i]);
        else if (!strcmp(argv[i], "--pid") && i + 1 < argc) xpid = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--wait")) wait = 1;
        else break;
    }
    if (wait ? i != argc : i >= argc - 1 || strcmp(argv[i], "--")) {
        fprintf(stderr, "usage: energy [--json] [--idle SECONDS] [--pid PID] -- command [args...]\n"
                        "       energy [--json] [--idle SECONDS] [--pid PID] --wait\n");
        return 2;
    }
    char **cmd = wait ? NULL : argv + i + 1;
    mach_timebase_info_data_t tb;
    mach_timebase_info(&tb);
    tick_s = (double)tb.numer / tb.denom / 1e9;

    CFMutableDictionaryRef group = IOReportCopyChannelsInGroup(CFSTR("Energy Model"), NULL, 0, 0, 0);
    sub = group ? IOReportCreateSubscription(NULL, group, &chans, 0, NULL) : NULL;
    if (!sub) { fprintf(stderr, "energy: IOReport Energy Model subscription failed\n"); return 1; }

    Energy idle_w = {0};
    if (idle > 0) {
        Sample a = sample();
        usleep((useconds_t)(idle * 1e6));
        Sample b = sample();
        idle_w = delta(a, b);
        for (int k = 0; k < N; k++) idle_w.j[k] /= b.t - a.t;
    }

    Proc x0 = xpid ? proc(xpid) : (Proc){0};
    Sample a = sample();
    Sample b;
    Proc pc = {0}, px;
    int status = 0;
    if (wait) {
        printf("ready\n");
        fflush(stdout);
        while (getchar() != EOF) {}
        b = sample();
        px = xpid ? proc_sub(proc(xpid), x0) : (Proc){0};
    } else {
        pid_t pid;
        int rc = posix_spawnp(&pid, cmd[0], NULL, NULL, cmd, environ);
        if (rc) { fprintf(stderr, "energy: cannot run %s: %s\n", cmd[0], strerror(rc)); return 127; }
        siginfo_t si;
        while (waitid(P_PID, pid, &si, WEXITED | WNOWAIT) && errno == EINTR) {}   /* zombie keeps rusage */
        b = sample();
        pc = proc(pid);
        px = xpid ? proc_sub(proc(xpid), x0) : (Proc){0};
        waitpid(pid, NULL, 0);
        status = si.si_code == CLD_EXITED ? si.si_status : 128 + si.si_status;
    }

    double secs = b.t - a.t;
    Energy e = delta(a, b), above = e;
    for (int k = 0; k < N; k++) above.j[k] -= idle_w.j[k] * secs;
    int pmgr_live = e.j[CPU] > 0 || e.j[DRAM] > 0;   /* PMGR counters may stall without root */

    if (json) {
        printf("ENERGY {\"seconds\":%.4f,\"status\":%d,\"pmgr_live\":%s", secs, status, pmgr_live ? "true" : "false");
        jobj(stdout, "joules", e, 1);
        jobj(stdout, "watts", e, secs);
        if (idle > 0) jobj(stdout, "idle_watts", idle_w, 1), jobj(stdout, "joules_above_idle", above, 1);
        jproc(stdout, "process", pc, secs);
        if (xpid) jproc(stdout, "pid", px, secs);
        printf("}\n");
    } else {
        fprintf(stderr, "--- energy: %.3f s, exit %d (system-wide, IOReport Energy Model)\n", secs, status);
        trow("joules", e, 1, "J");
        trow("watts", e, secs, "W");
        if (idle > 0) trow("idle watts", idle_w, 1, "W"), trow("joules above idle", above, 1, "J");
        tproc("process (child)", pc, secs);
        if (xpid) { char l[32]; snprintf(l, sizeof l, "pid %d", xpid); tproc(l, px, secs); }
    }
    if (!pmgr_live)
        fprintf(stderr, "energy: warning: PMGR channels (CPU/ANE/DRAM) did not advance; only GPU Energy "
                        "and process energy are valid for this run\n");
    return status;
}
