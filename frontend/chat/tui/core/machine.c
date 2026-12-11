#include "core/platform.h"
#include "core/machine.h"

#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#include <libproc.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <math.h>
#include <sys/sysctl.h>

void machine_init(struct machine *machine)
{
    *machine = (struct machine){.system_cpu = NAN, .gpu = NAN, .sme_hardware = -1};
    int sme = 0;
    size_t size = sizeof(sme);
    if (!sysctlbyname("hw.optional.arm.FEAT_SME", &sme, &size, NULL, 0)) machine->sme_hardware = sme != 0;
}

// Footprint and CPU time of pid and its descendants. depth bounds the walk.
static void add_tree(pid_t pid, uint64_t *bytes, uint64_t *cpu_ticks, int depth)
{
    struct rusage_info_v2 usage;
    if (proc_pid_rusage(pid, RUSAGE_INFO_V2, (rusage_info_t *)&usage)) return;
    *bytes += usage.ri_phys_footprint;
    *cpu_ticks += usage.ri_user_time + usage.ri_system_time;
    pid_t children[64];
    const int count = depth ? proc_listchildpids(pid, children, sizeof(children)) : 0;
    for (int i = 0; i < count && i < 64; i++) add_tree(children[i], bytes, cpu_ticks, depth - 1);
}

static void sample_backend(struct machine *machine, pid_t backend, double elapsed_ns)
{
    uint64_t bytes = 0, ticks = 0;
    if (backend > 0) add_tree(backend, &bytes, &ticks, 4);
    static mach_timebase_info_data_t base;
    if (!base.denom) (void)mach_timebase_info(&base);
    const uint64_t ns = base.denom ? ticks * base.numer / base.denom : 0;
    const bool had = machine->backend_known;
    machine->backend_known = bytes > 0;
    machine->backend_bytes = bytes;
    machine->backend_cpu = had && elapsed_ns > 0 && ns >= machine->backend_cpu_ns
        ? 100.0 * (double)(ns - machine->backend_cpu_ns) / elapsed_ns : 0;
    machine->backend_cpu_ns = ns;
}

static void sample_memory(struct machine *machine)
{
    vm_statistics64_data_t vm;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    uint64_t total = 0;
    size_t size = sizeof(total);
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vm, &count) == KERN_SUCCESS &&
        !sysctlbyname("hw.memsize", &total, &size, NULL, 0)) {
        const uint64_t app = vm.internal_page_count > vm.purgeable_count ? vm.internal_page_count - vm.purgeable_count : 0;
        machine->system_used = (app + vm.wire_count + vm.compressor_page_count) * (uint64_t)vm_kernel_page_size;
        machine->system_total = total;
    }
    struct xsw_usage swap;
    size = sizeof(swap);
    if (!sysctlbyname("vm.swapusage", &swap, &size, NULL, 0)) machine->swap_used = swap.xsu_used;
    int level = 0;
    size = sizeof(level);
    machine->pressure = sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &size, NULL, 0) ? 0 : level;
}

static void sample_cpu(struct machine *machine)
{
    host_cpu_load_info_data_t load;
    mach_msg_type_number_t count = HOST_CPU_LOAD_INFO_COUNT;
    if (host_statistics(mach_host_self(), HOST_CPU_LOAD_INFO, (host_info_t)&load, &count) != KERN_SUCCESS) return;
    const uint64_t busy = (uint64_t)load.cpu_ticks[CPU_STATE_USER] + load.cpu_ticks[CPU_STATE_SYSTEM] + load.cpu_ticks[CPU_STATE_NICE];
    const uint64_t total = busy + load.cpu_ticks[CPU_STATE_IDLE];
    if (machine->cpu_total && total > machine->cpu_total && busy >= machine->cpu_busy)
        machine->system_cpu = 100.0 * (double)(busy - machine->cpu_busy) / (double)(total - machine->cpu_total);
    machine->cpu_busy = busy;
    machine->cpu_total = total;
}

// "Device Utilization %" from the GPU driver's PerformanceStatistics, as Activity Monitor reads it.
static double gpu_utilization(void)
{
    io_iterator_t services;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("IOAccelerator"), &services) != KERN_SUCCESS)
        return NAN;
    double percent = NAN;
    for (io_object_t service; isnan(percent) && (service = IOIteratorNext(services));) {
        CFTypeRef stats = IORegistryEntryCreateCFProperty(service, CFSTR("PerformanceStatistics"), kCFAllocatorDefault, 0);
        if (stats && CFGetTypeID(stats) == CFDictionaryGetTypeID()) {
            CFTypeRef value = CFDictionaryGetValue(stats, CFSTR("Device Utilization %"));
            long long n;
            if (value && CFGetTypeID(value) == CFNumberGetTypeID() && CFNumberGetValue(value, kCFNumberLongLongType, &n))
                percent = (double)n;
        }
        if (stats) CFRelease(stats);
        IOObjectRelease(service);
    }
    IOObjectRelease(services);
    return percent;
}

void machine_sample(struct machine *machine, pid_t backend, int64_t now_ms)
{
    const double elapsed_ns = machine->sampled_ms ? (double)(now_ms - machine->sampled_ms) * 1e6 : 0;
    machine->sampled_ms = now_ms;
    sample_backend(machine, backend, elapsed_ns);
    sample_memory(machine);
    sample_cpu(machine);
    machine->gpu = gpu_utilization();
}
