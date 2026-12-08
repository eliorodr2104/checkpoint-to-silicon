#include "target.h"

#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#include <arm_neon.h>
#include <arm_sme.h>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/mount.h>
#include <sys/resource.h>
#include <sys/sysctl.h>
#include <sys/wait.h>
#include <unistd.h>
#include <time.h>

#include "../common/json.h"
#include "../common/util.h"

static const double SECONDS = 0.25;  // per measurement

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

static uint64_t sysctl_number(const char *name)
{
    uint64_t value = 0;
    size_t size = sizeof(value);
    if (sysctlbyname(name, &value, &size, NULL, 0)) return 0;
    return size == 4 ? (uint32_t)value : value;
}

// Kernels keep everything in registers: 4 independent ZA tiles for SME (one tile reaches a quarter of the peak),
// 8 accumulators for NEON. Each returns its operation count.
__attribute__((target("sme2"))) __arm_new("za") __arm_locally_streaming static uint64_t smopa_burst(uint64_t n)
{
    svbool_t p = svptrue_b8();
    svint8_t a = svdup_s8(1), b = svdup_s8(2);
    for (uint64_t i = 0; i < n; ++i) {
        svmopa_za32_s8_m(0, p, p, a, b), svmopa_za32_s8_m(1, p, p, b, a);
        svmopa_za32_s8_m(2, p, p, a, a), svmopa_za32_s8_m(3, p, p, b, b);
    }
    return n * 4 * 2 * 4 * svcntw() * svcntw();
}

__attribute__((target("sme2"))) __arm_new("za") __arm_locally_streaming static uint64_t fmopa_burst(uint64_t n)
{
    svbool_t p = svptrue_b8();
    svfloat32_t a = svdup_f32(1), b = svdup_f32(0.5f);
    for (uint64_t i = 0; i < n; ++i) {
        svmopa_za32_f32_m(0, p, p, a, b), svmopa_za32_f32_m(1, p, p, b, a);
        svmopa_za32_f32_m(2, p, p, a, a), svmopa_za32_f32_m(3, p, p, b, b);
    }
    return n * 4 * 2 * svcntw() * svcntw();
}

__attribute__((target("i8mm"))) static uint64_t usdot_burst(uint64_t n)
{
    int32x4_t c[8];
    for (int k = 0; k < 8; ++k) c[k] = vdupq_n_s32(k);
    const uint8x16_t a = vdupq_n_u8(1);
    const int8x16_t b = vdupq_n_s8(2);
    for (uint64_t i = 0; i < n; ++i)
        for (int k = 0; k < 8; ++k) c[k] = vusdotq_s32(c[k], a, b);
    int32x4_t s = c[0];
    for (int k = 1; k < 8; ++k) s = vaddq_s32(s, c[k]);
    __asm__ volatile("" ::"w"(s));
    return n * 8 * 16 * 2;
}

static const uint8_t *stream;  // the bandwidth buffer, split evenly between the threads of a measurement
static size_t stream_bytes;

static uint64_t read_burst(unsigned thread, unsigned threads)
{
    const size_t share = stream_bytes / threads / 256 * 256;
    const uint8_t *from = stream + thread * share;
    uint32x4_t s0 = vdupq_n_u32(0), s1 = s0, s2 = s0, s3 = s0;
    for (size_t i = 0; i < share; i += 64) {
        s0 = vaddq_u32(s0, vld1q_u32((const uint32_t *)(from + i)));
        s1 = vaddq_u32(s1, vld1q_u32((const uint32_t *)(from + i + 16)));
        s2 = vaddq_u32(s2, vld1q_u32((const uint32_t *)(from + i + 32)));
        s3 = vaddq_u32(s3, vld1q_u32((const uint32_t *)(from + i + 48)));
    }
    uint32x4_t s = vaddq_u32(vaddq_u32(s0, s1), vaddq_u32(s2, s3));
    __asm__ volatile("" ::"w"(s));
    return share;
}

enum kernel { SMOPA, FMOPA, USDOT, READ };
struct run { enum kernel kernel; unsigned index, threads; _Atomic uint64_t *total; };

static void *worker(void *argument)
{
    const struct run *r = argument;
    uint64_t done = 0;
    for (const double end = now() + SECONDS; now() < end;)
        done += r->kernel == SMOPA ? smopa_burst(1 << 14) : r->kernel == FMOPA ? fmopa_burst(1 << 14)
              : r->kernel == USDOT ? usdot_burst(1 << 14) : read_burst(r->index, r->threads);
    atomic_fetch_add(r->total, done);
    return NULL;
}

// Operations (bytes for READ) per second, in billions, summed over user-interactive threads.
static double measure(enum kernel kernel, unsigned threads)
{
    // Keep an unmeasured peak at zero rather than reporting a capped run under the nominal thread count.
    if (threads > thread_cap()) return 0;
    const qos_class_t qos = QOS_CLASS_USER_INTERACTIVE;
    _Atomic uint64_t total = 0;
    pthread_t thread[64];
    struct run runs[64];
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_set_qos_class_np(&attr, qos, 0);
    check(threads && threads <= 64, "probe: %u threads", threads);
    const double start = now();
    for (unsigned i = 0; i < threads; ++i) {
        runs[i] = (struct run){kernel, i, threads, &total};
        check(pthread_create(thread + i, &attr, worker, runs + i) == 0, "probe: pthread_create failed");
    }
    for (unsigned i = 0; i < threads; ++i) pthread_join(thread[i], NULL);
    pthread_attr_destroy(&attr);
    return total / (now() - start) / 1e9;
}

static unsigned gpu_cores(void)
{
    unsigned cores = 0;
    io_iterator_t iterator;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("AGXAccelerator"), &iterator)) return 0;
    for (io_object_t service; (service = IOIteratorNext(iterator));) {
        CFTypeRef value = IORegistryEntryCreateCFProperty(service, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
        if (value && CFGetTypeID(value) == CFNumberGetTypeID()) CFNumberGetValue(value, kCFNumberIntType, &cores);
        if (value) CFRelease(value);
        IOObjectRelease(service);
    }
    IOObjectRelease(iterator);
    return cores;
}

// "Apple M4 Pro" -> "apple-m4"; chips clang does not know yet fall back to the newest it does.
static void cpu_name(const char *brand, char *cpu, size_t size)
{
    unsigned generation = 0;
    if (sscanf(brand, "Apple M%u", &generation) != 1 || generation < 1) generation = 4;
    snprintf(cpu, size, "apple-m%u", generation > 4 ? 4 : generation);
}

static void host_cpu(struct target *t)
{
    size_t size = sizeof(t->name);
    if (sysctlbyname("machdep.cpu.brand_string", t->name, &size, NULL, 0)) snprintf(t->name, sizeof(t->name), "unknown");
    cpu_name(t->name, t->cpu, sizeof(t->cpu));
    t->i8mm = sysctl_number("hw.optional.arm.FEAT_I8MM");
    check(t->i8mm, "target: this Mac has no FEAT_I8MM (USDOT); the runtime needs M2 or later");
}

void target_probe(struct target *t)
{
    memset(t, 0, sizeof(*t));
    host_cpu(t);
    snprintf(t->source, sizeof(t->source), "probe");
    t->sme2 = sysctl_number("hw.optional.arm.FEAT_SME2");
    t->bf16 = sysctl_number("hw.optional.arm.FEAT_BF16");
    t->p_cores = (unsigned)sysctl_number("hw.perflevel0.physicalcpu");
    t->e_cores = (unsigned)sysctl_number("hw.perflevel1.physicalcpu");
    t->l2_p = sysctl_number("hw.perflevel0.l2cachesize"), t->l2_e = sysctl_number("hw.perflevel1.l2cachesize");
    t->line = (unsigned)sysctl_number("hw.cachelinesize"), t->page = (unsigned)sysctl_number("hw.pagesize");
    t->memory = sysctl_number("hw.memsize");
    stream_bytes = (size_t)512 << 20;  // far beyond every cache
    uint8_t *buffer = checked_malloc(stream_bytes);
    memset(buffer, 1, stream_bytes);
    stream = buffer;
    // The E cluster: a child in the Darwin background band (as `taskpolicy -b`), which keeps every thread on the E
    // cores; a background QoS class alone does not. Forked before anything touches CoreFoundation or IOKit.
    double e[3] = {0, 0, 0};  // SMOPA, USDOT, bandwidth
    int fds[2];
    check(pipe(fds) == 0, "probe: pipe failed");
    const pid_t child = fork();
    check(child >= 0, "probe: fork failed");
    if (!child) {
        setpriority(PRIO_DARWIN_PROCESS, 0, PRIO_DARWIN_BG);
        e[0] = t->sme2 ? measure(SMOPA, 1) : 0, e[1] = measure(USDOT, 1), e[2] = measure(READ, t->e_cores);
        _exit(write(fds[1], e, sizeof(e)) == sizeof(e) ? 0 : 1);
    }
    close(fds[1]);
    int status;
    check(read(fds[0], e, sizeof(e)) == sizeof(e) && waitpid(child, &status, 0) == child && status == 0,
          "probe: the E-cluster measurement failed");
    close(fds[0]);
    if (t->e_cores) t->smopa[1] = e[0], t->usdot[1] = e[1], t->bandwidth[4] = e[2];

    if (t->sme2) {
        t->smopa[0] = measure(SMOPA, 1);
        t->smopa_two = measure(SMOPA, 2);
        t->fmopa = measure(FMOPA, 1);
    }
    t->usdot[0] = measure(USDOT, 1);
    const unsigned counts[3] = {1, 2, 4};
    for (int i = 0; i < 3; ++i) t->bandwidth[i] = measure(READ, counts[i] < t->p_cores ? counts[i] : t->p_cores);
    t->bandwidth[3] = measure(READ, t->p_cores + t->e_cores);
    free(buffer);
    stream = NULL;
    t->gpu_cores = gpu_cores();
}

// The SSD. Each cold measurement first evicts the file from the page cache, without purge: msync(MS_INVALIDATE) on a
// shared mapping drops its clean pages, and mincore must then find none. F_NOCACHE still serves resident pages, so
// without this a "cold" read can be RAM. Random extents follow a permutation of the file's slots: none is read twice.
static const size_t SSD_FILE = (size_t)2 << 30, SSD_PAGE = 16384, SSD_HOT = (size_t)256 << 20;
static const size_t EXTENTS[2] = {80 * 16384, 196 * 16384};
static const unsigned DEPTHS[4] = {1, 4, 8, 16};
// The KV storage probe measures random pages of 8, 16 and 64 KB at these depths, and the prefill read-back.
static const size_t KV_SIZES[3] = {8192, 16384, 65536};
static const unsigned KV_DEPTHS[4] = {1, 4, 16, 64}, PREFILL_DEPTHS[2] = {1, 4};
static const uint64_t PRIME = 2654435761u;  // k * PRIME % slots permutes the slots: no slot count is its multiple

static struct { int nocache, cached; const uint8_t *map; } ssd;  // two descriptors and a mapping of the test file

static double resident(size_t size)
{
    char *pages = checked_malloc(size / SSD_PAGE);
    check(mincore(ssd.map, size, pages) == 0, "probe: mincore failed");
    size_t count = 0;
    for (size_t i = 0; i < size / SSD_PAGE; ++i) count += pages[i] & 1;
    free(pages);
    return (double)count / (size / SSD_PAGE);
}

static void evict(void)
{
    check(msync((void *)ssd.map, SSD_FILE, MS_INVALIDATE) == 0 && resident(SSD_FILE) < 0.001,
          "probe: cannot evict the SSD test file from the page cache");
}

static uint8_t *aligned(size_t size)
{
    void *p = NULL;
    check(posix_memalign(&p, SSD_PAGE, size) == 0, "probe: out of memory");
    return memset(p, 0, size);
}

enum access { NOCACHE, BUFFERED, FAULT };
struct io {
    enum access access;
    size_t extent, span;  // reads of extent bytes in [0, span)
    bool sequential;      // file order instead of the permutation
    double end;
    double *latency;      // when set, each read's milliseconds, up to cap of them (the run ends there)
    uint64_t cap;
    _Atomic uint64_t next, reads, nanos, recorded;
};

static void *io_worker(void *argument)
{
    struct io *r = argument;
    uint8_t *buffer = r->access == FAULT ? NULL : aligned(r->extent);
    const uint64_t slots = r->span / r->extent;
    volatile uint8_t sink = 0;
    for (uint64_t k; now() < r->end && ((k = atomic_fetch_add(&r->next, 1)) < slots || r->access != FAULT);) {
        const size_t offset = (r->sequential ? k % slots : k * PRIME % slots) * r->extent;
        const double start = now();
        if (r->access == FAULT)
            for (size_t p = 0; p < r->extent; p += SSD_PAGE) sink += ssd.map[offset + p];
        else
            check(pread(r->access == NOCACHE ? ssd.nocache : ssd.cached, buffer, r->extent, (off_t)offset) ==
                  (ssize_t)r->extent, "probe: pread failed");
        const double seconds = now() - start;
        atomic_fetch_add(&r->nanos, (uint64_t)(seconds * 1e9));
        atomic_fetch_add(&r->reads, 1);
        if (r->latency) {
            const uint64_t i = atomic_fetch_add(&r->recorded, 1);
            if (i >= r->cap) break;
            r->latency[i] = seconds * 1e3;
        }
    }
    free(buffer);
    return NULL;
}

static void io_run(struct io *r, unsigned threads)
{
    pthread_t thread[64];
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INTERACTIVE, 0);
    r->end = now() + SECONDS;
    for (unsigned i = 0; i < threads; ++i)
        check(pthread_create(thread + i, &attr, io_worker, r) == 0, "probe: pthread_create failed");
    for (unsigned i = 0; i < threads; ++i) pthread_join(thread[i], NULL);
    pthread_attr_destroy(&attr);
}

// GB/s summed over the threads; *ms: mean time of one read (or one extent's faults).
static double io_measure(enum access access, size_t extent, size_t span, bool sequential, unsigned threads, double *ms)
{
    if (access != BUFFERED || span == SSD_FILE) evict();  // page-cache hits run on a warm span instead
    struct io r = {.access = access, .extent = extent, .span = span, .sequential = sequential};
    const double start = now();
    io_run(&r, threads);
    *ms = r.reads ? r.nanos / 1e6 / r.reads : 0;
    return r.reads * extent / (now() - start) / 1e9;
}

static int by_value(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

// Cold F_NOCACHE reads of one size, one result per queue depth: GB/s, and the median and 99th percentile of one read.
static double io_percentiles(size_t extent, bool sequential, unsigned threads, double *p50, double *p99)
{
    enum { CAP = 1 << 18 };
    double *latency = checked_malloc(CAP * sizeof(*latency));
    evict();
    struct io r = {.access = NOCACHE, .extent = extent, .span = SSD_FILE, .sequential = sequential, .latency = latency,
                   .cap = CAP};
    const double start = now();
    io_run(&r, threads);
    const double seconds = now() - start;
    const uint64_t n = r.reads < CAP ? r.reads : CAP;
    qsort(latency, n, sizeof(*latency), by_value);
    *p50 = n ? latency[n / 2] : 0, *p99 = n ? latency[n * 99 / 100] : 0;
    free(latency);
    return r.reads * extent / seconds / 1e9;
}

static void batch_lane(void *buffers, size_t lane)
{
    const off_t offset = (off_t)arc4random_uniform((uint32_t)(SSD_FILE / SSD_PAGE)) * SSD_PAGE;
    check(pread(ssd.nocache, (uint8_t *)buffers + lane * SSD_PAGE, SSD_PAGE, offset) == (ssize_t)SSD_PAGE,
          "probe: pread failed");
}

void target_probe_ssd(struct target *t, const char *dir)
{
    struct statfs fs;
    check(statfs(dir, &fs) == 0, "probe: --ssd %s: no such directory", dir);
    if ((double)fs.f_bavail * fs.f_bsize < 4.0 * SSD_FILE) {
        fprintf(stderr, "modelc: probe: SSD skipped, less than %zu GB free in %s\n", 4 * SSD_FILE >> 30, dir);
        return;
    }
    const double begin = now();
    char *path = path_join(dir, "modelc-ssd-XXXXXX");
    ssd.nocache = mkstemp(path);
    check(ssd.nocache >= 0, "probe: cannot create a file in %s", dir);
    ssd.cached = open(path, O_RDONLY);
    unlink(path);
    check(ssd.cached >= 0 && fcntl(ssd.nocache, F_NOCACHE, 1) == 0, "probe: cannot open %s", path);
    free(path);

    const size_t chunk = (size_t)4 << 20;
    uint8_t *data = aligned(chunk);
    arc4random_buf(data, chunk);
    double start = now();
    for (size_t offset = 0; offset < SSD_FILE; offset += chunk) {
        memcpy(data, &offset, sizeof(offset));
        check(pwrite(ssd.nocache, data, chunk, (off_t)offset) == (ssize_t)chunk && (offset + chunk < SSD_FILE ||
              fsync(ssd.nocache) == 0), "probe: cannot write the SSD test file (disk full?)");
    }
    t->ssd.write_gbs = SSD_FILE / (now() - start) / 1e9;
    free(data);
    ssd.map = mmap(NULL, SSD_FILE, PROT_READ, MAP_SHARED, ssd.cached, 0);
    check(ssd.map != MAP_FAILED, "probe: cannot map the SSD test file");

    for (int e = 0; e < 2; ++e)
        for (int q = 0; q < 4; ++q) {
            t->ssd.gbs[0][e][q] = io_measure(NOCACHE, EXTENTS[e], SSD_FILE, false, DEPTHS[q], &t->ssd.ms[0][e][q]);
            t->ssd.gbs[1][e][q] = io_measure(BUFFERED, EXTENTS[e], SSD_FILE, false, DEPTHS[q], &t->ssd.ms[1][e][q]);
        }
    t->ssd.fault_gbs[0] = io_measure(FAULT, EXTENTS[0], SSD_FILE, true, 1, &t->ssd.fault_ms[0]);
    t->ssd.fault_gbs[1] = io_measure(FAULT, EXTENTS[0], SSD_FILE, false, 1, &t->ssd.fault_ms[1]);
    t->ssd.fault_gbs[2] = io_measure(FAULT, EXTENTS[0], SSD_FILE, false, 8, &t->ssd.fault_ms[2]);

    for (int z = 0; z < 3; ++z)
        for (int q = 0; q < 4; ++q)
            t->ssd.kv_gbs[z][q] = io_percentiles(KV_SIZES[z], false, KV_DEPTHS[q], &t->ssd.kv_p50_ms[z][q],
                                                 &t->ssd.kv_p99_ms[z][q]);
    // Prefill read-back: a layer's 16 KB pages sit side by side and are read in order, layer after layer. The file is
    // the spill of 48 layers, so the run covers whole layers; the readers of depth 4 take consecutive pages.
    for (int q = 0; q < 2; ++q)
        t->ssd.prefill_gbs[q] = io_percentiles(SSD_PAGE, true, PREFILL_DEPTHS[q], &t->ssd.prefill_p50_ms[q],
                                               &t->ssd.prefill_p99_ms[q]);

    evict();
    enum { BATCHES = 256 };
    double batch[BATCHES];
    uint8_t *buffers = aligned(16 * SSD_PAGE);
    const dispatch_queue_t queue = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    for (int i = 0; i < BATCHES; ++i) {
        start = now();
        dispatch_apply_f(16, queue, buffers, batch_lane);
        batch[i] = (now() - start) * 1e3;
    }
    free(buffers);
    qsort(batch, BATCHES, sizeof(*batch), by_value);
    t->ssd.batch_ms[0] = batch[BATCHES / 2], t->ssd.batch_ms[1] = batch[BATCHES * 99 / 100];

    evict();
    const size_t extent = EXTENTS[1], slots = SSD_FILE / extent;
    uint8_t *buffer = aligned(extent);
    uint64_t k = 0;
    for (start = now(); now() < start + SECONDS && k + 8 <= slots; k += 8) {
        for (uint64_t j = k; j < k + 8; ++j) {
            struct radvisory advice = {(off_t)(j * PRIME % slots * extent), (int)extent};
            check(fcntl(ssd.cached, F_RDADVISE, &advice) == 0, "probe: F_RDADVISE failed");
        }
        for (uint64_t j = k; j < k + 8; ++j)
            check(pread(ssd.cached, buffer, extent, (off_t)(j * PRIME % slots * extent)) == (ssize_t)extent,
                  "probe: pread failed");
    }
    t->ssd.rdadvise_gbs = k * extent / (now() - start) / 1e9;

    evict();  // page-cache hits: a warm span of SSD_HOT, read once through the cache
    for (size_t offset = 0; offset < SSD_HOT; offset += extent)
        check(pread(ssd.cached, buffer, extent, (off_t)offset) > 0, "probe: pread failed");
    free(buffer);
    check(resident(SSD_HOT) > 0.99, "probe: the warm span of the SSD test file did not stay in the page cache");
    for (int e = 0; e < 2; ++e)
        for (int q = 0; q < 4; ++q)
            t->ssd.gbs[2][e][q] = io_measure(BUFFERED, EXTENTS[e], SSD_HOT, false, DEPTHS[q], &t->ssd.ms[2][e][q]);

    munmap((void *)ssd.map, SSD_FILE);
    close(ssd.nocache), close(ssd.cached);  // the last references: the file is gone
    t->ssd.file_gb = SSD_FILE / 1e9, t->ssd.seconds = now() - begin;
}

// Published facts of the base chips. M1 lacks I8MM (USDOT), which the runtime needs.
static const struct { const char *key; struct target t; } NAMED[] = {
    {"m2", {"Apple M2", "apple-m2", "", false, true, true, 4, 4, 0, 128, 16384, 16u << 20, 4u << 20, 0, {0}, 0, 0, {0}, {0}, {0}}},
    {"m3", {"Apple M3", "apple-m3", "", false, true, true, 4, 4, 0, 128, 16384, 16u << 20, 4u << 20, 0, {0}, 0, 0, {0}, {0}, {0}}},
    {"m4", {"Apple M4", "apple-m4", "", true, true, true, 4, 6, 10, 128, 16384, 16u << 20, 4u << 20, 0, {0}, 0, 0, {0}, {0}, {0}}},
};

void target_load(struct target *t, const char *spec)
{
    if (!strcmp(spec, "host")) return target_probe(t);
    for (size_t i = 0; i < sizeof(NAMED) / sizeof(*NAMED); ++i)
        if (!strcmp(spec, NAMED[i].key)) {
            *t = NAMED[i].t;
            snprintf(t->source, sizeof(t->source), "named profile %s (published values, nothing measured)", spec);
            return;
        }
    check(file_exists(spec), "--target %s: not host, m2, m3, m4 or a profile file", spec);
    char *text = read_text(spec, NULL);
    const char *error = NULL;
    struct json *j = json_parse(text, &error);
    check(j, "%s: %s", spec, error);
    memset(t, 0, sizeof(*t));
    snprintf(t->name, sizeof(t->name), "%s", json_string(j, "name", "unknown"));
    snprintf(t->cpu, sizeof(t->cpu), "%s", json_string(j, "cpu", "apple-m2"));
    snprintf(t->source, sizeof(t->source), "%s", spec);
    t->sme2 = json_bool(j, "sme2", false), t->i8mm = json_bool(j, "i8mm", true), t->bf16 = json_bool(j, "bf16", false);
    t->p_cores = (unsigned)json_number(j, "p_cores", 4), t->e_cores = (unsigned)json_number(j, "e_cores", 4);
    t->gpu_cores = (unsigned)json_number(j, "gpu_cores", 0);
    t->line = (unsigned)json_number(j, "cache_line", 128), t->page = (unsigned)json_number(j, "page", 16384);
    t->l2_p = (uint64_t)json_number(j, "l2_p", 0), t->l2_e = (uint64_t)json_number(j, "l2_e", 0);
    t->memory = (uint64_t)json_number(j, "memory", 0);
    t->smopa[0] = json_number(j, "smopa_p_gops", 0), t->smopa[1] = json_number(j, "smopa_e_gops", 0);
    t->smopa_two = json_number(j, "smopa_two_threads_gops", 0), t->fmopa = json_number(j, "fmopa_p_gflops", 0);
    t->usdot[0] = json_number(j, "usdot_p_core_gops", 0), t->usdot[1] = json_number(j, "usdot_e_core_gops", 0);
    const struct json *b = json_get(j, "bandwidth_gbs");
    for (size_t i = 0; b && b->type == JSON_ARRAY && i < b->count && i < 5; ++i) t->bandwidth[i] = b->items[i].number;
    check(t->i8mm, "%s: the runtime needs FEAT_I8MM (M2 or later)", spec);
    json_free(j);
    free(text);
}

void target_for_link(struct target *t, const char *spec)
{
    if (strcmp(spec, "host")) return target_load(t, spec);
    memset(t, 0, sizeof(*t));
    host_cpu(t);
}

void target_json(FILE *out, const struct target *t)
{
    fprintf(out,
            "{\"name\": \"%s\", \"cpu\": \"%s\", \"source\": \"%s\",\n"
            " \"sme2\": %s, \"i8mm\": %s, \"bf16\": %s, \"p_cores\": %u, \"e_cores\": %u, \"gpu_cores\": %u,\n"
            " \"cache_line\": %u, \"page\": %u, \"l2_p\": %llu, \"l2_e\": %llu, \"memory\": %llu,\n"
            " \"smopa_p_gops\": %.0f, \"smopa_e_gops\": %.0f, \"smopa_two_threads_gops\": %.0f, \"fmopa_p_gflops\": %.0f,\n"
            " \"usdot_p_core_gops\": %.0f, \"usdot_e_core_gops\": %.0f,\n"
            " \"bandwidth_gbs\": [%.1f, %.1f, %.1f, %.1f, %.1f]",
            t->name, t->cpu, t->source, t->sme2 ? "true" : "false", t->i8mm ? "true" : "false",
            t->bf16 ? "true" : "false", t->p_cores, t->e_cores, t->gpu_cores, t->line, t->page,
            (unsigned long long)t->l2_p, (unsigned long long)t->l2_e, (unsigned long long)t->memory, t->smopa[0],
            t->smopa[1], t->smopa_two, t->fmopa, t->usdot[0], t->usdot[1], t->bandwidth[0], t->bandwidth[1],
            t->bandwidth[2], t->bandwidth[3], t->bandwidth[4]);
    if (t->ssd.seconds) {
        fprintf(out, ",\n \"ssd\": {\"file_gb\": %.2f, \"seconds\": %.1f, \"write_gbs\": %.2f, \"extent_mb\": [%.2f, %.2f], "
                "\"queue_depth\": [1, 4, 8, 16]", t->ssd.file_gb, t->ssd.seconds, t->ssd.write_gbs, EXTENTS[0] / 1e6,
                EXTENTS[1] / 1e6);
        static const char *const MODES[3] = {"nocache", "buffered", "hit"};
        for (int m = 0; m < 3; ++m)
            for (int ms = 0; ms < 2; ++ms) {
                const double(*v)[4] = ms ? t->ssd.ms[m] : t->ssd.gbs[m];
                fprintf(out, ",\n  \"pread_%s_%s\": [[%.3f, %.3f, %.3f, %.3f], [%.3f, %.3f, %.3f, %.3f]]", MODES[m],
                        ms ? "ms" : "gbs", v[0][0], v[0][1], v[0][2], v[0][3], v[1][0], v[1][1], v[1][2], v[1][3]);
            }
        fputs(",\n  \"kv_read_cold\": {\"size_kb\": [8, 16, 64], \"queue_depth\": [1, 4, 16, 64]", out);
        for (int k = 0; k < 3; ++k) {
            const double(*v)[4] = k == 0 ? t->ssd.kv_gbs : k == 1 ? t->ssd.kv_p50_ms : t->ssd.kv_p99_ms;
            fprintf(out, ",\n   \"%s\": [", k == 0 ? "gbs" : k == 1 ? "p50_ms" : "p99_ms");
            for (int z = 0; z < 3; ++z)
                fprintf(out, "%s[%.3f, %.3f, %.3f, %.3f]", z ? ", " : "", v[z][0], v[z][1], v[z][2], v[z][3]);
            fputc(']', out);
        }
        fprintf(out, "},\n  \"kv_prefill_readback_16k\": {\"queue_depth\": [1, 4], \"gbs\": [%.3f, %.3f], "
                "\"p50_ms\": [%.4f, %.4f], \"p99_ms\": [%.4f, %.4f]}", t->ssd.prefill_gbs[0], t->ssd.prefill_gbs[1],
                t->ssd.prefill_p50_ms[0], t->ssd.prefill_p50_ms[1], t->ssd.prefill_p99_ms[0], t->ssd.prefill_p99_ms[1]);
        fprintf(out, ",\n  \"fault_gbs\": [%.3f, %.3f, %.3f], \"fault_ms\": [%.3f, %.3f, %.3f], "
                "\"batch_16x16k_ms\": [%.3f, %.3f], \"rdadvise_gbs\": %.3f}", t->ssd.fault_gbs[0], t->ssd.fault_gbs[1],
                t->ssd.fault_gbs[2], t->ssd.fault_ms[0], t->ssd.fault_ms[1], t->ssd.fault_ms[2], t->ssd.batch_ms[0],
                t->ssd.batch_ms[1], t->ssd.rdadvise_gbs);
    }
    fputc('}', out);
}
