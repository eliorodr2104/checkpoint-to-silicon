// Fixed-work SSD replay of synthetic FP16 KV pages and supplied expert extents on macOS.
// Usage: ctx_stream SCRATCH EXPERTS EXPECTED_BYTES < OFFSET_SIZE_TSV
#include <CommonCrypto/CommonDigest.h>
#include <errno.h>
#include <fcntl.h>
#include <mach/mach.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <time.h>
#include <unistd.h>

enum { PAGE=16384, PAGES=1024, REQUEST=12, GROUPS=12, CANDIDATES=1024, ARMS=4, MIB=1<<20,
       MAX_EXPERT=4*MIB, MAX_READ=192*MIB };
struct extent { off_t at; size_t bytes; };
struct sample { uint64_t expert_start, expert_end, kv_start, kv_end, ready; };
static int kv_fd, expert_fd;
static uint64_t swapouts, min_available = UINT64_MAX;
static long peak_rss;
static unsigned pressure_checks;

static void check(bool valid, const char *why)
{
    if (valid) return;
    fprintf(stderr, "ctx-stream: %s\n", why);
    exit(EXIT_FAILURE);
}

static uint64_t now(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

static void guard(bool first)
{
    vm_statistics64_data_t vm;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    check(host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vm, &count) == KERN_SUCCESS,
          "cannot measure host memory");
    int pressure = 0;
    size_t size = sizeof(pressure);
    check(!sysctlbyname("kern.memorystatus_vm_pressure_level", &pressure, &size, NULL, 0) && size == sizeof(pressure),
          "cannot read the host pressure level");
    check(pressure == 1, "stopped on host memory pressure");
    if (first) swapouts = vm.swapouts;
    check(vm.swapouts == swapouts, "stopped on new host swapout");
    const uint64_t available = ((uint64_t)vm.free_count + vm.inactive_count + vm.speculative_count) * PAGE;
    if (available < min_available) min_available = available;
    check(available >= 1024 * (uint64_t)MIB, "stopped below 1 GiB available host pages");
    struct rusage usage;
    check(!getrusage(RUSAGE_SELF, &usage), "cannot measure process RSS");
    if (usage.ru_maxrss > peak_rss) peak_rss = usage.ru_maxrss;
    check(peak_rss < 64 * MIB, "stopped at the 64 MiB process RSS limit");
    ++pressure_checks;
}

static void read_exact(int fd, void *target, size_t bytes, off_t at)
{
    ssize_t got;
    do got = pread(fd, target, bytes, at); while (got < 0 && errno == EINTR);
    check(got == (ssize_t)bytes, "short positional read");
}

static void *buffer(size_t bytes)
{
    void *p;
    check(!posix_memalign(&p, PAGE, bytes), "could not allocate aligned buffer");
    return p;
}

// One fixture page carries 8 chronological FP16 K/V rows, each 2 heads wide by 256.
static void fixture(unsigned page, uint16_t *out)
{
    uint32_t bits = page ^ 0x7f4a7c15u;
    for (unsigned j = 0; j < PAGE / 2; ++j) {
        bits = bits * 1664525u + 1013904223u;
        out[j] = (uint16_t)((bits >> 16 & 0x83ff) | 0x3800);
    }
}

static void create_kv(const char *dir)
{
    char *path = NULL;
    check(asprintf(&path, "%s/kv-spill-XXXXXX", dir) >= 0, "cannot construct scratch path");
    kv_fd = mkstemp(path);
    check(kv_fd >= 0, "cannot create KV backing in scratch");
    check(!unlink(path), "cannot unlink the temporary backing");
    free(path);
    check(!fcntl(kv_fd, F_NOCACHE, 1), "cannot enable F_NOCACHE on KV backing");
    uint16_t *page = buffer(PAGE);
    for (unsigned p = 0; p < PAGES; ++p) {
        if (!(p % 64)) guard(false);
        fixture(p, page);
        check(pwrite(kv_fd, page, PAGE, (off_t)p * PAGE) == PAGE, "short KV write");
    }
    check(!fsync(kv_fd), "could not synchronize the backing");
    free(page);
}

static int order(const void *a, const void *b)
{
    const unsigned x = *(const unsigned *)a, y = *(const unsigned *)b;
    return (x > y) - (x < y);
}

static void make_pages(unsigned group, unsigned ids[REQUEST])
{
    for (unsigned i = 0; i < REQUEST; ++i) ids[i] = ((group * REQUEST + i) * 593u + 143u) % PAGES;
    qsort(ids, REQUEST, sizeof(*ids), order);
}

// Clear our KV pages. Observe the shared expert file's residency without disturbing its page cache.
static bool cold(int fd, off_t at, size_t bytes, bool disposable)
{
    void *map = mmap(NULL, bytes, PROT_READ, MAP_SHARED, fd, at);
    check(map != MAP_FAILED, "cannot map the exact cache range");
    if (disposable) check(!msync(map, bytes, MS_INVALIDATE), "could not invalidate the temporary KV pages");
    char pages[MAX_EXPERT / PAGE];
    check(bytes <= MAX_EXPERT && !mincore(map, bytes, pages), "cannot check measured page residency");
    bool none = true;
    for (unsigned i = 0; i < bytes / PAGE; ++i) none &= !(pages[i] & MINCORE_INCORE);
    check(!munmap(map, bytes), "cannot unmap cache range");
    return none;
}

static struct {
    pthread_mutex_t lock;
    pthread_cond_t wake;
    bool pending, done, stop;
    unsigned pages[REQUEST];
    uint8_t *data;
    uint64_t begin, end;
} lane = {.lock = PTHREAD_MUTEX_INITIALIZER, .wake = PTHREAD_COND_INITIALIZER};

static void read_kv(void)
{
    lane.begin = now();
    for (unsigned i = 0; i < REQUEST; ++i)
        read_exact(kv_fd, lane.data + i * PAGE, PAGE, (off_t)lane.pages[i] * PAGE);
    lane.end = now();
}

static void *reader(void *unused)
{
    (void)unused;
    check(!pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, -1), "cannot prioritize the KV helper");
    pthread_mutex_lock(&lane.lock);
    for (;;) {
        while (!lane.pending && !lane.stop) pthread_cond_wait(&lane.wake, &lane.lock);
        if (lane.stop) break;
        lane.pending = false;
        pthread_mutex_unlock(&lane.lock);
        read_kv();
        pthread_mutex_lock(&lane.lock);
        lane.done = true;
        pthread_cond_signal(&lane.wake);
    }
    pthread_mutex_unlock(&lane.lock);
    return NULL;
}

static struct sample measure(bool overlap, struct extent expert, void *target)
{
    const uint64_t start = now();
    if (overlap) {
        pthread_mutex_lock(&lane.lock);
        lane.pending = true;
        lane.done = false;
        pthread_cond_signal(&lane.wake);
        pthread_mutex_unlock(&lane.lock);
    }
    const uint64_t expert_start = now();
    read_exact(expert_fd, target, expert.bytes, expert.at);
    const uint64_t expert_end = now();
    if (overlap) {
        pthread_mutex_lock(&lane.lock);
        while (!lane.done) pthread_cond_wait(&lane.wake, &lane.lock);
        pthread_mutex_unlock(&lane.lock);
    } else read_kv();
    return (struct sample){expert_start - start, expert_end - start, lane.begin - start, lane.end - start, now() - start};
}

// Check one query against one KV head. Sum the output's 256 dimensions in the same order as the reference data.
static double attention(const uint16_t *kv)
{
    double weighted = 0, mass = 0;
    for (unsigned r = 0; r < REQUEST * 8; ++r) {
        const uint16_t *row = kv + (size_t)r * 1024;
        double score = 0, value = 0;
        for (unsigned j = 0; j < 256; ++j) {
            _Float16 k, v;
            memcpy(&k, row + j, sizeof(k)), memcpy(&v, row + 512 + j, sizeof(v));
            score += (float)k * (j & 1 ? -.0625 : .0625), value += (float)v;
        }
        const double weight = exp(score);
        weighted += weight * value, mass += weight;
    }
    return weighted / mass;
}

static void hex(const unsigned char hash[CC_SHA256_DIGEST_LENGTH])
{
    putchar('"');
    for (unsigned i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) printf("%02x", hash[i]);
    putchar('"');
}

int main(int argc, char **argv)
{
    check(argc == 4, "usage: ctx_stream SCRATCH EXPERTS EXPECTED_BYTES < OFFSET_SIZE_TSV");
    char *rest;
    errno = 0;
    const unsigned long long bytes = strtoull(argv[3], &rest, 10);
    check(!errno && bytes && !*rest && vm_page_size == PAGE, "invalid expert length or host page size");
    check(!setiopolicy_np(IOPOL_TYPE_DISK, IOPOL_SCOPE_PROCESS, IOPOL_UTILITY) &&
          !pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0), "cannot set utility I/O and QoS");
    guard(true);
    expert_fd = open(argv[2], O_RDONLY | O_NOFOLLOW);
    struct stat identity;
    check(expert_fd >= 0 && !fstat(expert_fd, &identity) && S_ISREG(identity.st_mode) && (uint64_t)identity.st_size == bytes,
          "expert file does not match the asserted length");
    check(!fcntl(expert_fd, F_NOCACHE, 1), "cannot enable F_NOCACHE on expert file");
    struct extent spans[GROUPS];
    unsigned groups = 0, candidates = 0, skipped_resident = 0;
    size_t expert_bytes = 0, largest = 0;
    unsigned long long offset, length;
    int scanned;
    while ((scanned = scanf("%llu %llu", &offset, &length)) == 2) {
        check(++candidates <= CANDIDATES && length && length <= MAX_EXPERT && !(offset % PAGE) && !(length % PAGE) &&
              offset <= bytes && length <= bytes - offset, "malformed or out-of-range expert span");
        if (groups == GROUPS) continue;
        if (!cold(expert_fd, (off_t)offset, length, false)) {
            ++skipped_resident;
            continue;
        }
        spans[groups++] = (struct extent){(off_t)offset, (size_t)length};
        expert_bytes += length;
        if (length > largest) largest = length;
    }
    const size_t round_bytes = expert_bytes + (size_t)groups * REQUEST * PAGE;
    check(scanned == EOF && !ferror(stdin) && ARMS * round_bytes <= MAX_READ, "invalid extent list or total read cap exceeded");
    if (groups < GROUPS) fprintf(stderr, "ctx-stream: only %u cold spans from %u candidates\n", groups, candidates);
    check(groups == GROUPS, "too few nonresident expert spans to start the replay");
    create_kv(argv[1]);
    lane.data = buffer(REQUEST * PAGE);
    uint8_t *expected = buffer(REQUEST * PAGE), *expert = buffer(largest);
    pthread_t thread;
    check(!pthread_create(&thread, NULL, reader, NULL), "cannot start the sole KV helper");
    struct sample times[ARMS][GROUPS];
    unsigned char hashes[ARMS][2][CC_SHA256_DIGEST_LENGTH];
    const bool schedule[ARMS] = {false, true, true, false};
    for (unsigned a = 0; a < ARMS; ++a) {
        CC_SHA256_CTX kv_hash, expert_hash;
        CC_SHA256_Init(&kv_hash), CC_SHA256_Init(&expert_hash);
        for (unsigned g = 0; g < groups; ++g) {
            guard(false);
            make_pages(g, lane.pages);
            for (unsigned i = 0; i < REQUEST; ++i) {
                fixture(lane.pages[i], (uint16_t *)(expected + i * PAGE));
                check(cold(kv_fd, (off_t)lane.pages[i] * PAGE, PAGE, true), "temporary KV page is still resident");
            }
            check(cold(expert_fd, spans[g].at, spans[g].bytes, false), "expert span became resident during replay");
            times[a][g] = measure(schedule[a], spans[g], expert);
            guard(false);
            check(!memcmp(expected, lane.data, REQUEST * PAGE), "KV content mismatch");
            check(attention((const uint16_t *)expected) == attention((const uint16_t *)lane.data), "attention fixture mismatch");
            CC_SHA256_Update(&kv_hash, lane.data, REQUEST * PAGE);
            CC_SHA256_Update(&expert_hash, expert, (CC_LONG)spans[g].bytes);
        }
        CC_SHA256_Final(hashes[a][0], &kv_hash), CC_SHA256_Final(hashes[a][1], &expert_hash);
        check(!a || !memcmp(hashes[a], hashes[0], sizeof(hashes[0])), "arm output digest mismatch");
    }
    pthread_mutex_lock(&lane.lock);
    lane.stop = true;
    pthread_cond_signal(&lane.wake);
    pthread_mutex_unlock(&lane.lock);
    check(!pthread_join(thread, NULL), "cannot join the KV helper");
    struct stat after;
    check(!fstat(expert_fd, &after) && identity.st_size == after.st_size &&
          identity.st_mtimespec.tv_sec == after.st_mtimespec.tv_sec && identity.st_mtimespec.tv_nsec == after.st_mtimespec.tv_nsec &&
          identity.st_ctimespec.tv_sec == after.st_ctimespec.tv_sec && identity.st_ctimespec.tv_nsec == after.st_ctimespec.tv_nsec,
          "expert file changed during the probe");
    guard(false);
    close(kv_fd), close(expert_fd);
    free(lane.data), free(expected), free(expert);
    printf("{\"complete\":true,\"attention_checksum_equal\":true,\"page_bytes\":%u,\"kv_pages_written\":%u,"
           "\"kv_pages_per_group\":%u,\"expert_bytes_per_arm\":%zu,\"logical_read_bytes\":%zu,\"peak_rss_bytes\":%ld,"
           "\"min_available_bytes\":%llu,\"pressure_checks\":%u,\"swapouts_delta\":0,\"kv_sha256\":",
           PAGE, PAGES, REQUEST, expert_bytes, ARMS * round_bytes, peak_rss, (unsigned long long)min_available, pressure_checks);
    hex(hashes[0][0]);
    fputs(",\"expert_sha256\":", stdout);
    hex(hashes[0][1]);
    printf(",\"candidates\":%u,\"skipped_resident\":%u,\"expert_spans\":[", candidates, skipped_resident);
    for (unsigned g = 0; g < groups; ++g)
        printf("%s[%lld,%zu]", g ? "," : "", (long long)spans[g].at, spans[g].bytes);
    fputs("],\"arms\":[", stdout);
    for (unsigned a = 0; a < ARMS; ++a) {
        printf("%s{\"mode\":\"%s\",\"groups\":[", a ? "," : "", schedule[a] ? "overlap" : "serial");
        for (unsigned g = 0; g < groups; ++g) {
            const struct sample s = times[a][g];
            printf("%s{\"expert_start_ns\":%llu,\"expert_ready_ns\":%llu,\"kv_start_ns\":%llu,\"kv_ready_ns\":%llu,\"ready_ns\":%llu}",
                   g ? "," : "", (unsigned long long)s.expert_start, (unsigned long long)s.expert_end,
                   (unsigned long long)s.kv_start, (unsigned long long)s.kv_end, (unsigned long long)s.ready);
        }
        fputs("]}", stdout);
    }
    puts("]}");
}
