#include "util.h"

#include <CommonCrypto/CommonDigest.h>
#include <dispatch/dispatch.h>
#include <errno.h>
#include <mach/mach.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <fcntl.h>
#include <stdarg.h>
#include <spawn.h>
#include <sys/wait.h>
#include <time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>

struct parallel_job { size_t count, chunk; const void *context; void (*body)(const void *, size_t, size_t); };

static void parallel_chunk(void *context, size_t i)
{
    const struct parallel_job *job = context;
    const size_t begin = i * job->chunk, end = begin + job->chunk < job->count ? begin + job->chunk : job->count;
    job->body(job->context, begin, end);
}

// MODELC_THREADS caps the threads of the parallel loops and worker pools (unset: no cap, DISPATCH_APPLY_AUTO takes every
// core): lane i runs items i, i + cap, ... Each item still runs once on its own outputs, so results do not change.
size_t thread_cap(void)
{
    static size_t cap;  // 0: not read yet (a benign race: every reader computes the same value)
    if (!cap) {
        const char *v = getenv("MODELC_THREADS");
        cap = v && atoi(v) > 0 ? (size_t)atoi(v) : SIZE_MAX;
    }
    return cap;
}

struct capped { size_t count, cap; void *context; void (*body)(void *, size_t); };
static void capped_lane(void *context, size_t lane)
{
    const struct capped *c = context;
    for (size_t i = lane; i < c->count; i += c->cap) c->body(c->context, i);
}

_Thread_local bool serial_apply;

void apply(size_t count, void *context, void (*body)(void *, size_t))
{
    if (serial_apply) {
        for (size_t i = 0; i < count; ++i) body(context, i);
        return;
    }
    const size_t cap = thread_cap();
    if (count <= cap) dispatch_apply_f(count, DISPATCH_APPLY_AUTO, context, body);
    else dispatch_apply_f(cap, DISPATCH_APPLY_AUTO, &(struct capped){count, cap, context, body}, capped_lane);
}

void parallel_for(size_t count, size_t chunk, const void *context, void (*body)(const void *, size_t, size_t))
{
    struct parallel_job job = {count, chunk, context, body};
    apply((count + chunk - 1) / chunk, &job, parallel_chunk);
}

_Thread_local double timers[TIMERS];

size_t memory_budget;

size_t memory_default(void)
{
    uint64_t bytes = 0;
    size_t size = sizeof(bytes);
    check(!sysctlbyname("hw.memsize", &bytes, &size, NULL, 0) && bytes, "cannot read the physical memory size");
    return (size_t)(bytes / 5 * 4);
}

static size_t memory_in_use(bool include_resident)
{
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count) != KERN_SUCCESS) return 0;
    if (include_resident && info.resident_size > info.phys_footprint) return (size_t)info.resident_size;
    return (size_t)info.phys_footprint;
}

size_t memory_footprint(void)
{
    return memory_in_use(false);
}

static unsigned workers_for_memory(size_t fixed, size_t each, unsigned most, bool include_resident)
{
    if (!memory_budget) return 1;
    const size_t current = memory_in_use(include_resident), online = (size_t)sysconf(_SC_NPROCESSORS_ONLN);
    const size_t cores = online < thread_cap() ? online : thread_cap();
    size_t n = current < memory_budget && fixed < memory_budget - current && each
               ? (memory_budget - current - fixed) / each : 1;
    if (n > most) n = most;
    if (n > cores) n = cores;
    return n ? (unsigned)n : 1;
}

unsigned memory_workers(size_t fixed, size_t each, unsigned most)
{
    return workers_for_memory(fixed, each, most, false);
}

unsigned resident_memory_workers(size_t fixed, size_t each, unsigned most)
{
    return workers_for_memory(fixed, each, most, true);
}

struct ordered_job {
    size_t count, next, committed;
    void *context;
    void (*work)(void *, unsigned, size_t), (*commit)(void *, unsigned, size_t);
    pthread_mutex_t lock;
    pthread_cond_t turn;
};
struct ordered_worker { struct ordered_job *job; unsigned worker; };

static void *ordered_worker(void *argument)
{
    const struct ordered_worker *w = argument;
    struct ordered_job *job = w->job;
    for (;;) {
        pthread_mutex_lock(&job->lock);
        const size_t item = job->next++;
        pthread_mutex_unlock(&job->lock);
        if (item >= job->count) return NULL;
        job->work(job->context, w->worker, item);
        if (!job->commit) continue;  // independent outputs can take the next item immediately
        pthread_mutex_lock(&job->lock);  // items before this one are held by running workers: no deadlock
        while (job->committed != item) pthread_cond_wait(&job->turn, &job->lock);
        pthread_mutex_unlock(&job->lock);
        job->commit(job->context, w->worker, item);
        pthread_mutex_lock(&job->lock);
        job->committed = item + 1;
        pthread_cond_broadcast(&job->turn);
        pthread_mutex_unlock(&job->lock);
    }
}

void ordered_for(size_t count, unsigned workers, void *context, void (*work)(void *, unsigned, size_t),
                 void (*commit)(void *, unsigned, size_t))
{
    if (workers > count) workers = count ? (unsigned)count : 1;
    if (workers <= 1) {
        for (size_t i = 0; i < count; ++i) {
            work(context, 0, i);
            if (commit) commit(context, 0, i);
        }
        return;
    }
    struct ordered_job job = {count, 0, 0, context, work, commit, PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER};
    pthread_t *threads = checked_malloc(workers * sizeof(pthread_t));
    struct ordered_worker *own = checked_malloc(workers * sizeof(*own));
    pthread_attr_t attributes;
    pthread_attr_init(&attributes);
    pthread_attr_setstacksize(&attributes, 8u << 20);
    for (unsigned i = 0; i < workers; ++i) {
        own[i] = (struct ordered_worker){&job, i};
        check(pthread_create(threads + i, &attributes, ordered_worker, own + i) == 0, "cannot start a worker thread");
    }
    for (unsigned i = 0; i < workers; ++i) pthread_join(threads[i], NULL);
    pthread_attr_destroy(&attributes);
    free(threads), free(own);
}

struct after_job {
    size_t count, started;
    const long *after;
    bool *running, *done;
    void *context;
    void (*work)(void *, unsigned, size_t);
    pthread_mutex_t lock;
    pthread_cond_t changed;
};
struct after_worker { struct after_job *job; unsigned worker; };

static void *after_worker(void *argument)
{
    const struct after_worker *w = argument;
    struct after_job *job = w->job;
    pthread_mutex_lock(&job->lock);
    for (;;) {
        size_t item = job->count;
        for (size_t i = 0; i < job->count && item == job->count; ++i)
            if (!job->running[i] && (job->after[i] < 0 || job->done[job->after[i]])) item = i;
        if (item == job->count) {
            if (job->started == job->count) break;
            pthread_cond_wait(&job->changed, &job->lock);  // a running item will make another ready
            continue;
        }
        job->running[item] = true, ++job->started;
        pthread_mutex_unlock(&job->lock);
        job->work(job->context, w->worker, item);
        pthread_mutex_lock(&job->lock);
        job->done[item] = true;
        pthread_cond_broadcast(&job->changed);
    }
    pthread_mutex_unlock(&job->lock);
    return NULL;
}

void after_for(size_t count, unsigned workers, const long *after, void *context, void (*work)(void *, unsigned, size_t))
{
    for (size_t i = 0; i < count; ++i) check(after[i] < (long)i, "after_for: item %zu waits on a later one", i);
    if (workers > count) workers = count ? (unsigned)count : 1;
    if (workers <= 1) {
        for (size_t i = 0; i < count; ++i) work(context, 0, i);
        return;
    }
    struct after_job job = {count, 0, after, calloc(count, sizeof(bool)), calloc(count, sizeof(bool)), context, work,
                            PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER};
    check(job.running && job.done, "out of memory");
    pthread_t *threads = checked_malloc(workers * sizeof(pthread_t));
    struct after_worker *own = checked_malloc(workers * sizeof(*own));
    pthread_attr_t attributes;
    pthread_attr_init(&attributes);
    pthread_attr_setstacksize(&attributes, 8u << 20);
    for (unsigned i = 0; i < workers; ++i) {
        own[i] = (struct after_worker){&job, i};
        check(pthread_create(threads + i, &attributes, after_worker, own + i) == 0, "cannot start a worker thread");
    }
    for (unsigned i = 0; i < workers; ++i) pthread_join(threads[i], NULL);
    pthread_attr_destroy(&attributes);
    free(threads), free(own), free(job.running), free(job.done);
}

double seconds(void)
{
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return now.tv_sec + now.tv_nsec * 1e-9;
}

void timers_report(const char *stage)
{
    static const char *const names[TIMERS] = {"blocks", "of them BLAS", "logits", "KL", "normalizers", "moments",
                                              "preparations", "quantizations", "rotation", "factorization", "GPTQ", "repair products",
                                              "repair rows", "output error"};
    fprintf(stderr, "time: %s:", stage);
    for (int i = 0; i < TIMERS; ++i)
        if (timers[i]) fprintf(stderr, " %s %.1f s,", names[i], timers[i]);
    fputc('\n', stderr);
    for (int i = 0; i < TIMERS; ++i) timers[i] = 0;
}

void fail(const char *format, ...)
{
    va_list arguments;
    va_start(arguments, format);
    fputs("modelc: ", stderr);
    vfprintf(stderr, format, arguments);
    fputc('\n', stderr);
    va_end(arguments);
    exit(1);
}

void *checked_malloc(size_t size)
{
    void *pointer = malloc(size ? size : 1);
    check(pointer, "out of memory (%zu bytes)", size);
    return pointer;
}

void *checked_realloc(void *pointer, size_t size)
{
    pointer = realloc(pointer, size ? size : 1);
    check(pointer, "out of memory (%zu bytes)", size);
    return pointer;
}

char *checked_strdup(const char *text)
{
    char *copy = strdup(text);
    check(copy, "out of memory");
    return copy;
}

static struct mapped map_fd(int fd, size_t size, const char *path)
{
    struct mapped file = {NULL, size, fd};
    if (file.size) {
        void *data = mmap(NULL, file.size, PROT_READ, MAP_PRIVATE, fd, 0);
        check(data != MAP_FAILED, "cannot map %s: %s", path, strerror(errno));
        file.data = data;
    }
    return file;
}

struct mapped map_file(const char *path)
{
    int fd = open(path, O_RDONLY);
    check(fd >= 0, "cannot open %s: %s", path, strerror(errno));
    struct stat info;
    check(fstat(fd, &info) == 0, "cannot stat %s: %s", path, strerror(errno));
    return map_fd(fd, (size_t)info.st_size, path);
}

void unmap_file(struct mapped file)
{
    if (file.size) munmap((void *)file.data, file.size);
    close(file.fd);
}

// Safe while other threads read the same pages (the head's thread beside the calibration loop), on these assumptions:
// the mapping is read-only and private, never written, so no page holds anything but the file's bytes; XNU replaces a
// MAP_FIXED range in one step under the map lock, so a concurrent reader faults the page in again from the file and
// reads the same bytes, at the same address; two threads dropping the same range just map it twice.
void drop_range(struct mapped file, size_t offset, size_t length)
{
    const size_t page = (size_t)getpagesize(), begin = offset / page * page;
    const size_t end = offset + length < file.size ? offset + length : file.size;
    if (end <= begin) return;
    void *data = mmap((void *)(file.data + begin), end - begin, PROT_READ, MAP_PRIVATE | MAP_FIXED, file.fd, (off_t)begin);
    check(data == file.data + begin, "cannot map a file again: %s", strerror(errno));
}

void drop_pages(struct mapped file)
{
    drop_range(file, 0, file.size);
}

const char *compiler_tmpdir(void)
{
    const char *directory = getenv("MODELC_TMPDIR");
    if (directory && *directory) return directory;
    directory = getenv("TMPDIR");
    return directory && *directory ? directory : "/tmp";
}

// The work, package, mapped-link and runtime directories nest at most three deep; the fourth slot is spare.
enum { TEMP_DIRS = 4 };
static char *_Atomic temp_dirs[TEMP_DIRS];
static pid_t temp_dirs_owner;
static int stop_pipe[2];

// The handler only passes the signal on. It can interrupt an SME kernel, where the thread is in streaming mode and most
// NEON instructions trap, so even functions listed as async-signal-safe (execve, with its argv built here) die of SIGILL.
static void stop_requested(int number)
{
    const int saved = errno;
    const char byte = (char)number;
    if (getpid() != temp_dirs_owner) { signal(number, SIG_DFL); raise(number); errno = saved; return; }
    const ssize_t wrote = write(stop_pipe[1], &byte, 1);
    if (wrote != 1 && !(wrote < 0 && errno == EAGAIN)) signal(number, SIG_DFL), raise(number);
    errno = saved;
}

// An ordinary thread, but the others still run and may hold any lock: no exit(), no allocation. execve ends them all at
// once, so none writes into a directory being removed; a fresh shell removes the directories, then dies by the signal,
// so the caller sees the status it would see without a handler. atexit handlers do not run, as with the default action.
static void *stop_thread(void *unused)
{
    (void)unused;
    char number = 0;
    ssize_t got;
    do {
        got = read(stop_pipe[0], &number, 1);
    } while ((got < 0 && errno == EINTR) || (got == 1 && number != SIGINT && number != SIGTERM));
    if (got != 1) return NULL;
    char *argv[5 + TEMP_DIRS + 1] = {
        "/bin/sh", "-c",  // the last exit: bash checks for its own SIGINT only before another command
        "s=$1; shift; trap '' INT TERM; /bin/rm -rf -- \"$@\"; trap - INT TERM; kill -s \"$s\" $$; exit 1",
        "sh", number == SIGINT ? "INT" : "TERM"};
    size_t used = 5;
    for (size_t i = 0; i < TEMP_DIRS; ++i) {
        char *path = atomic_load(temp_dirs + i);
        if (path) argv[used++] = path;
    }
    if (used > 5) execve(argv[0], argv, (char *[]){NULL});
    signal(number, SIG_DFL);  // nothing to remove, or no shell
    kill(getpid(), number);
    return NULL;
}

static int move_pipe_fd_above_stdio(int fd)
{
    if (fd > STDERR_FILENO) {
        check(!fcntl(fd, F_SETFD, FD_CLOEXEC), "cannot configure signal pipe");
        return fd;
    }
    const int moved = fcntl(fd, F_DUPFD_CLOEXEC, STDERR_FILENO + 1);
    check(moved > STDERR_FILENO, "cannot move signal pipe above stdio");
    close(fd);
    return moved;
}

void temp_dir_remove_on_signal(const char *path)
{
    if (!temp_dirs_owner) {
        temp_dirs_owner = getpid();
        pthread_t thread;
        check(!pipe(stop_pipe), "cannot watch for signals");
        stop_pipe[0] = move_pipe_fd_above_stdio(stop_pipe[0]);
        stop_pipe[1] = move_pipe_fd_above_stdio(stop_pipe[1]);
        const int flags = fcntl(stop_pipe[1], F_GETFL);
        check(flags >= 0 && !fcntl(stop_pipe[1], F_SETFL, flags | O_NONBLOCK)
              && !pthread_create(&thread, NULL, stop_thread, NULL) && !pthread_detach(thread), "cannot watch for signals");
        struct sigaction action = {.sa_handler = stop_requested, .sa_flags = SA_RESTART}, old;
        sigemptyset(&action.sa_mask);
        const int numbers[] = {SIGINT, SIGTERM};
        for (size_t i = 0; i < 2; ++i)  // a signal the caller ignores (nohup, a background job) stays ignored
            check(!sigaction(numbers[i], NULL, &old) && (old.sa_handler == SIG_IGN || !sigaction(numbers[i], &action, NULL)),
                  "cannot handle signals: %s", strerror(errno));
    }
    char *copy = checked_strdup(path);
    for (size_t i = 0; i < TEMP_DIRS; ++i) {
        char *empty = NULL;
        if (atomic_compare_exchange_strong(temp_dirs + i, &empty, copy)) return;
    }
    fail("too many temporary directories");
}

void temp_dir_forget(const char *path)
{
    // The copy is never freed: stop_thread may hold it, and rm must not get a reused allocation.
    for (size_t i = 0; i < TEMP_DIRS; ++i) {
        const char *registered = atomic_load(temp_dirs + i);
        if (registered && !strcmp(registered, path)) atomic_store(temp_dirs + i, NULL);
    }
}

// Scratch memory backed by an unlinked file in TMPDIR (MAP_SHARED): its pages are the file's, outside the process
// footprint, and the system writes them out rather than swapping when memory is short. For bulky data that stays cold
// for a while (codes kept for later probes).
static int scratch_file(size_t bytes)
{
    const char *directory = compiler_tmpdir();
    char *path = path_join(directory, "modelc-scratch-XXXXXX");
    const int fd = mkstemp(path);
    check(fd >= 0 && unlink(path) == 0 && ftruncate(fd, (off_t)bytes) == 0, "cannot create scratch in %s: %s", directory,
          strerror(errno));
    free(path);
    return fd;
}

void *scratch_map(size_t bytes)
{
    const int fd = scratch_file(bytes);
    void *p = mmap(NULL, bytes ? bytes : 1, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    check(p != MAP_FAILED, "cannot map %zu bytes of scratch", bytes);
    close(fd);
    return p;
}

void scratch_unmap(void *p, size_t bytes)
{
    if (p) munmap(p, bytes ? bytes : 1);
}

// One private header page keeps the descriptor outside the data range being remapped.
struct scratch_header { int fd; size_t bytes; };

void *scratch_map_reclaimable(size_t bytes)
{
    const size_t page = (size_t)getpagesize();
    check(bytes && bytes <= INT64_MAX - page, "cannot map %zu bytes of reclaimable scratch", bytes);
    const int fd = scratch_file(page + bytes);
    check(fcntl(fd, F_SETFD, FD_CLOEXEC) == 0, "cannot retain scratch descriptor: %s", strerror(errno));
    void *base = mmap(NULL, page + bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    check(base != MAP_FAILED, "cannot map %zu bytes of reclaimable scratch", bytes);
    *(struct scratch_header *)base = (struct scratch_header){fd, bytes};
    return (uint8_t *)base + page;
}

void scratch_drop(void *p)
{
    if (!p) return;
    const size_t page = (size_t)getpagesize();
    const struct scratch_header *header = (const struct scratch_header *)((const uint8_t *)p - page);
    void *mapped = mmap(p, header->bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, header->fd, (off_t)page);
    check(mapped == p, "cannot remap scratch: %s", strerror(errno));
}

void scratch_unmap_reclaimable(void *p)
{
    if (!p) return;
    const size_t page = (size_t)getpagesize();
    struct scratch_header *header = (struct scratch_header *)((uint8_t *)p - page);
    const int fd = header->fd;
    munmap(header, page + header->bytes);
    close(fd);
}

struct stream stream_open(size_t row_bytes)
{
    const char *directory = compiler_tmpdir();
    char *path = path_join(directory, "modelc-stream-XXXXXX");
    const int fd = mkstemp(path);
    check(fd >= 0, "cannot create a stream in %s: %s", directory, strerror(errno));
    unlink(path);  // gone with the descriptor, even if the process dies
    free(path);
    return (struct stream){fd, row_bytes};
}

void stream_write(const struct stream *s, size_t row, size_t rows, const void *data)
{
    const size_t bytes = rows * s->row_bytes;
    check(pwrite(s->fd, data, bytes, (off_t)(row * s->row_bytes)) == (ssize_t)bytes, "stream write failed: %s", strerror(errno));
}

void stream_read(const struct stream *s, size_t row, size_t rows, void *data)
{
    const size_t bytes = rows * s->row_bytes;
    check(pread(s->fd, data, bytes, (off_t)(row * s->row_bytes)) == (ssize_t)bytes, "stream read failed: %s", strerror(errno));
}

void stream_close(struct stream *s)
{
    close(s->fd);
    s->fd = -1;
}

char *read_text(const char *path, size_t *size)
{
    struct mapped file = map_file(path);
    char *text = checked_malloc(file.size + 1);
    if (file.size) memcpy(text, file.data, file.size);
    text[file.size] = '\0';
    if (size) *size = file.size;
    unmap_file(file);
    return text;
}

char *path_join(const char *directory, const char *name)
{
    size_t length = strlen(directory);
    bool slash = length && directory[length - 1] == '/';
    char *path = checked_malloc(length + strlen(name) + 2);
    sprintf(path, "%s%s%s", directory, slash ? "" : "/", name);
    return path;
}

char *path_sibling(const char *path, const char *name)
{
    const char *slash = strrchr(path, '/');
    char *directory = checked_strdup(slash ? path : ".");
    if (slash) directory[slash == path ? 1 : slash - path] = 0;  // "/x": "/"
    char *sibling = path_join(directory, name);
    free(directory);
    return sibling;
}

char *program_path(const char *path)
{
    return strchr(path, '/') ? checked_strdup(path) : path_join(".", path);
}

bool file_exists(const char *path)
{
    struct stat info;
    return stat(path, &info) == 0 && S_ISREG(info.st_mode);
}

extern char **environ;

void run_program(const char *const *argv, const char *input, char **output)
{
    int pipe_fds[2];
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    if (input) posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, input, O_RDONLY, 0);
    if (output) {
        check(pipe(pipe_fds) == 0, "pipe: %s", strerror(errno));
        posix_spawn_file_actions_adddup2(&actions, pipe_fds[1], STDOUT_FILENO);
        posix_spawn_file_actions_addclose(&actions, pipe_fds[0]);
    }
    pid_t pid;
    int error = posix_spawnp(&pid, argv[0], &actions, NULL, (char *const *)argv, environ);
    posix_spawn_file_actions_destroy(&actions);
    check(error == 0, "cannot run %s: %s", argv[0], strerror(error));
    if (output) {
        close(pipe_fds[1]);
        size_t size = 0, capacity = 4096;
        char *text = checked_malloc(capacity);
        for (;;) {
            ssize_t got = read(pipe_fds[0], text + size, capacity - size - 1);
            if (got < 0 && errno == EINTR) continue;
            check(got >= 0, "read %s: %s", argv[0], strerror(errno));
            if (!got) break;
            if ((size += (size_t)got) + 1 == capacity) text = checked_realloc(text, capacity *= 2);
        }
        close(pipe_fds[0]);
        text[size] = '\0';
        *output = text;
    }
    int status;
    pid_t waited;
    do waited = waitpid(pid, &status, 0); while (waited < 0 && errno == EINTR);
    check(waited == pid, "waitpid: %s", strerror(errno));
    check(WIFEXITED(status) && WEXITSTATUS(status) == 0, "%s %s failed", argv[0], argv[1] ? argv[1] : "");
}


static void sha256_parts(struct mapped file, char hex[65])
{
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_CTX context;
    CC_SHA256_Init(&context);
    for (size_t at = 0; at < file.size; at += 1u << 28) {  // CC_LONG is 32 bits
        const size_t part = file.size - at < (1u << 28) ? file.size - at : 1u << 28;
        CC_SHA256_Update(&context, file.data + at, (CC_LONG)part);
        if (file.fd >= 0) drop_range(file, at, part);
    }
    CC_SHA256_Final(digest, &context);
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) snprintf(hex + 2 * i, 3, "%02x", digest[i]);
}

void sha256_bytes(const uint8_t *data, size_t size, char hex[65])
{
    sha256_parts((struct mapped){data, size, -1}, hex);
}

uint16_t bfloat16_bits(float value)
{
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((bits >> 16) | 0x0040u);
    return (uint16_t)((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

void sha256_mapped(struct mapped file, char hex[65])
{
    sha256_parts(file, hex);
}

void sha256_file(const char *path, char hex[65])
{
    struct mapped file = map_file(path);
    sha256_mapped(file, hex);
    unmap_file(file);
}

struct file_hash { int fd; struct stat version; char hex[65]; };

static bool same_file_version(const struct stat *a, const struct stat *b)
{
    return a->st_dev == b->st_dev && a->st_ino == b->st_ino && a->st_size == b->st_size
        && a->st_mtimespec.tv_sec == b->st_mtimespec.tv_sec && a->st_mtimespec.tv_nsec == b->st_mtimespec.tv_nsec
        && a->st_ctimespec.tv_sec == b->st_ctimespec.tv_sec && a->st_ctimespec.tv_nsec == b->st_ctimespec.tv_nsec;
}

void file_hash_free(struct file_hash *previous)
{
    if (previous) close(previous->fd), free(previous);
}

struct file_hash *file_hash_record(int fd, const char hex[65])
{
    struct file_hash *record = checked_malloc(sizeof(*record));
    record->fd = fcntl(fd, F_DUPFD_CLOEXEC, 0);
    check(record->fd >= 0 && !fstat(record->fd, &record->version) && S_ISREG(record->version.st_mode),
          "cannot retain hashed file: %s", strerror(errno));
    memcpy(record->hex, hex, sizeof(record->hex));
    return record;
}

bool sha256_fd_cached(int fd, char hex[65], const struct file_hash *previous)
{
    struct stat version;
    if (!previous || fstat(fd, &version) || !same_file_version(&previous->version, &version)) return false;
    memcpy(hex, previous->hex, sizeof(previous->hex));
    return true;
}

bool sha256_file_cached(const char *path, char hex[65], const struct file_hash *previous)
{
    struct stat version;
    if (!previous || stat(path, &version) || !same_file_version(&previous->version, &version)) return false;
    memcpy(hex, previous->hex, sizeof(previous->hex));
    return true;
}

bool sha256_file_reuse(const char *path, char hex[65], struct file_hash **previous)
{
    // The old descriptor pins its inode. This open selects the file even if the name changes afterwards.
    const int fd = open(path, O_RDONLY | O_CLOEXEC);
    check(fd >= 0, "cannot open %s: %s", path, strerror(errno));
    struct stat version, after;
    check(fstat(fd, &version) == 0 && S_ISREG(version.st_mode), "cannot stat regular file %s", path);
    if (*previous && same_file_version(&(*previous)->version, &version)) {
        memcpy(hex, (*previous)->hex, sizeof((*previous)->hex));
        close(fd);
        return true;
    }

    struct mapped file = map_fd(fd, (size_t)version.st_size, path);
    sha256_mapped(file, hex);
    check(fstat(fd, &after) == 0 && same_file_version(&version, &after), "%s changed while hashing", path);
    if (file.size) munmap((void *)file.data, file.size);
    file_hash_free(*previous);
    *previous = checked_malloc(sizeof(**previous));
    **previous = (struct file_hash){.fd = fd, .version = version};
    memcpy((*previous)->hex, hex, sizeof((*previous)->hex));
    return false;
}
