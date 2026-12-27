// Errors, files and paths shared by every stage.
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

// Print "modelc: <message>" to stderr and exit with status 1.
_Noreturn void fail(const char *format, ...) __attribute__((format(printf, 1, 2)));
#define check(condition, ...) do { if (!(condition)) fail(__VA_ARGS__); } while (0)

void *checked_malloc(size_t size);
void *checked_realloc(void *pointer, size_t size);
char *checked_strdup(const char *text);

// A read-only memory map of a whole file.
struct mapped {
    const uint8_t *data;
    size_t size;
    int fd;
};
struct mapped map_file(const char *path);
void unmap_file(struct mapped file);
// Maps the file again at the same address: the pages this process touched stop counting as its own until read again.
void drop_pages(struct mapped file);
// The same for the pages of [offset, offset + length) only.
void drop_range(struct mapped file, size_t offset, size_t length);

// Compiler-owned temporary files: MODELC_TMPDIR, then TMPDIR, then /tmp. Child tools inherit the original environment.
const char *compiler_tmpdir(void);

// A stream on disk: rows of row_bytes in an unlinked temporary file, read and written whole rows at a
// time. The residual streams of layer-major sweeps live here, so memory holds one row (or chunk) at a time.
struct stream { int fd; size_t row_bytes; };
struct stream stream_open(size_t row_bytes);
void stream_write(const struct stream *stream, size_t row, size_t rows, const void *data);
void stream_read(const struct stream *stream, size_t row, size_t rows, void *data);
void stream_close(struct stream *stream);

// A temporary directory this process owns: SIGINT and SIGTERM remove it before they end the process, still by that signal.
// Forget it once it is gone or published. SIGKILL and other signals leave it behind.
void temp_dir_remove_on_signal(const char *path);
void temp_dir_forget(const char *path);

// The whole file, NUL-terminated (size excludes the NUL).
char *read_text(const char *path, size_t *size);
char *path_join(const char *directory, const char *name);
// name in the directory of path ("dir/schedule.3.h", "forward.h": "dir/forward.h").
char *path_sibling(const char *path, const char *name);
bool file_exists(const char *path);
// A copy of path that exec does not look up on PATH: a bare NAME becomes ./NAME.
char *program_path(const char *path);

// Runs argv[0] from PATH and fails unless it exits with 0. input (a file path, or NULL) becomes its stdin; with output,
// stdout is captured into a malloc'd NUL-terminated string.
void run_program(const char *const *argv, const char *input, char **output);

// SHA-256 as 64 lowercase hex digits and a NUL.
void sha256_bytes(const uint8_t *data, size_t size, char hex[65]);
uint16_t bfloat16_bits(float value);  // IEEE round-to-nearest, ties to even
void sha256_file(const char *path, char hex[65]);
// Reuse a digest within one operation. Initialize *previous to NULL; each call opens the current pathname.
struct file_hash;
// Record a digest produced while writing or cloning an exact file version. Retains its own descriptor.
struct file_hash *file_hash_record(int fd, const char hex[65]);
bool sha256_fd_cached(int fd, char hex[65], const struct file_hash *previous);
bool sha256_file_reuse(const char *path, char hex[65], struct file_hash **previous);
bool sha256_file_cached(const char *path, char hex[65], const struct file_hash *previous);
void file_hash_free(struct file_hash *previous);
// A mapped file's hash, its pages dropped as they are read (a checkpoint does not stay resident).
void sha256_mapped(struct mapped file, char hex[65]);

// body(context, begin, end) over consecutive ranges of [0, count), chunk items each, on dispatch workers. Only for
// loops whose iterations share no sum: then the result does not depend on the split or the thread.
void *scratch_map(size_t bytes);  // file-backed (unlinked), outside the footprint; free with scratch_unmap
void scratch_unmap(void *p, size_t bytes);
// File-backed scratch whose process mapping can be cleared without losing initialized data.
// Drop only after the last reader or writer of that phase returns.
void *scratch_map_reclaimable(size_t bytes);
void scratch_drop(void *p);
void scratch_unmap_reclaimable(void *p);
size_t thread_cap(void);  // MODELC_THREADS, SIZE_MAX when unset
extern _Thread_local bool serial_apply;  // outer workers use the same chunk order without a nested dispatch pool
void apply(size_t count, void *context, void (*body)(void *context, size_t i));  // dispatch_apply_f under the cap
void parallel_for(size_t count, size_t chunk, const void *context, void (*body)(const void *context, size_t begin, size_t end));

// The compile's RAM budget (--memory GiB): bytes of physical footprint the process may reach, 0 for none.
// Stages that can trade memory for time (experts, matrices or row blocks quantized side by side) take as many workers as
// fit; without a budget they run one at a time, as before. No output depends on the number of workers.
extern size_t memory_budget;
// The budget a compile takes when neither --memory nor MODEL_MEMORY names one: physical memory less a fifth (16 GB: 12.8 GB)
// for the system and the other processes. Threads are every core already (thread_cap).
size_t memory_default(void);
// This process's physical footprint now (pages read through a file mapping, which the system can drop, not counted).
size_t memory_footprint(void);
// Workers whose memory fits the budget's room left now: fixed bytes once, each per worker; at most `most` and the cores.
// 1 without a budget.
unsigned memory_workers(size_t fixed, size_t each, unsigned most);
// Use the larger of the current physical footprint and resident bytes for mapped working sets.
unsigned resident_memory_workers(size_t fixed, size_t each, unsigned most);
// work(context, worker, item) for items [0, count) on `workers` threads, handed out in increasing order (worker indexes
// per-worker buffers, [0, workers)); then commit(context, worker, item), or nothing when NULL, in item order, one at a
// time: sums that must be added in a fixed order go there. One worker: on this thread, work and commit item by item.
void ordered_for(size_t count, unsigned workers, void *context, void (*work)(void *context, unsigned worker, size_t item),
                 void (*commit)(void *context, unsigned worker, size_t item));

// work(context, worker, item) for items [0, count) on `workers` threads, each item once the item it waits on is done
// (after[item], or -1: none; it must be a lower index), the lowest ready index first: a fixed task graph (lowlevel-audit
// C5). Each item writes outputs of its own, so the result does not depend on the order. One worker: in index order.
void after_for(size_t count, unsigned workers, const long *after, void *context,
               void (*work)(void *context, unsigned worker, size_t item));

// Seconds on a monotonic clock.
double seconds(void);
// Seconds per phase, added up per thread (wrap a parallel loop, never time inside one): the report shows the main
// thread's, so work done by ordered_for's workers is not in it. timers_report prints the
// nonzero ones on stderr as "time: STAGE: ..." and sets them back to 0.
enum timer {
    TIME_BLOCK, TIME_BLOCK_BLAS, TIME_LOGITS, TIME_KL, TIME_NORMALIZER, TIME_MOMENTS, TIME_PREPARE, TIME_QUANTIZE, TIME_ROTATION,
    TIME_FACTOR, TIME_GPTQ, TIME_REPAIR_PRODUCTS, TIME_REPAIR_ROWS, TIME_OUTPUT_ERROR, TIMERS
};
extern _Thread_local double timers[TIMERS];
void timers_report(const char *stage);
