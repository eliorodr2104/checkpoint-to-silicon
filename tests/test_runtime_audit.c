// Concurrency and equality checks of runtime paths that replace a serial or locked one. No Makefile target:
//   F="-mcpu=native -Wl,-dead_strip -fblocks -ffp-contract=off -Wall -Wextra -Werror -Wno-unused-function -Itests/fixtures/runtime"
//   xcrun clang -O2 $F tests/test_runtime_audit.c -o build/test_runtime_audit && build/test_runtime_audit build
//   xcrun clang -O1 -g -fsanitize=thread $F tests/test_runtime_audit.c -o build/test_runtime_audit_tsan && build/test_runtime_audit_tsan build
#define TEST_QSA_NATIVE
#define TEST_GATED_GQA
#define TEST_DENSE_ATTENTION_PAGES
#define main runtime_main
#include "../runtime/native.c"
#undef main

#include <assert.h>

static const unsigned char operands[OPERAND_BYTES] __attribute__((used, section("__MODEL,__weights"))) = {0};

// Readers missing in parallel on a store with fewer slots than pages, against one writer that republishes the open
// group: every record is the one written, and the dirty victims survive.
enum { SPILL_STATES = 3, SPILL_PAGES = 16, SPILL_BYTES = 1 << 14, SPILL_THREADS = 6, SPILL_SLOTS = 9 };
static struct kv_spill spill;

static unsigned char spill_byte(unsigned state, unsigned page, unsigned i) { return (unsigned char)(state * 91 + page * 37 + i * 13 + (i >> 8)); }

static void *spill_reader(void *arg)
{
    unsigned random = (unsigned)(uintptr_t)arg * 2654435761u + 1;
    for (unsigned n = 0; n < 3000; ++n) {
        random = random * 1664525u + 1013904223u;
        const unsigned state = (random >> 8) % SPILL_STATES, page = (random >> 16) % (SPILL_PAGES - 1);
        struct kv_spill_lease lease;
        assert(kv_spill_acquire(&spill, state, page, &lease));
        const unsigned char *data = lease.data;
        for (unsigned i = 0; i < SPILL_BYTES; i += 61) assert(data[i] == spill_byte(state, page, i));
        kv_spill_release(&spill, &lease);
    }
    return NULL;
}

static void *spill_writer(void *arg)
{
    (void)arg;
    for (unsigned n = 0; n < 1500; ++n) {
        const unsigned state = n % SPILL_STATES;
        struct kv_spill_lease lease;
        assert(kv_spill_write_acquire(&spill, state, SPILL_PAGES - 1, &lease));
        unsigned char *data = lease.data;
        for (unsigned i = 0; i < SPILL_BYTES; ++i) {
            assert(n < SPILL_STATES || data[i] == (unsigned char)(spill_byte(state, SPILL_PAGES - 1, i) + n / SPILL_STATES - 1));
            data[i] = (unsigned char)(spill_byte(state, SPILL_PAGES - 1, i) + n / SPILL_STATES);
        }
        kv_spill_release(&spill, &lease);
    }
    return NULL;
}

static void check_spill_threads(const char *directory)
{
    assert(kv_spill_open(&spill, directory, SPILL_STATES, SPILL_PAGES, SPILL_BYTES, (size_t)SPILL_SLOTS * SPILL_BYTES));
    for (unsigned state = 0; state < SPILL_STATES; ++state)
        for (unsigned page = 0; page + 1 < SPILL_PAGES; ++page) {
            struct kv_spill_lease lease;
            assert(kv_spill_write_acquire(&spill, state, page, &lease));
            for (unsigned i = 0; i < SPILL_BYTES; ++i) ((unsigned char *)lease.data)[i] = spill_byte(state, page, i);
            kv_spill_release(&spill, &lease);
        }
    pthread_t threads[SPILL_THREADS + 1];
    for (unsigned t = 0; t < SPILL_THREADS; ++t) assert(!pthread_create(threads + t, NULL, spill_reader, (void *)(uintptr_t)(t + 1)));
    assert(!pthread_create(threads + SPILL_THREADS, NULL, spill_writer, NULL));
    for (unsigned t = 0; t <= SPILL_THREADS; ++t) assert(!pthread_join(threads[t], NULL));
    assert(!spill.moving && !spill.leases && spill.stats.read_ops && spill.stats.write_ops);
    printf("KV spill: %u readers and 1 writer, %" PRIu64 " reads and %" PRIu64 " writes without the lock, records exact\n",
           SPILL_THREADS, spill.stats.read_ops, spill.stats.write_ops);
    assert(kv_spill_keep(&spill, SPILL_PAGES - 1) && kv_spill_reset(&spill));
    kv_spill_close(&spill);
}

static void check_prepare(void)
{
    static struct activations a, b;
    static float x[BLOCK][MAX_COLS];
    for (unsigned i = 0; i < BLOCK * MAX_COLS; ++i) x[0][i] = (float)(((i * 2654435761u) >> 16) & 0xffff) / 65536.f - .5f;
    const unsigned rows = BLOCK < 64 ? BLOCK : 64;
    for (unsigned residual = 0; residual < 2; ++residual) {
        memset(&a, 0, sizeof(a)), memset(&b, 0, sizeof(b));
        quant_prepare(&a, x[0], MAX_COLS, rows, residual);
        quant_prepare_pool(&b, x[0], MAX_COLS, rows, residual);
        assert(!memcmp(&a, &b, sizeof(a)));
    }
    puts("input preparation: the pool's bits are the caller's");
}

// The masks from scores the pool computed are the serial ones: unweighted and weighted (negative scores too) indexes, small
// integer dots so that ties fall on the budget's boundary, and tokens before and after the budget is reached.
enum { QSA_KEYS = 3001, QSA_ROWS = 5, QSA_HEADS = 2, QSA_DIM = 12, QSA_LIMIT = 70 };

static void check_scores(void)
{
    static float keys[QSA_KEYS][QSA_DIM], qk[2][QSA_ROWS][QSA_HEADS * QSA_DIM], weights[QSA_ROWS][QSA_HEADS], norm[QSA_DIM];
    static float scores[QSA_ROWS * QSA_KEYS];
    static uint16_t masks[2][QSA_ROWS][QSA_KEYS / QSA_MASK_BITS + 1];
    static struct qsa_rank work[QSA_ROWS][QSA_LIMIT];
    uint32_t seed = 11;
#define RANDOM(n) ((int)((seed = seed * 1664525u + 1013904223u) >> 24) % (n))
    for (unsigned i = 0; i < QSA_KEYS * QSA_DIM; ++i) keys[0][i] = RANDOM(3) - 1;
    for (unsigned j = 0; j < QSA_DIM; ++j) norm[j] = 1;
    for (unsigned weighted = 0; weighted < 2; ++weighted)
        for (unsigned end = QSA_LIMIT + 2; end <= QSA_KEYS; end = end < QSA_KEYS ? QSA_KEYS : end + 1) {
            const struct qsa_c index = {.heads = QSA_HEADS, .dim = QSA_DIM, .group = 1, .budget = QSA_LIMIT};
            for (unsigned i = 0; i < QSA_ROWS * QSA_HEADS * QSA_DIM; ++i) qk[0][0][i] = RANDOM(5) - 2;
            for (unsigned i = 0; i < QSA_ROWS * QSA_HEADS; ++i) weights[0][i] = (RANDOM(5) - 2) / 2.f;
            memcpy(qk[1], qk[0], sizeof(qk[0]));
            for (unsigned pool = 0; pool < 2; ++pool) {
                qsa_batch = (typeof(qsa_batch)){.index = &index, .keys = keys[0], .q_norm = norm, .weights = weighted ? weights[0] : NULL,
                                               .qk = qk[pool][0], .position = end - QSA_ROWS, .rows = QSA_HEADS * QSA_DIM,
                                               .stride = QSA_KEYS / QSA_MASK_BITS + 1, .eps = 1e-6f, .mask = masks[pool][0],
                                               .work = work[0], .groups = end, .tokens = QSA_ROWS};
                memset(masks[pool], 0, sizeof(masks[pool]));
                if (pool) {
                    qsa_batch.scores = scores;
                    for (unsigned t = 0; t < QSA_ROWS; ++t) qsa_rotate_row(t);
                    span_run(qsa_score_span, NULL, end, 2);
                }
                per_token(qsa_select_row, QSA_ROWS);
            }
            assert(!memcmp(masks[0], masks[1], sizeof(masks[0])));
        }
    puts("sparse index: the pool's scores select the serial groups");
}

static void idle(const struct phase *phase, unsigned unit) { (void)phase, (void)unit; }

int main(int argc, char **argv)
{
    assert(argc == 2);
    check_spill_threads(argv[1]);
    tasks(idle, 1);  // starts the pool: without workers the checks below would compare serial with serial
    assert(workers);
    check_prepare();
    check_scores();
    return 0;
}
