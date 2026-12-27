// Link with the tiny archive from make metal-dense-test in __TEXT,__metallib.
#include "../runtime/metal.m"
#include <assert.h>

@interface FailedCommand : NSObject
@end
@implementation FailedCommand
- (MTLCommandBufferStatus)status { return MTLCommandBufferStatusError; }
- (NSError *)error { return nil; }
- (void)waitUntilCompleted {}
@end

static void charge(size_t bytes) { assert(bytes); }

int main(void)
{
    @autoreleasepool {
        static unsigned char data[65536] __attribute__((aligned(16384)));
        static unsigned char cache[2][81920] __attribute__((aligned(16384)));
        static signed char signs[256];
        static float freq[32], rows[513 * 128];
        const struct gpu_matrix w = {0, 4};
        struct gpu_layer layer = {w, w, w, w, w, w, w, SIZE_MAX, SIZE_MAX, SIZE_MAX, 0, 0};
        struct gpu_model m = {data, sizeof(data), 1, 128, 256, 2, 64, 128, 128, signs, signs, freq, &layer, 0, 0, 0, 0};
        assert(gpu_open(&m, charge, SIZE_MAX));
        for (unsigned i = 0; i < 9; ++i) {
            assert(!!matvec[i] == (i == 4));
            for (unsigned j = 0; j < TILES; ++j) assert(!!matmul[i][j] == (i == 4));
        }
        void *keys[] = {cache[0]}, *values[] = {cache[1]};
        assert(gpu_forward(rows, 1, 0, keys, values, vm_page_size));
        assert(!kv_keys && !kv_values);
        assert(gpu_begin(rows, 1, 1, keys, values, vm_page_size));
        assert(kv_keys[0].contents == keys[0] && kv_values[0].contents == values[0]);
        assert(gpu_wait_layer(0));
        assert(gpu_end(rows, 1) >= 0);
        assert(!kv_keys && !kv_values);
        assert(gpu_forward(rows, 513, 0, keys, values, sizeof(cache[0])));
        assert(!kv_keys && !kv_values);

        buffer = (id)[FailedCommand new];
        ++signaled;
        rows[0] = 42;
        assert(!gpu_wait_layer(0));
        assert(gpu_end(rows, 1) < 0 && rows[0] == 42 && !buffer);
        assert(gpu_hybrid_take_metrics().failure);
        assert(gpu_forward(rows, 1, 0, keys, values, vm_page_size));
        assert(!kv_keys && !kv_values);
    }
}
