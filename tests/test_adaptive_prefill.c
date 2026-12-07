// Exercise the prefill admission code used by serve with a fixture schedule and no GPU or checkpoint.
#define MODEL_GPU 1
#define MODEL_GPU_LACKS ""
#define GPU_PREFILL 1
#define TUNE_VERIFY_COST 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0
#define TUNE_VERIFY_COST_LONG TUNE_VERIFY_COST
#define TUNE_VERIFY_LONG 4096
#define main runtime_main
#include "../runtime/native.c"
#undef main

#include <assert.h>

int main(void)
{
    assert(adaptive_prefill_auto("auto", "cpu", 32, 0));
    assert(!adaptive_prefill_auto("auto", "cpu", 0, 0));
    assert(!adaptive_prefill_auto("auto", "cpu", 32, 64));
    assert(!adaptive_prefill_auto("auto", "gpu", 32, 0));
    assert(!adaptive_prefill_auto("neon", "cpu", 32, 0));
    assert(!adaptive_prefill_auto("gpu", "cpu", 32, 0));
    assert(!setenv("MODEL_GPU_TOKENS", "32", 1));
    assert(!adaptive_prefill_auto("auto", "cpu", 32, 0));
    assert(!unsetenv("MODEL_GPU_TOKENS"));

    struct compiled_model model = {.context = MODEL_CONTEXT, .format = KV_FP16};
    gpu_threshold = 32;

    struct adaptive_prefill_choice choice = adaptive_request(&model, 250, 128);
    assert(choice.reason == ADAPTIVE_TUNED && !choice.cpu && choice.reused == 128);
    memory.level = DISPATCH_MEMORYPRESSURE_WARN;
    choice = adaptive_request(&model, 250, 128);
    assert(choice.reason == ADAPTIVE_PRESSURE && choice.cpu && !choice.reused);
    choice = adaptive_request(&model, 250, 128);
    assert(choice.reason == ADAPTIVE_PRESSURE && choice.cpu && choice.reused == 128);

    memory.level = DISPATCH_MEMORYPRESSURE_NORMAL;
    choice = adaptive_request(&model, 129, 128);
    assert(choice.reason == ADAPTIVE_SHAPE && choice.reused == 128 && !adaptive_state.observed_room);
    choice = adaptive_request(&model, 250, 128);
    assert(choice.reason == ADAPTIVE_RECOVERY && choice.cpu && choice.reused == 128);
    choice = adaptive_request(&model, 250, 128);
    assert(choice.reason == ADAPTIVE_TUNED && !choice.cpu && !choice.reused);

    memory.simulate_at = 256, memory.simulate_level = DISPATCH_MEMORYPRESSURE_CRITICAL;
    choice = adaptive_request(&model, 250, 0);
    assert(choice.reason == ADAPTIVE_PRESSURE && choice.cpu && memory.simulate_at == 256);
    memory.simulate_at = 0;
    adaptive_state = (struct adaptive_prefill){0};
    model.format = KV_COMPACT;
    const unsigned prompt = 250, old_prefix = 128;
    const size_t hidden = page_bytes((size_t)prompt * MODEL_WIDTH * sizeof(float));
    const size_t shadow = MODEL_LAYERS * 2 * page_bytes((size_t)prompt * MODEL_KV * sizeof(kv_t));
    const size_t compact = kv_resident_bytes(&model, 256);
    assert(adaptive_gpu_scratch(&model, 0, prompt) == hidden + shadow);
    memory.bounded = true;
    memory.fixed = page_bytes(1), memory.scratch = page_bytes(1), memory.kv = compact;
    memory.total = memory.fixed + memory.scratch + compact + hidden + shadow - 1;
    choice = adaptive_request(&model, prompt, 0);
    assert(choice.reason == ADAPTIVE_BUDGET && choice.cpu);
    // Pressure was relieved enough for an extension, but not enough to discard the CPU prefix and recover.
    choice = adaptive_request(&model, prompt, old_prefix);
    assert(choice.reason == ADAPTIVE_BUDGET && choice.cpu && choice.reused == old_prefix);
    ++memory.total;
    choice = adaptive_request(&model, prompt, old_prefix);
    assert(choice.reason == ADAPTIVE_RECOVERY && choice.cpu);
    choice = adaptive_request(&model, prompt, old_prefix);
    assert(choice.reason == ADAPTIVE_TUNED && !choice.cpu && !choice.reused);
    puts("test_adaptive_prefill: threshold, pressure, recovery, prefix reuse and exact Metal workspace admission");
    return 0;
}
