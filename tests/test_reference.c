// Reference forward pass on the reference model: the NLL of a short sequence equals an independent MLX FP32 forward
// (tools/check_reference.py) within rounding, with the same argmax hits.
// Usage: test_reference MODEL_DIR
#include <assert.h>
#include <math.h>
#include <stdio.h>

#include "../src/reference/reference.h"

int main(int argc, char **argv)
{
    if (argc != 2) { fputs("usage: test_reference MODEL_DIR\n", stderr); return 2; }
    static const uint32_t ids[] = {9707, 1879, 0,   356, 22516, 11,  68662, 11422, 624,    220, 220, 16,  17, 18,
                                   220,  19,   20,  21,  22,    220, 856,   271,   151644, 872, 198, 2132, 594, 5394};
    struct model m;
    model_open(&m, argv[1]);
    struct reference r;
    reference_open(&r, &m);
    struct score s = reference_score(&r, ids, sizeof(ids) / sizeof(*ids));
    assert(s.tokens == 27 && s.hits == 6);
    assert(fabs(s.nll / s.tokens - 5.292031747323) < 1e-5);  // MLX FP32; MLX FP16 gives 5.292456
    reference_close(&r);
    model_close(&m);
    printf("test_reference: ok (%.9f)\n", s.nll / s.tokens);
    return 0;
}
