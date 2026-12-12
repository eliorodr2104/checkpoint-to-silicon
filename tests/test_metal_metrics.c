#include "../runtime/metal_metrics.h"
#include <assert.h>
#include <stdlib.h>

static void expect(struct metal_request r, struct gpu_hybrid_metrics m, const char *backend, const char *why)
{
    char *data = NULL, match[128];
    size_t len;
    FILE *f = open_memstream(&data, &len);
    metal_report(f, r, m);
    fclose(f);
    snprintf(match, sizeof match, "\"metal_executed_backend\":\"%s\"", backend);
    assert(strstr(data, match));
    snprintf(match, sizeof match, "\"metal_fallback_reason\":\"%s\"", why);
    assert(strstr(data, match));
    free(data);
}
int main(void)
{
    struct metal_request r = {.backend="hybrid", .mask=6};
    struct gpu_hybrid_metrics m = {0};
    expect(r, m, "cpu", "unavailable");
    r.available = 1;
    m.commands = 1;
    expect(r, m, "cpu", "no-work");
    m.dispatch[M_MESSAGE] = 3;
    expect(r, m, "hybrid", "partial");
    m.dispatch[M_BF16] = 1;
    expect(r, m, "hybrid", "");
    m.rejected[M_MESSAGE] = 1;
    expect(r, m, "hybrid", "partial");
    r.mask = 256;
    m = (struct gpu_hybrid_metrics){.commands=1, .dispatch={[M_SHARED]=4}};
    expect(r, m, "hybrid", "");
    m.rejected[M_SHARED] = 1;
    expect(r, m, "hybrid", "partial");
    m.failure = "command";
    expect(r, m, "hybrid", "command");
    r = (struct metal_request){.backend="split", .available=1};
    m = (struct gpu_hybrid_metrics){.commands=1, .dispatch={[M_Q]=1}};
    expect(r, m, "gpu", "partial");
    m.split = 1;
    expect(r, m, "split", "");
}
