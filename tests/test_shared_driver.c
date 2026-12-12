#include "../src/emit/shared_driver.h"
#include <assert.h>
#include <stdlib.h>

static char *upgrade(const char *driver)
{
    char *result = NULL;
    size_t size;
    FILE *stream = open_memstream(&result, &size);
    assert(stream && copy_shared_driver(stream, driver, strlen(driver)) && !fclose(stream));
    return result;
}

int main(void)
{
    char *fresh = NULL;
    size_t size;
    FILE *stream = open_memstream(&fresh, &size);
    emit_moe_visit(stream, "moe", "router", 1, 3, 0, true);
    assert(!fclose(stream));
    char *legacy = strchr(fresh, '\n') + 1;
    char *updated = upgrade(legacy), *again = upgrade(updated);
    assert(!strcmp(updated, fresh) && !strcmp(again, fresh));
    printf("if (fresh) {\n%s} else {\n%s}\n", fresh, updated);
    char *other = strstr(legacy, "router_shared");
    *other = 'X';
    char *unmatched = upgrade(legacy);
    assert(!strcmp(unmatched, legacy));
    free(unmatched);
    free(updated);
    free(again);
    free(fresh);
}
