#include "core/platform.h"
#include "views/shared/units.h"

void format_gib(wchar_t *out, size_t size, uint64_t bytes)
{
    const double gib = (double)bytes / 1073741824.0;
    (void)swprintf(out, size, gib < 99.95 ? L"%.1f" : L"%.0f", gib);
}

void format_size(wchar_t *out, size_t size, double bytes)
{
    if (bytes < 1073741824.0) (void)swprintf(out, size, L"%.0f MiB", bytes / 1048576.0);
    else (void)swprintf(out, size, L"%.1f GiB", bytes / 1073741824.0);
}

void format_count(wchar_t *out, size_t size, uint64_t count)
{
    if (count < 10000) (void)swprintf(out, size, L"%ju", (uintmax_t)count);
    else if (count < 100000) (void)swprintf(out, size, L"%.1fk", (double)count / 1000);
    else (void)swprintf(out, size, L"%juk", (uintmax_t)(count / 1000));
}

void format_duration(wchar_t *out, size_t size, int64_t ms)
{
    if (ms < 0) ms = 0;
    if (ms < 10000) (void)swprintf(out, size, L"%.1fs", (double)ms / 1000);
    else if (ms < 60000) (void)swprintf(out, size, L"%llds", (long long)(ms / 1000));
    else (void)swprintf(out, size, L"%lldm%02llds", (long long)(ms / 60000), (long long)(ms / 1000 % 60));
}
