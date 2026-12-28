// Numbers as the status line and the status popup write them.
#pragma once

#include <stddef.h>
#include <stdint.h>
#include <wchar.h>

// Bytes in GiB with one decimal below 100: "6.2", "120".
void format_gib(wchar_t *out, size_t size, uint64_t bytes);
// Bytes with their unit: "24 MiB", "1.5 GiB".
void format_size(wchar_t *out, size_t size, double bytes);
// A token count, shortened from 10,000: "8192", "12.3k", "128k".
void format_count(wchar_t *out, size_t size, uint64_t count);
// A duration: "0.4s", "12s", "2m05s".
void format_duration(wchar_t *out, size_t size, int64_t ms);
