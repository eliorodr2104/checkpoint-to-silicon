#pragma once

#include "eval.h"

// Verify both pinned records, load their exact gate rows and clone the checked native inputs to private scratch.
// The returned executable path remains valid until gate_detached_close or process exit.
const char *gate_detached_open(struct gate *gate, struct panels *panels, const char *teacher_pin,
                               const char *report_pin, const char *binary);
void gate_detached_close(void);
