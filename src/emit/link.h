#pragma once
#include <stddef.h>

void link_mapped_text(const char *output, const char *schedule, size_t length, const char *payload);

// Links the runtime with schedule (a lowered schedule.h) and weights (the payload it indexes) into output for a clang
// -mcpu value (the target's; SME code is emitted only when it has SME2), then checks that the binary reports the
// payload's size.
void emit_binary(const char *schedule, const char *weights, const char *output, const char *cpu);

// The same in two steps, for several binaries of one model and target that differ only in the schedule's other
// constants (the tuned TUNE_* values): runtime_build compiles the Metal kernels for the schedule's MODEL_* constants
// and metal.m once; runtime_link compiles native.c with a schedule and links it.
struct runtime { char *scratch, *metallib, *metal_object, mcpu[48]; enum { EMBEDDED_WEIGHTS, MAPPED_WEIGHTS } storage; };
void runtime_build(struct runtime *runtime, const char *schedule, const char *cpu);
void runtime_link(const struct runtime *runtime, const char *schedule, const char *weights, const char *output);
struct file_hash;
// If supplied, verify the exported PLE source and return a digest bound to the published clone.
struct file_hash *runtime_link_attested(const struct runtime *runtime, const char *schedule, const char *weights,
                                       const char *output, const struct file_hash *ple_source);
void runtime_free(struct runtime *runtime);
