#ifndef MODELC_KV_HEAD_FORMATS_H
#define MODELC_KV_HEAD_FORMATS_H

// int8, int8 keys and compact rotate a whole head with a power-of-two Hadamard.
// FP16, e4m3 and KIVI do not use that rotation.
#define KV_HEAD_FORMATS(width) ((((width) & ((width) - 1)) == 0) ? 0x3fu : 0x15u)

#endif
