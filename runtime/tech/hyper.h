// Gated hyper-connections run-time kernels. See src/reference/tech_hyper.h for the reference arithmetic. The
// carry is H [T][streams][width]. A read is: hyper_norm -> the driver's products down (and inject, same input Hn) ->
// hyper_mid -> the product up -> hyper_read; after the sublayer, hyper_write. The final merge is a read without inject.
// Norm weights are multipliers (the vendor's 1 + w added by lower).
#pragma once

struct hyper_p { unsigned streams, width, rank; float eps; };  // width % 16 == 0, rank % 4 == 0

static void hyper_expand(const struct hyper_p *p, const float *x, unsigned T, float *H);
static void hyper_norm(const struct hyper_p *p, const float *weight, const float *H, unsigned T, float *Hn);
static void hyper_mid(const struct hyper_p *p, float *d, unsigned T);  // d [T][rank] = SiLU(d / streams), in place
// x [T][width] = mean over streams of sigmoid(m) Hn; with inject [T][streams] (the product's output, may be NULL),
// weights [T][streams] = 2 sigmoid(inject / streams) in place.
static void hyper_read(const struct hyper_p *p, const float *Hn, const float *m, unsigned T, float *x, float *inject);
static void hyper_write(const struct hyper_p *p, float *H, const float *y, const float *weights, unsigned T);
