// RMS norm in FP32: the sum of squares in double, then x times the scale times the weight (none: unweighted).
#include <math.h>

#include "interpret.h"

void tech_rms_row(const float *x, const float *weight, size_t width, float eps, float *y)
{
    double sum = 0;
    for (size_t i = 0; i < width; ++i) sum += (double)x[i] * x[i];
    const float scale = (float)(1 / sqrt(sum / width + eps));
    for (size_t i = 0; i < width; ++i) y[i] = weight ? x[i] * scale * weight[i] : x[i] * scale;
}

struct norm_job { const float *x, *weight; size_t width; float eps; float *y; };

static void norm_rows(const void *context, size_t begin, size_t end)
{
    const struct norm_job *j = context;
    for (size_t t = begin; t < end; ++t) tech_rms_row(j->x + t * j->width, j->weight, j->width, j->eps, j->y + t * j->width);
}

void tech_rms(const float *x, size_t rows, size_t width, float eps, const float *weight, float *y)
{
    parallel_for(rows, 16, &(struct norm_job){x, weight, width, eps, y}, norm_rows);
}
