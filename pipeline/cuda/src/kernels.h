#ifndef KX_KERNELS_H
#define KX_KERNELS_H

#include <stdint.h>

enum { KERNEL_PARAMS = 7 };

typedef enum { KERNEL_TRAP, KERNEL_BOX, KERNEL_SPSD, KERNEL_SINE } KernelKind;

typedef struct {
    KernelKind kind;
    int64_t n;
    const double *x;
    const double *data;
    const double *err;
    int count;
    int map[KERNEL_PARAMS];
} KernelFit;

int kernel_residual(void *context, const double *values, double *out);

#endif
