#ifndef KX_MINPACK_H
#define KX_MINPACK_H

#include <stdbool.h>
#include <stdint.h>

enum { MINPACK_STOPPED = -1, MINPACK_NO_MEMORY = -2 };

typedef int (*MinpackFunction)(void *context, const double *x, double *fvec);

typedef struct {
    double ftol;
    double xtol;
    double gtol;
    double epsfcn;
    double factor;
    int maxfev;
} MinpackOptions;

typedef struct {
    int info;
    int nfev;
    int stopped;
} MinpackResult;

MinpackResult minpack_lmdif(MinpackFunction function, void *context, int64_t m, int n, double *x,
    double *fvec, double *fjac, int *ipvt, MinpackOptions options);
bool minpack_covariance(
    int64_t m, int n, const double *fjac, const int *ipvt, double *covariance, double *work);

#endif
