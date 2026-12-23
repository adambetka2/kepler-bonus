#ifndef KX_LBFGSB_H
#define KX_LBFGSB_H

#include <stdint.h>

typedef int (*LbfgsbObjective)(void *context, const double *x, double *f);

typedef struct {
    int maxiter;
    int maxfun;
} LbfgsbOptions;

typedef struct {
    double f;
    int nit;
    int nfev;
    int status;
    int stopped;
} LbfgsbResult;

LbfgsbResult lbfgsb_minimize(
    LbfgsbObjective objective, void *context, int n, double *x, LbfgsbOptions options);

#endif
