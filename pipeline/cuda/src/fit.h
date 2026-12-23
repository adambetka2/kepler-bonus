#ifndef KX_FIT_H
#define KX_FIT_H

#include <stdbool.h>
#include <stdint.h>

typedef struct {
    double value;
    double min;
    double max;
    bool vary;
} FitParameter;

typedef int (*FitResidual)(void *context, const double *values, double *out);

typedef enum { FIT_LEASTSQ, FIT_LBFGSB } FitMethod;

typedef enum { REDUCE_CHISQUARE, REDUCE_NEGLOGCAUCHY } FitReduce;

typedef enum {
    FIT_FAILURE_NONE,
    FIT_FAILURE_RESIDUAL,
    FIT_FAILURE_NONFINITE,
    FIT_FAILURE_INPUT,
    FIT_FAILURE_EVALUATIONS,
    FIT_FAILURE_MEMORY
} FitFailure;

typedef struct {
    int count;
    const FitParameter *params;
    int64_t m;
    FitResidual residual;
    void *context;
    FitMethod method;
    FitReduce reduce;
    int max_nfev;
} FitProblem;

typedef struct {
    double *values;
    double *stderror;
    bool covariance;
    bool errorbars;
    bool aborted;
    bool success;
    bool failed;
    FitFailure failure;
    int residual_code;
    int nvarys;
    int nfev;
    int ier;
    int status;
    double chisqr;
    double redchi;
    double aic;
    double bic;
    int64_t ndata;
    int64_t nfree;
} FitResult;

FitResult fit_minimize(const FitProblem *problem);
void fit_result_free(FitResult *result);

#endif
