#ifndef KX_TRF_H
#define KX_TRF_H

#include <stdint.h>

#define CURVE_MAX_PARAMS 8

typedef int (*CurveModel)(void *context, const double *p, double *out);

typedef struct {
    int n;
    const double *p0;
    const double *lower;
    const double *upper;
    int64_t max_nfev;
} CurveOptions;

typedef enum {
    CURVE_OK,
    CURVE_NOT_FOUND,
    CURVE_INVALID,
    CURVE_MODEL_FAILED,
    CURVE_NO_MEMORY
} CurveStatus;

typedef struct {
    int64_t nfev;
    int64_t njev;
    int termination;
    double cost;
    double optimality;
} CurveReport;

CurveStatus curve_fit_trf(CurveModel model, void *context, int64_t m, const double *ydata,
    const double *sigma, CurveOptions options, double *popt, CurveReport *report);

#endif
