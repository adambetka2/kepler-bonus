#ifndef KX_LMFIT_H
#define KX_LMFIT_H

#include <stdbool.h>
#include <stdint.h>

enum { LM_MAX_PARAMETERS = 64 };

typedef enum { LM_OK, LM_VALUE_ERROR, LM_TYPE_ERROR, LM_RESIDUAL_FAILED } LmError;

typedef struct {
    double value;
    double min;
    double max;
    bool vary;
} LmParameter;

typedef int (*LmResidual)(void *context, const double *values, double *residual);

typedef struct {
    LmError error;
    int residual_code;
    bool success;
    int status;
    char message[256];
    int nfev;
    int64_t ndata;
    int nvarys;
    int64_t nfree;
    double chisqr;
    double redchi;
    double value[LM_MAX_PARAMETERS];
    double stderror[LM_MAX_PARAMETERS];
    bool has_stderror[LM_MAX_PARAMETERS];
} LmResult;

LmResult lm_minimize(LmResidual residual, void *context, int64_t m, const LmParameter *parameters,
    int count, int max_nfev);

#endif
