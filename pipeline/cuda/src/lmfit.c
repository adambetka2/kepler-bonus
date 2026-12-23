#include "lmfit.h"

#include "kmath.h"
#include "kx.h"
#include "minpack.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

enum { NUMPY_BLOCK = 8192, STOP_ABORT = 1, STOP_ERROR = 2 };

static const double TINY = 1.0e-15;
static const double BOUND_TOLERANCE = 1.0e-13;

static const char NAN_MESSAGE[] =
    "NaN values detected in your input data or the output of your objective/model function - "
    "fitting algorithms cannot handle this! Please read "
    "https://lmfit.github.io/lmfit-py/faq.html#i-get-errors-from-nan-in-my-fit-what-can-i-do "
    "for more information.";
static const char FORMAT_MESSAGE[] = "Unknown format code 'i' for object of type 'int'";
static const char ERRORBARS_MESSAGE[] = " Could not estimate error-bars.";

typedef struct {
    double min;
    double max;
    int index;
} Variable;

typedef struct {
    LmResidual residual;
    void *context;
    int64_t m;
    int count;
    int nvarys;
    int max_nfev;
    int64_t calls;
    bool aborted;
    LmResult *result;
    Variable variables[LM_MAX_PARAMETERS];
    double values[LM_MAX_PARAMETERS];
    double internal[LM_MAX_PARAMETERS];
    double last[LM_MAX_PARAMETERS];
    double *scratch;
} Lmfit;

typedef struct {
    double *x;
    double *fvec;
    double *fjac;
    double *covariance;
    double *work;
    int *ipvt;
} Leastsq;

static double pairwise_sum(const double *a, int64_t n) {
    if (n < 8) {
        double sum = 0.0;
        for (int64_t i = 0; i < n; i++) {
            sum += a[i];
        }
        return sum;
    }
    if (n <= 128) {
        double r[8];
        for (int j = 0; j < 8; j++) {
            r[j] = a[j];
        }
        int64_t i = 8;
        for (; i < n - (n % 8); i += 8) {
            for (int j = 0; j < 8; j++) {
                r[j] += a[i + j];
            }
        }
        double sum = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) {
            sum += a[i];
        }
        return sum;
    }
    int64_t half = n / 2;
    half -= half % 8;
    return pairwise_sum(a, half) + pairwise_sum(a + half, n - half);
}

static double numpy_sum(const double *a, int64_t n) {
    double total = 0.0;
    for (int64_t start = 0; start < n; start += NUMPY_BLOCK) {
        int64_t size = n - start < NUMPY_BLOCK ? n - start : NUMPY_BLOCK;
        total += pairwise_sum(a + start, size);
    }
    return total;
}

static double clip(double value, double min, double max) {
    if (value > max) {
        return max;
    }
    if (value < min) {
        return min;
    }
    return value;
}

static double from_internal(double val, double min, double max) {
    if (min == -INFINITY && max == INFINITY) {
        return val;
    }
    if (max == INFINITY) {
        return min - 1.0 + sqrt(val * val + 1.0);
    }
    if (min == -INFINITY) {
        return max + 1.0 - sqrt(val * val + 1.0);
    }
    return min + (km_sin(val) + 1.0) * (max - min) / 2.0;
}

static double to_internal(double value, double min, double max) {
    if (min == -INFINITY && max == INFINITY) {
        return value;
    }
    if (max == INFINITY) {
        double shifted = value - min + 1.0;
        return sqrt(shifted * shifted - 1.0);
    }
    if (min == -INFINITY) {
        double shifted = max - value + 1.0;
        return sqrt(shifted * shifted - 1.0);
    }
    return km_asin(2.0 * (value - min) / (max - min) - 1.0);
}

static double setup_bounds(double value, double min, double max) {
    double internal = to_internal(value, min, max);
    return fabs(internal) < TINY ? 0.0 : internal;
}

static double scale_gradient(double val, double min, double max) {
    if (min == -INFINITY && max == INFINITY) {
        return 1.0;
    }
    if (max == INFINITY) {
        return val / sqrt(val * val + 1.0);
    }
    if (min == -INFINITY) {
        return -val / sqrt(val * val + 1.0);
    }
    return km_cos(val) * (max - min) / 2.0;
}

static bool bounds_close(double min, double max) {
    if (isinf(min) || isinf(max)) {
        return min == max;
    }
    return fabs(min - max) <= BOUND_TOLERANCE + BOUND_TOLERANCE * fabs(max);
}

static void lm_prepare(Lmfit *fit, const LmParameter *parameters) {
    for (int index = 0; index < fit->count; index++) {
        const LmParameter *parameter = &parameters[index];
        bool swap = parameter->min > parameter->max;
        double min = swap ? parameter->max : parameter->min;
        double max = swap ? parameter->min : parameter->max;
        kx_require(!bounds_close(min, max), "Parameter %d has min == max", index);
        double value = clip(parameter->value, min, max);
        fit->values[index] = value;
        if (parameter->vary) {
            fit->variables[fit->nvarys] = (Variable){min, max, index};
            fit->internal[fit->nvarys] = setup_bounds(value, min, max);
            fit->nvarys += 1;
        }
    }
}

static void lm_externals(Lmfit *fit, const double *internal) {
    for (int v = 0; v < fit->nvarys; v++) {
        const Variable *variable = &fit->variables[v];
        double value = from_internal(internal[v], variable->min, variable->max);
        fit->values[variable->index] = clip(value, variable->min, variable->max);
    }
}

static void lm_error(Lmfit *fit, LmError error, const char *message) {
    fit->result->error = error;
    snprintf(fit->result->message, sizeof(fit->result->message), "%s", message);
}

static int lm_residual(Lmfit *fit, const double *internal, double *residual) {
    lm_externals(fit, internal);
    int code = fit->residual(fit->context, fit->values, residual);
    if (code != 0) {
        fit->result->residual_code = code;
        lm_error(fit, LM_RESIDUAL_FAILED, "residual failed");
        return STOP_ERROR;
    }
    if (!isfinite(numpy_sum(residual, fit->m))) {
        lm_error(fit, LM_VALUE_ERROR, NAN_MESSAGE);
        return STOP_ERROR;
    }
    return 0;
}

static int lm_function(void *context, const double *x, double *fvec) {
    Lmfit *fit = context;
    fit->calls += 1;
    for (int v = 0; v < fit->nvarys; v++) {
        fit->last[v] = x[v];
    }
    if (fit->calls > fit->max_nfev) {
        fit->aborted = true;
        return STOP_ABORT;
    }
    return lm_residual(fit, x, fvec);
}

static void lm_statistics(const Lmfit *fit, const double *residual) {
    LmResult *result = fit->result;
    for (int64_t i = 0; i < fit->m; i++) {
        fit->scratch[i] = residual[i] * residual[i];
    }
    double chisqr = numpy_sum(fit->scratch, fit->m);
    result->ndata = fit->m;
    result->nfree = fit->m - fit->nvarys;
    result->redchi = chisqr / (double)(result->nfree > 1 ? result->nfree : 1);
    double floor = 1.0e-250 * (double)fit->m;
    result->chisqr = floor > chisqr ? floor : chisqr;
    memcpy(result->value, fit->values, sizeof(double) * (size_t)fit->count);
}

static void lm_uncertainties(const Lmfit *fit, const double *best, const double *covariance) {
    LmResult *result = fit->result;
    int n = fit->nvarys;
    for (int index = 0; index < fit->count; index++) {
        result->stderror[index] = 0.0;
        result->has_stderror[index] = true;
    }
    for (int i = 0; i < n; i++) {
        const Variable *variable = &fit->variables[i];
        double gradient = scale_gradient(best[i], variable->min, variable->max);
        double variance = covariance[(int64_t)i * n + i] * (gradient * gradient);
        variance = variance * result->redchi;
        result->stderror[variable->index] = sqrt(variance);
    }
}

static const char *lm_status_message(int ier) {
    if (ier >= 1 && ier <= 3) {
        return "Fit succeeded.";
    }
    if (ier == 0) {
        return "Invalid Input Parameters. I.e. more variables than data points given, "
               "tolerance < 0.0, or no data provided.";
    }
    if (ier == 4) {
        return "One or more variable did not affect the fit.";
    }
    return "Tolerance seems to be too small.";
}

static int lm_nfev(const Lmfit *fit) {
    int64_t nfev = fit->calls - 1;
    if (nfev >= fit->max_nfev) {
        nfev = fit->max_nfev - 1;
    }
    return (int)(nfev + 1);
}

static Leastsq lm_buffers(int64_t m, int n) {
    Leastsq buffers;
    buffers.x = kx_alloc(sizeof(double) * (size_t)(n + 1));
    buffers.fvec = kx_alloc(sizeof(double) * (size_t)(m + 1));
    buffers.fjac = kx_alloc(sizeof(double) * (size_t)(m * n + 1));
    buffers.covariance = kx_alloc(sizeof(double) * (size_t)(n * n + 1));
    buffers.work = kx_alloc(sizeof(double) * (size_t)(n * n + 1));
    buffers.ipvt = kx_alloc(sizeof(int) * (size_t)(n + 1));
    return buffers;
}

static void lm_finish(Lmfit *fit, const Leastsq *buffers, int ier) {
    LmResult *result = fit->result;
    const double *best = fit->aborted ? fit->last : buffers->x;
    bool covariance = ier >= 1 && ier <= 4 &&
        minpack_covariance(
            fit->m, fit->nvarys, buffers->fjac, buffers->ipvt, buffers->covariance, buffers->work);
    result->nfev = lm_nfev(fit);
    if (ier >= 1) {
        lm_externals(fit, best);
    } else if (lm_residual(fit, best, buffers->fvec) != 0) {
        return;
    }
    lm_statistics(fit, buffers->fvec);
    result->status = ier;
    if (ier == 5) {
        lm_error(fit, LM_VALUE_ERROR, FORMAT_MESSAGE);
        return;
    }
    result->success = ier >= 1 && ier <= 4;
    snprintf(result->message, sizeof(result->message), "%s%s", lm_status_message(ier),
        covariance ? "" : ERRORBARS_MESSAGE);
    if (covariance) {
        lm_uncertainties(fit, best, buffers->covariance);
    }
}

static void lm_leastsq(Lmfit *fit) {
    int n = fit->nvarys;
    Leastsq buffers = lm_buffers(fit->m, n);
    for (int v = 0; v < n; v++) {
        buffers.x[v] = fit->internal[v];
    }
    MinpackOptions options = {1.5e-8, 1.5e-8, 0.0, 1.0e-10, 100.0, 2 * fit->max_nfev};
    MinpackResult run = minpack_lmdif(
        lm_function, fit, fit->m, n, buffers.x, buffers.fvec, buffers.fjac, buffers.ipvt, options);
    kx_require(run.info != MINPACK_NO_MEMORY, "lmfit: out of memory");
    if (fit->result->error != LM_OK) {
        return;
    }
    lm_finish(fit, &buffers, fit->aborted ? -1 : run.info);
}

static void lm_improper(Lmfit *fit) {
    double *residual = kx_alloc(sizeof(double) * (size_t)(fit->m + 1));
    if (lm_residual(fit, fit->internal, residual) != 0) {
        return;
    }
    char message[256];
    snprintf(message, sizeof(message),
        "Improper input: func input vector length N=%d must not exceed func output vector "
        "length M=%lld",
        fit->nvarys, (long long)fit->m);
    lm_error(fit, LM_TYPE_ERROR, message);
}

LmResult lm_minimize(LmResidual residual, void *context, int64_t m, const LmParameter *parameters,
    int count, int max_nfev) {
    kx_require(count >= 0 && count <= LM_MAX_PARAMETERS, "lmfit: %d parameters", count);
    kx_require(m >= 0, "lmfit: %lld residuals", (long long)m);
    LmResult result;
    memset(&result, 0, sizeof(result));
    Lmfit fit;
    memset(&fit, 0, sizeof(fit));
    fit.residual = residual;
    fit.context = context;
    fit.m = m;
    fit.count = count;
    fit.result = &result;
    lm_prepare(&fit, parameters);
    fit.max_nfev = max_nfev > 0 ? max_nfev : 2000 * (fit.nvarys + 1);
    fit.scratch = kx_alloc(sizeof(double) * (size_t)(m + 1));
    memcpy(result.value, fit.values, sizeof(double) * (size_t)count);
    result.nvarys = fit.nvarys;
    if (m < fit.nvarys) {
        lm_improper(&fit);
    } else {
        lm_leastsq(&fit);
    }
    return result;
}
