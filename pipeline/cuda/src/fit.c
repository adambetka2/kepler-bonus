#include "fit.h"

#include "kmath.h"
#include "lbfgsb.h"
#include "minpack.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

enum { NUMPY_BLOCK = 8192, STOP_ABORT = 1, STOP_FAILED = 2 };

typedef struct {
    double low;
    double high;
    int index;
} Variable;

typedef struct {
    const FitProblem *problem;
    int nvarys;
    int max_nfev;
    int nfev;
    bool aborted;
    FitFailure failure;
    int residual_code;
    Variable *variables;
    double *internal;
    double *last;
    double *values;
    double *residual;
    double *scratch;
} Fit;

typedef struct {
    Variable *variables;
    double *doubles;
} FitMemory;

typedef struct {
    double *fvec;
    double *fjac;
    double *covariance;
    double *work;
    double *gradient;
    int *ipvt;
} Leastsq;

static double pairwise_sum(const double *a, int64_t n) {
    if (n < 8) {
        double res = 0.0;
        for (int64_t i = 0; i < n; i++) {
            res += a[i];
        }
        return res;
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
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) {
            res += a[i];
        }
        return res;
    }
    int64_t n2 = n / 2;
    n2 -= n2 % 8;
    return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
}

static double numpy_sum(const double *a, int64_t n) {
    double total = 0.0;
    for (int64_t start = 0; start < n; start += NUMPY_BLOCK) {
        int64_t size = n - start < NUMPY_BLOCK ? n - start : NUMPY_BLOCK;
        total += pairwise_sum(a + start, size);
    }
    return total;
}

static double from_internal(double val, double low, double high) {
    if (low == -INFINITY && high == INFINITY) {
        return val;
    }
    if (high == INFINITY) {
        return low - 1.0 + sqrt(val * val + 1.0);
    }
    if (low == -INFINITY) {
        return high + 1.0 - sqrt(val * val + 1.0);
    }
    return low + (km_sin(val) + 1.0) * (high - low) / 2.0;
}

static double external(double val, double low, double high) {
    double value = from_internal(val, low, high);
    if (value > high) {
        value = high;
    } else if (value < low) {
        value = low;
    }
    return value;
}

static double setup_bound(double value, double low, double high) {
    if (low == -INFINITY && high == INFINITY) {
        return value;
    }
    if (high == INFINITY) {
        double shifted = value - low + 1.0;
        return sqrt(shifted * shifted - 1.0);
    }
    if (low == -INFINITY) {
        double shifted = high - value + 1.0;
        return sqrt(shifted * shifted - 1.0);
    }
    return km_asin(2.0 * (value - low) / (high - low) - 1.0);
}

static double to_internal(double value, double low, double high) {
    double internal = setup_bound(value, low, high);
    return fabs(internal) < 1.0e-15 ? 0.0 : internal;
}

static double scale_gradient(double val, double low, double high) {
    if (low == -INFINITY && high == INFINITY) {
        return 1.0;
    }
    if (high == INFINITY) {
        return val / sqrt(val * val + 1.0);
    }
    if (low == -INFINITY) {
        return -val / sqrt(val * val + 1.0);
    }
    return km_cos(val) * (high - low) / 2.0;
}

static bool bounds_close(double low, double high) {
    if (isinf(low) || isinf(high)) {
        return low == high;
    }
    return fabs(low - high) <= 1.0e-13 + 1.0e-13 * fabs(high);
}

static bool fit_parameter(Fit *fit, int index) {
    const FitParameter *parameter = &fit->problem->params[index];
    double low = parameter->min;
    double high = parameter->max;
    if (low > high) {
        low = parameter->max;
        high = parameter->min;
    }
    if (bounds_close(low, high)) {
        return false;
    }
    double value = parameter->value;
    if (value > high) {
        value = high;
    }
    if (value < low) {
        value = low;
    }
    fit->values[index] = value;
    if (parameter->vary) {
        Variable *variable = &fit->variables[fit->nvarys];
        variable->low = low;
        variable->high = high;
        variable->index = index;
        fit->internal[fit->nvarys] = to_internal(value, low, high);
        fit->nvarys += 1;
    }
    return true;
}

static bool fit_open(Fit *fit, FitMemory *memory, const FitProblem *problem) {
    memset(fit, 0, sizeof(*fit));
    fit->problem = problem;
    fit->failure = FIT_FAILURE_MEMORY;
    int64_t count = problem->count > 0 ? problem->count : 0;
    int64_t m = problem->m > 0 ? problem->m : 0;
    memory->variables = malloc(sizeof(Variable) * (size_t)(count + 1));
    memory->doubles = malloc(sizeof(double) * (size_t)(3 * count + 2 * m + 1));
    if (memory->variables == NULL || memory->doubles == NULL) {
        return false;
    }
    double *block = memory->doubles;
    fit->variables = memory->variables;
    fit->internal = block;
    fit->last = block + count;
    fit->values = block + 2 * count;
    fit->residual = block + 3 * count;
    fit->scratch = block + 3 * count + m;
    fit->failure = FIT_FAILURE_INPUT;
    if (problem->count < 0 || problem->m < 0) {
        return false;
    }
    for (int index = 0; index < problem->count; index++) {
        if (!fit_parameter(fit, index)) {
            return false;
        }
    }
    fit->failure = FIT_FAILURE_NONE;
    fit->max_nfev = problem->max_nfev > 0 ? problem->max_nfev : 2000 * (fit->nvarys + 1);
    return true;
}

static void fit_close(FitMemory *memory) {
    free(memory->variables);
    free(memory->doubles);
}

static int fit_evaluate(Fit *fit, const double *x, double *out) {
    const FitProblem *problem = fit->problem;
    for (int v = 0; v < fit->nvarys; v++) {
        const Variable *variable = &fit->variables[v];
        fit->values[variable->index] = external(x[v], variable->low, variable->high);
    }
    fit->nfev += 1;
    for (int v = 0; v < fit->nvarys; v++) {
        fit->last[v] = x[v];
    }
    if (fit->nfev > fit->max_nfev) {
        fit->aborted = true;
        return STOP_ABORT;
    }
    int code = problem->residual(problem->context, fit->values, out);
    if (code != 0) {
        fit->failure = FIT_FAILURE_RESIDUAL;
        fit->residual_code = code;
        return STOP_FAILED;
    }
    if (!isfinite(numpy_sum(out, problem->m))) {
        fit->failure = FIT_FAILURE_NONFINITE;
        return STOP_FAILED;
    }
    return 0;
}

static double fit_reduce(const Fit *fit) {
    int64_t m = fit->problem->m;
    const double *r = fit->residual;
    double *terms = fit->scratch;
    if (fit->problem->reduce == REDUCE_CHISQUARE) {
        for (int64_t i = 0; i < m; i++) {
            terms[i] = r[i] * r[i];
        }
        return numpy_sum(terms, m);
    }
    double scale = 1.0 / KM_PI;
    for (int64_t i = 0; i < m; i++) {
        terms[i] = km_log(scale / (1.0 + r[i] * r[i]));
    }
    return -numpy_sum(terms, m);
}

static void fit_statistics(const Fit *fit, FitResult *result) {
    int64_t m = fit->problem->m;
    for (int64_t i = 0; i < m; i++) {
        fit->scratch[i] = fit->residual[i] * fit->residual[i];
    }
    double chisqr = numpy_sum(fit->scratch, m);
    int64_t nfree = m - fit->nvarys;
    result->ndata = m;
    result->nfree = nfree;
    result->redchi = chisqr / (double)(nfree > 1 ? nfree : 1);
    double floor = 1.0e-250 * (double)m;
    if (floor > chisqr) {
        chisqr = floor;
    }
    result->chisqr = chisqr;
    double neg2_log_likel = (double)m * km_log(chisqr / (double)m);
    result->aic = neg2_log_likel + 2.0 * fit->nvarys;
    result->bic = neg2_log_likel + km_log((double)m) * fit->nvarys;
    memcpy(result->values, fit->values, sizeof(double) * (size_t)fit->problem->count);
}

static void fit_uncertainties(
    const Fit *fit, const double *best, const Leastsq *buffers, FitResult *result) {
    int n = fit->nvarys;
    double *covar = buffers->covariance;
    double *gradient = buffers->gradient;
    for (int i = 0; i < n; i++) {
        gradient[i] = scale_gradient(best[i], fit->variables[i].low, fit->variables[i].high);
    }
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            covar[i * n + j] = covar[i * n + j] * (gradient[i] * gradient[j]);
            covar[i * n + j] = covar[i * n + j] * result->redchi;
        }
    }
    for (int index = 0; index < fit->problem->count; index++) {
        result->stderror[index] = 0.0;
    }
    bool errorbars = true;
    for (int i = 0; i < n; i++) {
        double stderror = sqrt(covar[i * n + i]);
        result->stderror[fit->variables[i].index] = stderror;
        errorbars = errorbars && stderror > 0.0;
    }
    result->covariance = true;
    result->errorbars = errorbars;
}

static int leastsq_function(void *context, const double *x, double *fvec) {
    return fit_evaluate((Fit *)context, x, fvec);
}

static bool leastsq_open(Leastsq *buffers, int64_t m, int n) {
    size_t doubles = (size_t)(m + m * n + 2 * n * n + n + 1);
    buffers->fvec = malloc(sizeof(double) * doubles);
    buffers->ipvt = malloc(sizeof(int) * (size_t)(n + 1));
    if (buffers->fvec == NULL || buffers->ipvt == NULL) {
        free(buffers->fvec);
        free(buffers->ipvt);
        return false;
    }
    buffers->fjac = buffers->fvec + m;
    buffers->covariance = buffers->fjac + m * n;
    buffers->work = buffers->covariance + n * n;
    buffers->gradient = buffers->work + n * n;
    return true;
}

static void leastsq_close(Leastsq *buffers) {
    free(buffers->fvec);
    free(buffers->ipvt);
}

static void leastsq_finish(Fit *fit, const Leastsq *buffers, int info, FitResult *result) {
    const double *best = fit->internal;
    int ier = info;
    bool covariance = false;
    if (fit->aborted) {
        best = fit->last;
        ier = -1;
    } else if (ier >= 1 && ier <= 4) {
        covariance = minpack_covariance(fit->problem->m, fit->nvarys, buffers->fjac, buffers->ipvt,
            buffers->covariance, buffers->work);
    }
    fit->nfev -= 1;
    if (fit->nfev >= fit->max_nfev) {
        fit->nfev = fit->max_nfev - 1;
    }
    int code = fit_evaluate(fit, best, fit->residual);
    if (code == STOP_ABORT) {
        fit->failure = FIT_FAILURE_EVALUATIONS;
    }
    if (code != 0) {
        return;
    }
    fit_statistics(fit, result);
    result->ier = ier;
    result->success = ier >= 1 && ier <= 4;
    if (covariance) {
        fit_uncertainties(fit, best, buffers, result);
    }
}

static void fit_leastsq(Fit *fit, FitResult *result) {
    int n = fit->nvarys;
    int64_t m = fit->problem->m;
    if (m < n) {
        fit->failure = FIT_FAILURE_INPUT;
        return;
    }
    Leastsq buffers;
    if (!leastsq_open(&buffers, m, n)) {
        fit->failure = FIT_FAILURE_MEMORY;
        return;
    }
    MinpackOptions options = {1.5e-8, 1.5e-8, 0.0, 1.0e-10, 100.0, 2 * fit->max_nfev};
    MinpackResult lm = {0, 0, 0};
    if (n > 0) {
        lm = minpack_lmdif(leastsq_function, fit, m, n, fit->internal, buffers.fvec, buffers.fjac,
            buffers.ipvt, options);
    }
    if (lm.info == MINPACK_NO_MEMORY) {
        fit->failure = FIT_FAILURE_MEMORY;
    }
    if (fit->failure == FIT_FAILURE_NONE) {
        leastsq_finish(fit, &buffers, lm.info, result);
    }
    leastsq_close(&buffers);
}

static int lbfgsb_objective(void *context, const double *x, double *f) {
    Fit *fit = context;
    int code = fit_evaluate(fit, x, fit->residual);
    if (code != 0) {
        return code;
    }
    int64_t m = fit->problem->m;
    if (m == 0) {
        fit->failure = FIT_FAILURE_INPUT;
        return STOP_FAILED;
    }
    *f = m == 1 ? fit->residual[0] : fit_reduce(fit);
    return 0;
}

static void fit_scalar(Fit *fit, FitResult *result) {
    int limit = 2 * fit->max_nfev;
    LbfgsbOptions options = {limit, limit};
    if (fit->nvarys == 0) {
        fit->failure = FIT_FAILURE_INPUT;
        return;
    }
    LbfgsbResult run = lbfgsb_minimize(lbfgsb_objective, fit, fit->nvarys, fit->internal, options);
    if (fit->failure != FIT_FAILURE_NONE) {
        return;
    }
    bool aborted = fit->aborted;
    const double *x = aborted ? fit->last : fit->internal;
    if (aborted) {
        fit->nfev -= 2;
    }
    int code = fit_evaluate(fit, x, fit->residual);
    if (code == STOP_ABORT) {
        fit->failure = FIT_FAILURE_EVALUATIONS;
    }
    if (code != 0) {
        return;
    }
    fit->nfev += aborted ? 1 : -1;
    fit_statistics(fit, result);
    result->status = aborted ? -1 : run.status;
    result->success = !aborted && run.status == 0;
}

FitResult fit_minimize(const FitProblem *problem) {
    FitResult result;
    memset(&result, 0, sizeof(result));
    int count = problem->count > 0 ? problem->count : 0;
    result.values = malloc(sizeof(double) * (size_t)(2 * count + 1));
    if (result.values == NULL) {
        result.failed = true;
        result.failure = FIT_FAILURE_MEMORY;
        return result;
    }
    result.stderror = result.values + count;
    for (int index = 0; index < count; index++) {
        result.values[index] = problem->params[index].value;
        result.stderror[index] = NAN;
    }
    Fit fit;
    FitMemory memory = {NULL, NULL};
    if (fit_open(&fit, &memory, problem)) {
        memcpy(result.values, fit.values, sizeof(double) * (size_t)count);
        if (problem->method == FIT_LEASTSQ) {
            fit_leastsq(&fit, &result);
        } else {
            fit_scalar(&fit, &result);
        }
    }
    result.nvarys = fit.nvarys;
    result.nfev = fit.nfev;
    result.aborted = fit.aborted;
    result.failure = fit.failure;
    result.failed = fit.failure != FIT_FAILURE_NONE;
    result.residual_code = fit.residual_code;
    fit_close(&memory);
    return result;
}

void fit_result_free(FitResult *result) {
    free(result->values);
    result->values = NULL;
    result->stderror = NULL;
}
