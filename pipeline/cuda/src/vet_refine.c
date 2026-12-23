#include "fit.h"
#include "kmath.h"
#include "vet.h"
#include "window.h"

#include <math.h>
#include <string.h>

static const char *const NAN_MESSAGE =
    "NaN values detected in your input data or the output of your objective/model function - "
    "fitting algorithms cannot handle this! Please read "
    "https://lmfit.github.io/lmfit-py/faq.html#i-get-errors-from-nan-in-my-fit-what-can-i-do "
    "for more information.";

typedef struct {
    const Vetter *v;
    TransitWindow window;
    double *lc;
    double *base;
} Refinement;

static int transit_residual(void *context, const double *values, double *out) {
    Refinement *r = context;
    const Vetter *v = r->v;
    double logdepth = values[0], per = values[1], t0 = values[2], tdur = values[3], b = values[4];
    double rp = sqrt(km_pow(10.0, logdepth));
    double a = sqrt((1.0 + rp) * (1.0 + rp) - b * b) / km_sin((KM_PI * tdur) / per);
    if (b / a > 1.0) {
        for (int64_t i = 0; i < v->time.n; i++)
            out[i] = 1e20;
        return 0;
    }
    TransitParams params = {
        t0, per, rp, a, km_acos(b / a) * (180.0 / KM_PI), {v->u[0], v->u[1], v->u[2], v->u[3]}};
    memcpy(out, r->base, sizeof(double) * (size_t)v->time.n);
    int64_t runs = transit_window_sparse(&r->window, &params, r->lc);
    const int64_t *order = r->window.order;
    const int64_t *idx = r->window.runs;
    for (int64_t k = 0; k < runs; k++) {
        int64_t i = order ? order[idx[k]] : idx[k];
        out[i] = (v->flux.v[i] - r->lc[i]) / v->error.v[i];
    }
    return 0;
}

void fit_require(const FitResult *result) {
    if (result->failure == FIT_FAILURE_NONFINITE)
        kx_fail("%s", NAN_MESSAGE);
    kx_require(result->failure == FIT_FAILURE_NONE, "fit failed (%d)", (int)result->failure);
}

void refine_transit(const Vetter *v, int64_t index, Metrics *out) {
    const Tce *t = &v->tces[index];
    double period = t->period, width = t->tdur, epoch = t->t0;
    double span = vec_max(v->time) - vec_min(v->time);
    bool fixed = period > span;
    FitParameter params[5] = {
        {-3.0, -6.0, 0.0, true},
        fixed ? (FitParameter){span, -INFINITY, INFINITY, false}
              : (FitParameter){period, 0.99 * period, 1.01 * period, true},
        {epoch, epoch - 2 * width, epoch + 2 * width, true},
        {width, 0.25 * width, fmin(2 * width, period / 2), true},
        {0.1, 0.0, 1.0, true},
    };
    double *base = kx_alloc(sizeof(double) * (size_t)v->time.n);
    for (int64_t i = 0; i < v->time.n; i++)
        base[i] = (v->flux.v[i] - 1.0) / v->error.v[i];
    Refinement r = {v, transit_window(v->time.v, v->time.n, v->exposure, 5),
        kx_alloc(sizeof(double) * (size_t)v->time.n), base};
    FitProblem problem = {
        5, params, v->time.n, transit_residual, &r, FIT_LEASTSQ, REDUCE_CHISQUARE, 0};
    FitResult result = fit_minimize(&problem);
    fit_require(&result);
    double depth = km_pow(10.0, result.values[0]);
    Tce *refined = &v->refined[index];
    *refined = (Tce){
        t->star, fixed ? period : result.values[1], depth, result.values[2], result.values[3]};
    metric_number(out, "tce_id", t->star + (double)(index + 1) * 1e-2);
    metric_number(out, "period", refined->period);
    metric_number(out, "depth_ppt", depth * 1e3);
    metric_number(out, "tdur", refined->tdur);
    metric_number(out, "t0", refined->t0);
    metric_number(out, "b", result.values[4]);
    fit_result_free(&result);
}
