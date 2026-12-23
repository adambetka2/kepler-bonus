#include "kmath.h"
#include "trf.h"
#include "vet.h"
#include "window.h"

#include <math.h>

static const double NWIDTH = 4.0;
static const double SINE_SCALES[3] = {0.5, 1.0, 2.0};

typedef struct {
    const double *x;
    int64_t n;
} Sine;

typedef struct {
    TransitWindow window;
    double u[4];
} TransitFit;

typedef struct {
    double *x;
    double *y;
    double *err;
    int64_t n;
} Window;

static int sine_model(void *context, const double *p, double *out) {
    const Sine *s = context;
    for (int64_t i = 0; i < s->n; i++)
        out[i] = p[0] + p[1] * km_cos((2.0 * KM_PI) * (s->x[i] - p[3]) / p[2]);
    return 0;
}

static double orbit_of(double width) { return KM_PI * width / km_asin(1.0 / 50.0); }

static int transit_model(void *context, const double *p, double *out) {
    TransitFit *f = context;
    TransitParams params = {
        p[2], orbit_of(p[1]), km_pow(10.0, p[0]), 50.0, 90.0, {f->u[0], f->u[1], f->u[2], f->u[3]}};
    transit_window_curve(&f->window, &params, out);
    for (int64_t i = 0; i < f->window.n; i++)
        out[i] = out[i] - 1.0 + p[3];
    return 0;
}

static double chi2_of(const Window *d, const double *model) {
    Vec terms = vec_new(d->n);
    for (int64_t i = 0; i < d->n; i++) {
        double r = d->y[i] - model[i];
        terms.v[i] = (r * r) / (d->err[i] * d->err[i]);
    }
    return vec_sum(terms);
}

static void curve_require(CurveStatus status) {
    kx_require(status != CURVE_NOT_FOUND,
        "Optimal parameters not found: The maximum number of "
        "function evaluations is exceeded.");
    kx_require(status != CURVE_INVALID, "Residuals are not finite in the initial point.");
    kx_require(status == CURVE_OK, "curve fit failed (%d)", (int)status);
}

static double sine_chi2(const Window *d, double depth, double width) {
    Sine s = {d->x, d->n};
    double best = INFINITY;
    double *model = kx_alloc(sizeof(double) * (size_t)d->n);
    for (int k = 0; k < 3; k++) {
        double p0[4] = {0.0, depth, SINE_SCALES[k] * width, 0.0};
        double lower[4] = {-INFINITY, -INFINITY, p0[2] / 3.0, -INFINITY};
        double upper[4] = {INFINITY, INFINITY, p0[2] * 4.0, INFINITY};
        double popt[4];
        CurveOptions options = {4, p0, lower, upper, 0};
        CurveReport report;
        curve_require(curve_fit_trf(sine_model, &s, d->n, d->y, d->err, options, popt, &report));
        sine_model(&s, popt, model);
        double chi2 = chi2_of(d, model);
        best = k == 0 || chi2 < best ? chi2 : best;
    }
    return best;
}

static double transit_chi2(const Vetter *v, const Window *d, double depth, double width) {
    TransitFit f = {
        transit_window(d->x, d->n, v->exposure, 1), {v->u[0], v->u[1], v->u[2], v->u[3]}};
    double p0[4] = {km_log10(depth), width, 0.0, 0.0};
    double lower[4] = {-8.0, width / 5.0, -width, -1.0};
    double upper[4] = {0.0, width * 5.0, width, 1.0};
    double popt[4];
    double *model = kx_alloc(sizeof(double) * (size_t)d->n);
    CurveOptions options = {4, p0, lower, upper, 1000 * d->n};
    CurveReport report;
    curve_require(curve_fit_trf(transit_model, &f, d->n, d->y, d->err, options, popt, &report));
    transit_model(&f, popt, model);
    return chi2_of(d, model);
}

static Window window_near(const Vetter *v, const Tce *t) {
    int64_t n = v->time.n;
    Window d = {kx_alloc(sizeof(double) * (size_t)(n + 1)),
        kx_alloc(sizeof(double) * (size_t)(n + 1)), kx_alloc(sizeof(double) * (size_t)(n + 1)), 0};
    double half = t->tdur * NWIDTH / 2;
    for (int64_t i = 0; i < n; i++) {
        double fold = phase_offset(v->time.v[i], t->period, t->t0);
        if (fabs(fold) > half)
            continue;
        d.x[d.n] = fold;
        d.y[d.n] = v->flux.v[i] - 1.0;
        d.err[d.n++] = v->error.v[i];
    }
    return d;
}

void cosine_vs_transit(const Vetter *v, int64_t index, const bool *previous, Metrics *out) {
    (void)previous;
    const Tce *t = &v->refined[index];
    double depth = sqrt(t->mes);
    Window d = window_near(v, t);
    double sine = sine_chi2(&d, depth, t->tdur) / (double)d.n;
    double transit = transit_chi2(v, &d, depth, t->tdur) / (double)d.n;
    double freedom = (double)d.n - 3.0;
    metric_number(out, "global_tran_red_chi2", transit);
    metric_number(out, "global_sin_red_chi2", sine);
    metric_number(out, "global_tran_chi2", transit * freedom);
    metric_number(out, "global_sin_chi2", sine * freedom);
    metric_number(out, "global_diff_red_chi2", transit - sine);
    metric_number(out, "global_diff_chi2", (transit - sine) * freedom);
}
