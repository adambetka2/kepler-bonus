#include "window.h"

#include "kmath.h"

#include <math.h>
#include <string.h>

static const double MARGIN = 1e-6;
static const double ANGLE_MARGIN = 1e-9;
static const double PHASE_MARGIN = 1e-12;
static const double RUN_MARGIN = 1e-9;
static const double ROUTE_FRACTION = 0.08;
enum { INTERPOLATE_POINTS = 2048 };

static void supersample(TransitWindow *w, const double *t, double exposure) {
    int f = w->factor;
    double offsets[16] = {0.0};
    if (f > 1) {
        double step = (exposure / 2.0 - (-exposure / 2.0)) / (double)(f - 1);
        for (int k = 0; k < f; k++)
            offsets[k] = (double)k * step + (-exposure / 2.0);
        offsets[f - 1] = exposure / 2.0;
    }
    w->spread = 0.0;
    for (int64_t i = 0; i < w->n; i++)
        for (int k = 0; k < f; k++) {
            double s = f > 1 ? offsets[k] + t[i] : t[i];
            w->ts[i * f + k] = s;
            w->spread = fmax(w->spread, fabs(s - t[i]));
        }
}

static void sort_times(TransitWindow *w, const double *t) {
    bool ascending = true;
    for (int64_t i = 1; i < w->n && ascending; i++)
        ascending = t[i] >= t[i - 1];
    w->sorted = kx_alloc(sizeof(double) * (size_t)w->n);
    if (ascending) {
        memcpy(w->sorted, t, sizeof(double) * (size_t)w->n);
        return;
    }
    w->order = kx_alloc(sizeof(int64_t) * (size_t)w->n);
    argsort_stable(t, w->n, w->order);
    for (int64_t i = 0; i < w->n; i++)
        w->sorted[i] = t[w->order[i]];
}

static void make_buckets(TransitWindow *w) {
    int64_t n = w->n;
    double stop = w->sorted[n - 1];
    w->start = w->sorted[0];
    w->width = stop > w->start ? (stop - w->start) / (double)n : 1.0;
    w->bucket = kx_alloc(sizeof(int64_t) * (size_t)(n + 2));
    int64_t i = 0;
    w->crowd = 0;
    for (int64_t k = 0; k < n + 2; k++) {
        double value = w->start + (double)k * w->width;
        while (i < n && w->sorted[i] < value)
            i++;
        w->bucket[k] = i;
        if (k)
            w->crowd = w->bucket[k] - w->bucket[k - 1] > w->crowd ? w->bucket[k] - w->bucket[k - 1]
                                                                  : w->crowd;
    }
}

TransitWindow transit_window(const double *t, int64_t n, double exposure, int factor) {
    kx_require(n > 0 && factor >= 1 && factor <= 16, "transit window needs cadences");
    TransitWindow w;
    memset(&w, 0, sizeof(w));
    w.n = n;
    w.factor = factor;
    w.ts = kx_alloc(sizeof(double) * (size_t)(n * factor));
    supersample(&w, t, exposure);
    sort_times(&w, t);
    make_buckets(&w);
    w.cache = ld_cache_new();
    w.runs = kx_alloc(sizeof(int64_t) * (size_t)n);
    w.ds = kx_alloc(sizeof(double) * (size_t)(n * factor));
    w.flux = kx_alloc(sizeof(double) * (size_t)(n * factor));
    return w;
}

static double phase_limit(const TransitParams *p) {
    double ratio = (1.0 + p->rp + MARGIN) / p->a;
    double angle = ratio >= 1.0 ? KM_PI / 2.0 : km_asin(ratio);
    return (angle + ANGLE_MARGIN) / (2.0 * KM_PI) + PHASE_MARGIN;
}

static int64_t slot(const TransitWindow *w, double time) {
    double s = floor((time - w->start) / w->width);
    if (!(s > 0.0))
        return 0;
    return s > (double)w->n ? w->n : (int64_t)s;
}

static int64_t dense_runs(TransitWindow *w, const TransitParams *p, double limit) {
    double wide = limit + RUN_MARGIN + w->spread / p->per;
    int64_t count = 0;
    for (int64_t i = 0; i < w->n; i++) {
        double q = (w->sorted[i] - p->t0) / p->per;
        double fraction = fabs(q - trunc(q));
        if (fraction < wide || fraction > 1.0 - wide)
            w->runs[count++] = i;
    }
    return count;
}

static int64_t window_runs(
    TransitWindow *w, const TransitParams *p, double limit, int64_t *orbits) {
    const double *t = w->sorted;
    double reach = (limit + RUN_MARGIN) * p->per + w->spread;
    double first = floor((t[0] - p->t0 - reach) / p->per);
    double last = ceil((t[w->n - 1] - p->t0 + reach) / p->per);
    *orbits = (int64_t)(last - first) + 1;
    if (last - first >= (double)w->n)
        return dense_runs(w, p, limit);
    int64_t count = 0, previous = 0;
    for (int64_t k = 0; k < *orbits; k++) {
        double centre = p->t0 + (first + (double)k) * p->per;
        int64_t lo = w->bucket[slot(w, centre - reach)];
        int64_t hi = w->bucket[slot(w, centre + reach) + 1];
        int64_t from = lo > previous ? lo : previous;
        previous = hi;
        for (int64_t i = from; i < hi; i++)
            w->runs[count++] = i;
    }
    return count;
}

static int64_t sample_of(const TransitWindow *w, int64_t run, int k) {
    int64_t cadence = w->order ? w->order[w->runs[run]] : w->runs[run];
    return cadence * w->factor + k;
}

static bool interpolated(
    const TransitWindow *w, const TransitParams *p, double limit, int64_t runs, int64_t orbits) {
    if (2.0 * limit > ROUTE_FRACTION)
        return w->n * w->factor >= INTERPOLATE_POINTS;
    int64_t samples = runs * w->factor;
    if (samples < INTERPOLATE_POINTS ||
        samples >= INTERPOLATE_POINTS + 2 * orbits * w->factor * (w->crowd + 2))
        return samples >= INTERPOLATE_POINTS;
    int64_t near = 0;
    for (int64_t r = 0; r < runs; r++)
        for (int k = 0; k < w->factor; k++) {
            double q = (w->ts[sample_of(w, r, k)] - p->t0) / p->per;
            double fraction = fabs(q - trunc(q));
            near += fraction < limit || fraction > 1.0 - limit;
        }
    return near >= INTERPOLATE_POINTS;
}

int64_t transit_window_sparse(TransitWindow *w, const TransitParams *params, double *lc) {
    double limit = phase_limit(params);
    int64_t orbits = 0;
    int64_t runs = window_runs(w, params, limit, &orbits);
    if (!runs)
        return 0;
    bool fast = interpolated(w, params, limit, runs, orbits);
    int f = w->factor;
    batman_separations_runs(params, w->ts, w->order, w->runs, runs, f, w->ds);
    if (fast)
        occulted_flux_fast(w->cache, w->ds, runs * f, params->rp, params->u, w->flux);
    else
        occulted_flux(w->ds, runs * f, params->rp, params->u, w->flux);
    for (int64_t r = 0; r < runs; r++) {
        int64_t cadence = w->order ? w->order[w->runs[r]] : w->runs[r];
        if (f == 1) {
            lc[cadence] = w->flux[r];
            continue;
        }
        double sum = 0.0;
        for (int k = 0; k < f; k++)
            sum += w->flux[r * f + k];
        lc[cadence] = sum / (double)f;
    }
    return runs;
}

void transit_window_curve(TransitWindow *w, const TransitParams *params, double *lc) {
    for (int64_t i = 0; i < w->n; i++)
        lc[i] = 1.0;
    transit_window_sparse(w, params, lc);
}
