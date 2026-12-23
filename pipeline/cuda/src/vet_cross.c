#include "vet.h"

#include "grid.h"
#include "source.h"
#include "transit.h"
#include "whiten.h"

#include <math.h>
#include <string.h>

/* numpy's sum of a contiguous float64 array. */
static double pairwise_sum(const double *a, int64_t n) {
    if (n < 8) {
        double res = 0.0;
        for (int64_t i = 0; i < n; i++)
            res += a[i];
        return res;
    }
    if (n <= 128) {
        double r[8];
        for (int j = 0; j < 8; j++)
            r[j] = a[j];
        int64_t i = 8;
        for (; i < n - (n % 8); i += 8)
            for (int j = 0; j < 8; j++)
                r[j] += a[i + j];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++)
            res += a[i];
        return res;
    }
    int64_t n2 = n / 2;
    n2 -= n2 % 8;
    return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
}

static int64_t nearest_row(Vec tdurs, double tdur) {
    int64_t best = 0;
    for (int64_t j = 1; j < tdurs.n; j++)
        if (fabs(tdurs.v[j] - tdur) < fabs(tdurs.v[best] - tdur))
            best = j;
    return best;
}

/* The whitened (num, den) of `row` at each transit of (period, epoch), as vetter.cross_lane. */
static CrossLane fold_events(const double *t, int64_t n, const Whitened *w, int64_t row,
    double period, double epoch, double texp) {
    int64_t first = (int64_t)ceil((-0.5 * texp - epoch) / period);
    int64_t last = (int64_t)floor((t[n - 1] + 0.5 * texp - epoch) / period);
    int64_t size = last >= first ? last - first + 1 : 0, count = 0, j = 0;
    double *nums = kx_alloc(sizeof(double) * (size_t)(size + 1));
    double *dens = kx_alloc(sizeof(double) * (size_t)(size + 1));
    for (int64_t k = first; k <= last; k++) {
        double c = epoch + (double)k * period;
        while (j < n && t[j] < c - 0.5 * texp)
            j++;
        double den = j < n ? w->den[row * n + j] : 0.0;
        if (j < n && t[j] < c + 0.5 * texp && den > 0) {
            nums[count] = w->num[row * n + j];
            dens[count++] = den;
        }
    }
    double total = pairwise_sum(dens, count);
    CrossLane out = {NAN, count};
    if (count && total > 0)
        out.mes = pairwise_sum(nums, count) / sqrt(total);
    return out;
}

CrossLane *cross_lane_measure_lc(const Lightcurve *lc, const char *other_source_id,
    const char *source_id, const Detection *d, double min_transits) {
    CrossLane *out = kx_alloc(sizeof(CrossLane) * (size_t)(d->count + 1));
    for (int64_t k = 0; k < d->count; k++)
        out[k] = (CrossLane){NAN, 0};
    if (d->count == 0)
        return out;
    kx_require(strcmp(other_source_id, source_id) == 0, "The other lane's source differs");
    Vec time = vec_take(lc->time, lc->mask), flux = vec_take(lc->flux, lc->mask);
    Vec tdurs = template_bank(time, lc->exposure_days, lc->stellar.density, min_transits);
    if (tdurs.n == 0)
        return out;
    int64_t *rows = kx_alloc(sizeof(int64_t) * (size_t)d->count);
    bool *active = kx_zalloc((size_t)tdurs.n);
    for (int64_t k = 0; k < d->count; k++) {
        rows[k] = nearest_row(tdurs, d->candidates[k].tdur);
        active[rows[k]] = true;
    }
    double u[4];
    limb_darkening_nearest(lc->stellar.teff, lc->stellar.logg, u);
    WhitenContext context = {
        lc->exposure_days, {u[0], u[1], u[2], u[3]}, tdurs, NULL, NULL, NULL, NULL, NULL};
    bool *mask = kx_alloc((size_t)time.n);
    memset(mask, 1, (size_t)time.n);
    Whitened w;
    if (!whiten(&context, time, flux, mask, active, &w))
        return out;
    double *t = kx_alloc(sizeof(double) * (size_t)(time.n + 1));
    int64_t n = 0;
    for (int64_t i = 0; i < time.n; i++)
        if (mask[i])
            t[n++] = time.v[i];
    kx_require(n == w.n && n > 0, "whitened cadence count mismatch");
    double origin = t[0];
    for (int64_t i = 0; i < n; i++)
        t[i] -= origin;
    for (int64_t k = 0; k < d->count; k++) {
        const Tce *c = &d->candidates[k];
        out[k] = fold_events(t, n, &w, rows[k], c->period, c->t0 - origin, lc->exposure_days);
    }
    return out;
}

CrossLane *cross_lane_measure(
    const char *directory, const char *source_id, const Detection *d, double min_transits) {
    if (d->count == 0) {
        CrossLane *out = kx_alloc(sizeof(CrossLane));
        out[0] = (CrossLane){NAN, 0};
        return out;
    }
    Lightcurve lc;
    Identity identity;
    load_packet(&lc, &identity, directory);
    return cross_lane_measure_lc(&lc, identity.source_id, source_id, d, min_transits);
}
