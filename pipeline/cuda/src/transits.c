#include "transits.h"

#include "transit.h"

#include <math.h>
#include <string.h>

static const double NEAR = 1.5, SPAN = 0.1, FEATURE = 0.6;

static double fold_offset(double t, const Tce *c) {
    return pymod(t - c->t0 + c->period / 2.0, c->period) - c->period / 2.0;
}

static void surroundings(Transits *out, const double *t, const double *ses, int64_t n,
    double centre, double own, const Tce *clock, double exposure) {
    double tdur = clock->tdur, span = SPAN * clock->period;
    int64_t covered = search_right(t, n, centre + tdur) - search_left(t, n, centre - tdur);
    double rival = 0.0, nearest = span;
    int64_t hi = search_right(t, n, centre + span);
    for (int64_t i = search_left(t, n, centre - span); i < hi; i++) {
        double gap = fabs(t[i] - centre), size = fabs(ses[i]);
        if (gap <= NEAR * tdur || !isfinite(size))
            continue;
        rival = fmax(rival, size);
        if (size > FEATURE * fabs(own))
            nearest = fmin(nearest, gap);
    }
    out->coverage[out->n] = (double)covered / fmax(2.0 * tdur / exposure, 1.0);
    out->rival[out->n] = rival;
    out->chases[out->n] = span > NEAR * tdur ? nearest / span : 1.0;
}

Transits transits_measure(
    WhitenContext *context, Vec time, Vec flux, const bool *keep, const Tce *clock) {
    int64_t n = time.n, m = 0;
    bool *mask = kx_alloc((size_t)n + 1), active[2] = {true, true};
    memcpy(mask, keep, (size_t)n);
    context->tdurs = vec_fill(1, clock->tdur);
    Whitened w;
    kx_require(whiten(context, time, flux, mask, active, &w),
        "No segment whitens: every one is degenerate");
    double *t = kx_alloc(sizeof(double) * (size_t)(w.n + 1));
    double *ses = kx_alloc(sizeof(double) * (size_t)(w.n + 1));
    for (int64_t i = 0; i < n; i++)
        if (mask[i])
            t[m++] = time.v[i];
    kx_require(m == w.n && m > 0, "whitened cadence count mismatch");
    for (int64_t i = 0; i < m; i++)
        ses[i] = w.den[i] > 0 ? w.num[i] / sqrt(w.den[i]) : NAN;
    double half = 0.5 * context->exposure, p = clock->period;
    int64_t first = (int64_t)ceil((t[0] - half - clock->t0) / p);
    int64_t last = (int64_t)floor((t[m - 1] + half - clock->t0) / p);
    size_t size = sizeof(double) * (size_t)(last >= first ? last - first + 2 : 1);
    Transits out = {0, kx_alloc(size), kx_alloc(size), kx_alloc(size), kx_alloc(size),
        kx_alloc(size), kx_alloc(size)};
    for (int64_t k = first; k <= last; k++) {
        double centre = clock->t0 + (double)k * p;
        int64_t i = search_left(t, m, centre - half);
        if (i >= m || !(t[i] < centre + half) || !(w.den[i] > 0))
            continue;
        out.centre[out.n] = centre;
        out.num[out.n] = w.num[i];
        out.den[out.n] = w.den[i];
        surroundings(&out, t, ses, m, centre, ses[i], clock, context->exposure);
        out.n++;
    }
    return out;
}

static void mask_earlier(const Json *earlier, Vec time, bool *keep) {
    for (int64_t e = 0; earlier && e < earlier->count; e++) {
        const Json *row = json_at(earlier, e);
        Tce c = {
            0.0, json_at(row, 0)->number, 0.0, json_at(row, 1)->number, json_at(row, 2)->number};
        for (int64_t i = 0; i < time.n; i++)
            keep[i] = keep[i] && fabs(fold_offset(time.v[i], &c)) > c.tdur;
    }
}

static void emit_array(JsonOut *out, const char *key, const double *x, int64_t n) {
    jo_key(out, key);
    jo_doubles(out, x, n);
}

static void emit_one(JsonOut *out, WhitenContext *context, Vec time, Vec flux, const Json *signal) {
    Tce clock = {0.0, json_number(signal, "period"), 0.0, json_number(signal, "t0"),
        json_number(signal, "tdur")};
    bool *keep = kx_alloc((size_t)time.n + 1);
    memset(keep, 1, (size_t)time.n);
    mask_earlier(json_get(signal, "earlier"), time, keep);
    Transits x = transits_measure(context, time, flux, keep, &clock);
    jo_begin_object(out);
    jo_field_string(out, "signal_id", json_string(signal, "signal_id"));
    emit_array(out, "centre", x.centre, x.n);
    emit_array(out, "num", x.num, x.n);
    emit_array(out, "den", x.den, x.n);
    emit_array(out, "coverage", x.coverage, x.n);
    emit_array(out, "rival", x.rival, x.n);
    emit_array(out, "chases", x.chases, x.n);
    jo_end_object(out);
}

void transits_emit(JsonOut *out, const Lightcurve *lc, const Json *signals) {
    kx_require(signals->kind == JSON_ARRAY, "\"transits\" must list signals");
    Vec time = vec_take(lc->time, lc->mask), flux = vec_take(lc->flux, lc->mask);
    WhitenContext context = {
        lc->exposure_days, {0, 0, 0, 0}, vec_new(1), NULL, NULL, NULL, NULL, NULL};
    limb_darkening_nearest(lc->stellar.teff, lc->stellar.logg, context.u);
    jo_key(out, "transits");
    jo_begin_array(out);
    for (int64_t k = 0; k < signals->count; k++) {
        context.templates = NULL;
        context.segments = NULL;
        emit_one(out, &context, time, flux, json_at(signals, k));
    }
    jo_end_array(out);
}
