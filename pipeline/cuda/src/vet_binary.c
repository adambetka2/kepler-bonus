#include "kmath.h"
#include "vet.h"

#include <math.h>
#include <string.h>

static const double NEAR_PRIMARY = 2.0;
static const double SAME_RATIOS[5] = {1.0, 2.0, 3.0, 1.0 / 2.0, 1.0 / 3.0};
static const double SAME_TOLERANCE = 5e-4;
static const double HALF_PHASE_DURATIONS = 2.0;
static const double HALF_DEPTH_MES = 3.0;
static const double OWN_TRANSIT_SIGMA = 3.0;
static const double ELLIPSOIDAL_COEFFICIENT = 1.37;
static const double TRANSFER_DAYS[7] = {0.25, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
static const double TRANSFER_VALUE[7] = {1.0, 0.996, 0.986, 0.971, 0.927, 0.484, 0.005};
static const double MAX_MODULATION_DAYS = 3.0;
static const double MIN_TRANSIT_COVERAGE = 0.5;
enum { OWN_TRANSIT_MAX_K = 4, MIN_BASELINE = 3, FIT_TERMS = 5, MIN_CLEAR = 100 };

typedef struct {
    int64_t count;
    int64_t *number;
    double *depth;
} Depths;

typedef struct {
    const Vetter *v;
    const bool *use;
    double period;
    double epoch;
    double width;
} Events;

static bool same_signal(double p, double period) {
    for (int k = 0; k < 5; k++)
        if (fabs(p / (period * SAME_RATIOS[k]) - 1.0) < SAME_TOLERANCE)
            return true;
    return false;
}

static bool *other_signals_masked(const Vetter *v, int64_t index) {
    int64_t n = v->time.n;
    bool *keep = kx_alloc((size_t)n + 1);
    memset(keep, 1, (size_t)n + 1);
    double period = v->tces[index].period;
    for (int64_t k = 0; k < v->count; k++) {
        const Tce *t = &v->tces[k];
        if (k == index || same_signal(t->period, period))
            continue;
        for (int64_t i = 0; i < n; i++)
            keep[i] = keep[i] && fabs(phase_offset(v->time.v[i], t->period, t->t0)) > t->tdur;
    }
    return keep;
}

static Depths transit_depths(const Events *e, double epoch) {
    const Vetter *v = e->v;
    int64_t n = v->time.n, low = INT64_MAX, high = INT64_MIN;
    int64_t *number = kx_alloc(sizeof(int64_t) * (size_t)(n + 1));
    for (int64_t i = 0; i < n; i++) {
        number[i] = (int64_t)rint((v->time.v[i] - epoch) / e->period);
        low = number[i] < low ? number[i] : low;
        high = number[i] > high ? number[i] : high;
    }
    int64_t size = n ? high - low + 1 : 1;
    double *n_in = kx_zalloc(sizeof(double) * (size_t)size);
    double *s_in = kx_zalloc(sizeof(double) * (size_t)size);
    double *n_out = kx_zalloc(sizeof(double) * (size_t)size);
    double *s_out = kx_zalloc(sizeof(double) * (size_t)size);
    bool any_inside = false;
    for (int64_t i = 0; i < n; i++) {
        double offset = fabs(phase_offset(v->time.v[i], e->period, epoch));
        if (!e->use[i] || !(offset < 2.5 * e->width))
            continue;
        int64_t bin = number[i] - low;
        if (offset < e->width / 2) {
            n_in[bin] += 1.0;
            s_in[bin] += v->flux.v[i];
            any_inside = true;
        } else if (offset >= e->width) {
            n_out[bin] += 1.0;
            s_out[bin] += v->flux.v[i];
        }
    }
    Depths d = {
        0, kx_alloc(sizeof(int64_t) * (size_t)size), kx_alloc(sizeof(double) * (size_t)size)};
    double needed = MIN_TRANSIT_COVERAGE * e->width / v->exposure;
    for (int64_t b = 0; any_inside && b < size; b++) {
        if (!(n_in[b] >= needed && n_out[b] > 0))
            continue;
        d.number[d.count] = b + low;
        d.depth[d.count++] = s_out[b] / n_out[b] - s_in[b] / n_in[b];
    }
    return d;
}

static double sample_std(const double *x, int64_t n) { return sqrt(vec_var_of(x, n, 1)); }

static void event_halves(
    const Events *e, const Depths *d, double at, double scatter, Metrics *out) {
    double middle = 0.5 * (e->v->span[0] + e->v->span[1]);
    double *halves[2] = {
        kx_alloc(sizeof(double) * (size_t)d->count), kx_alloc(sizeof(double) * (size_t)d->count)};
    int64_t counts[2] = {0, 0};
    for (int64_t k = 0; k < d->count; k++) {
        int side = at + (double)d->number[k] * e->period < middle ? 0 : 1;
        halves[side][counts[side]++] = d->depth[k];
    }
    if (!counts[0] || !counts[1])
        return;
    double best = INFINITY;
    for (int side = 0; side < 2; side++) {
        double sigma =
            vec_mean_of(halves[side], counts[side]) / (scatter / sqrt((double)counts[side]));
        best = side == 0 ? sigma : fmin(best, sigma);
    }
    metric_number(out, "binary_secondary_halves_sigma", best);
}

static bool near_simple_fraction(double phase, double tolerance) {
    for (int k = 2; k <= OWN_TRANSIT_MAX_K; k++)
        for (int j = 1; j < k; j++)
            if (fabs(pymod(phase - (double)j / (double)k + 0.5, 1.0) - 0.5) < tolerance)
                return true;
    return false;
}

static bool own_transit(const Events *e, double phase, double mean, double error) {
    if (!near_simple_fraction(phase, HALF_PHASE_DURATIONS * e->width / e->period))
        return false;
    Depths primary = transit_depths(e, e->epoch);
    if (primary.count < 2)
        return false;
    double p_error = sample_std(primary.depth, primary.count) / sqrt((double)primary.count);
    return fabs(mean - vec_mean_of(primary.depth, primary.count)) <
        OWN_TRANSIT_SIGMA * km_hypot(error, p_error);
}

static void secondary_events(const Events *e, double phase, Metrics *out) {
    metric_number(out, "binary_secondary_event_sigma", NAN);
    metric_number(out, "binary_secondary_halves_sigma", NAN);
    metric_bool(out, "binary_secondary_is_own_transit", false);
    double at = e->epoch + phase * e->period;
    Depths d = transit_depths(e, at);
    double scatter = d.count >= 2 ? sample_std(d.depth, d.count) : 0.0;
    if (!(scatter > 0))
        return;
    double mean = vec_mean_of(d.depth, d.count), error = scatter / sqrt((double)d.count);
    metric_number(out, "binary_secondary_event_sigma", mean / error);
    event_halves(e, &d, at, scatter, out);
    metric_bool(out, "binary_secondary_is_own_transit", own_transit(e, phase, mean, error));
}

static void odd_even_events(const Events *e, Metrics *out) {
    Depths d = transit_depths(e, e->epoch);
    double *odd = kx_alloc(sizeof(double) * (size_t)(d.count + 1));
    double *even = kx_alloc(sizeof(double) * (size_t)(d.count + 1));
    int64_t n_odd = 0, n_even = 0;
    for (int64_t k = 0; k < d.count; k++) {
        if (((d.number[k] % 2) + 2) % 2 == 1)
            odd[n_odd++] = d.depth[k];
        else
            even[n_even++] = d.depth[k];
    }
    metric_integer(out, "binary_odd_transits", n_odd);
    metric_integer(out, "binary_even_transits", n_even);
    if (n_odd < 3 || n_even < 3) {
        metric_number(out, "binary_odd_even_sigma", NAN);
        return;
    }
    double error = sqrt(
        vec_var_of(odd, n_odd, 1) / (double)n_odd + vec_var_of(even, n_even, 1) / (double)n_even);
    double difference = fabs(vec_mean_of(odd, n_odd) - vec_mean_of(even, n_even));
    metric_number(out, "binary_odd_even_sigma", error > 0 ? difference / error : NAN);
}

static double transfer(double days) {
    double x = km_log(days), xp[7];
    for (int k = 0; k < 7; k++)
        xp[k] = km_log(TRANSFER_DAYS[k]);
    if (x < xp[0])
        return TRANSFER_VALUE[0];
    if (x >= xp[6])
        return TRANSFER_VALUE[6];
    int k = 0;
    while (xp[k + 1] <= x)
        k++;
    if (xp[k] == x)
        return TRANSFER_VALUE[k];
    double slope = (TRANSFER_VALUE[k + 1] - TRANSFER_VALUE[k]) / (xp[k + 1] - xp[k]);
    return slope * (x - xp[k]) + TRANSFER_VALUE[k];
}

typedef struct {
    double amplitude;
    double scale;
} Harmonic;

static void householder(double *a, int64_t n, double *y, double *r) {
    for (int c = 0; c < FIT_TERMS; c++) {
        double head = a[c * FIT_TERMS + c], tail = 0.0;
        for (int64_t i = c + 1; i < n; i++)
            tail += a[i * FIT_TERMS + c] * a[i * FIT_TERMS + c];
        double norm = sqrt(head * head + tail);
        double alpha = head > 0 ? -norm : norm;
        double v0 = head - alpha;
        double vnorm = v0 * v0 + tail;
        kx_require(vnorm > 0, "Singular matrix");
        a[c * FIT_TERMS + c] = v0;
        for (int k = c + 1; k <= FIT_TERMS; k++) {
            double dot = 0.0;
            for (int64_t i = c; i < n; i++)
                dot += a[i * FIT_TERMS + c] * (k < FIT_TERMS ? a[i * FIT_TERMS + k] : y[i]);
            double f = 2.0 * dot / vnorm;
            for (int64_t i = c; i < n; i++) {
                double *cell = k < FIT_TERMS ? &a[i * FIT_TERMS + k] : &y[i];
                *cell -= f * a[i * FIT_TERMS + c];
            }
        }
        r[c * FIT_TERMS + c] = alpha;
        for (int k = c + 1; k < FIT_TERMS; k++)
            r[c * FIT_TERMS + k] = a[c * FIT_TERMS + k];
    }
}

static Harmonic harmonic_fit(const double *phase, const double *flux, int64_t n) {
    double *design = kx_alloc(sizeof(double) * (size_t)(n * FIT_TERMS));
    double *a = kx_alloc(sizeof(double) * (size_t)(n * FIT_TERMS));
    double *y = kx_alloc(sizeof(double) * (size_t)n);
    for (int64_t i = 0; i < n; i++) {
        double x = 2 * KM_PI * phase[i];
        double row[FIT_TERMS] = {1.0, km_cos(x), km_sin(x), km_cos(2 * x), km_sin(2 * x)};
        memcpy(design + i * FIT_TERMS, row, sizeof(row));
        y[i] = flux[i];
    }
    memcpy(a, design, sizeof(double) * (size_t)(n * FIT_TERMS));
    double r[FIT_TERMS * FIT_TERMS] = {0}, coef[FIT_TERMS];
    householder(a, n, y, r);
    for (int c = FIT_TERMS - 1; c >= 0; c--) {
        double s = y[c];
        for (int k = c + 1; k < FIT_TERMS; k++)
            s -= r[c * FIT_TERMS + k] * coef[k];
        coef[c] = s / r[c * FIT_TERMS + c];
    }
    double *residual = kx_alloc(sizeof(double) * (size_t)n);
    for (int64_t i = 0; i < n; i++) {
        double model = 0.0;
        for (int c = 0; c < FIT_TERMS; c++)
            model += design[i * FIT_TERMS + c] * coef[c];
        residual[i] = flux[i] - model;
    }
    double r33 = r[3 * FIT_TERMS + 3], r34 = r[3 * FIT_TERMS + 4], r44 = r[4 * FIT_TERMS + 4];
    double inv33 = 1.0 / (r33 * r33) + (r34 * r34) / (r33 * r33 * r44 * r44);
    double scale = sqrt(vec_var_of(residual, n, 0)) * sqrt(inv33);
    return (Harmonic){-coef[3], scale};
}

static Harmonic fit_selected(const double *phase, const Vec *flux, const bool *clear,
    const Vec *time, int side, double middle) {
    int64_t n = flux->n, m = 0;
    double *p = kx_alloc(sizeof(double) * (size_t)n), *f = kx_alloc(sizeof(double) * (size_t)n);
    for (int64_t i = 0; i < n; i++) {
        bool chosen =
            clear[i] && (side < 0 || (side == 0 ? time->v[i] < middle : time->v[i] >= middle));
        if (!chosen)
            continue;
        p[m] = phase[i];
        f[m++] = flux->v[i];
    }
    return harmonic_fit(p, f, m);
}

static bool clear_of_eclipses(double phase, double clear, double secondary) {
    double eclipses[3] = {0.0, 0.5, pymod(secondary, 1.0)};
    for (int k = 0; k < 3; k++)
        if (!(fabs(pymod(phase - eclipses[k] + 0.5, 1.0) - 0.5) > clear))
            return false;
    return true;
}

static void ellipsoidal(const Events *e, double secondary, double a_rs, Metrics *out) {
    const Vetter *v = e->v;
    int64_t n = v->time.n, count = 0;
    if (e->period / 2 > MAX_MODULATION_DAYS) {
        metric_number(out, "binary_ellipsoidal_mass_ratio", NAN);
        return;
    }
    double *phase = kx_alloc(sizeof(double) * (size_t)(n + 1));
    bool *clear = kx_alloc((size_t)n + 1);
    double *times = kx_alloc(sizeof(double) * (size_t)(n + 1));
    for (int64_t i = 0; i < n; i++) {
        phase[i] = pymod((v->time.v[i] - e->epoch) / e->period, 1.0);
        clear[i] = e->use[i] && clear_of_eclipses(phase[i], e->width / e->period, secondary);
        if (clear[i])
            times[count++] = v->time.v[i];
    }
    if (count < MIN_CLEAR) {
        metric_number(out, "binary_ellipsoidal_mass_ratio", NAN);
        return;
    }
    Harmonic all = fit_selected(phase, &v->flux, clear, &v->time, -1, 0.0);
    double middle = median_of(times, count);
    Harmonic halves[2] = {fit_selected(phase, &v->flux, clear, &v->time, 0, middle),
        fit_selected(phase, &v->flux, clear, &v->time, 1, middle)};
    bool agree = halves[0].amplitude > 3 * halves[0].scale &&
        halves[1].amplitude > 3 * halves[1].scale &&
        fabs(halves[0].amplitude - halves[1].amplitude) <
            3 * km_hypot(halves[0].scale, halves[1].scale);
    double corrected = all.amplitude / transfer(e->period / 2);
    metric_number(out, "binary_ellipsoidal_amplitude_ppm", corrected * 1e6);
    metric_number(out, "binary_ellipsoidal_sigma", all.scale > 0 ? all.amplitude / all.scale : NAN);
    metric_bool(out, "binary_ellipsoidal_halves_agree", agree);
    metric_number(out, "binary_ellipsoidal_mass_ratio",
        isfinite(a_rs) ? corrected / (ELLIPSOIDAL_COEFFICIENT * km_pow(a_rs, -3.0)) : NAN);
}

static double nan_extreme(const double *x, int64_t n, double sign, int64_t *where) {
    double best = NAN;
    *where = -1;
    for (int64_t i = 0; i < n; i++) {
        if (isnan(x[i]) || (*where >= 0 && !(sign * x[i] > sign * best)))
            continue;
        best = x[i];
        *where = i;
    }
    return best;
}

typedef struct {
    double secondary;
    double where;
    double next_dip;
    double brightening;
    double noise;
} Secondary;

static bool secondary_of(const Vetter *v, int64_t index, const bool *others, Secondary *s) {
    const Tce *t = &v->tces[index];
    Folded f = fold_mes(v, others, t, true);
    double *phase = kx_alloc(sizeof(double) * (size_t)f.bins);
    double near = NEAR_PRIMARY * t->tdur / t->period;
    for (int64_t b = 0; b < f.bins; b++) {
        phase[b] = pymod(f.edges[b] / t->period - 0.25 + 0.5, 1.0) - 0.5;
        if (f.mes[b] == 0.0 || fabs(phase[b]) < near)
            f.mes[b] = NAN;
    }
    int64_t top = -1, low = -1, dip = -1;
    s->secondary = nan_extreme(f.mes, f.bins, 1.0, &top);
    if (top < 0)
        return false;
    s->where = phase[top];
    s->noise = scaled_mad(f.mes, f.bins);
    double *elsewhere = kx_alloc(sizeof(double) * (size_t)f.bins);
    int64_t m = 0;
    for (int64_t b = 0; b < f.bins; b++)
        if (fabs(pymod(phase[b] - s->where + 0.5, 1.0) - 0.5) >= near)
            elsewhere[m++] = f.mes[b];
    s->next_dip = nan_extreme(elsewhere, m, 1.0, &dip);
    s->brightening = -nan_extreme(f.mes, f.bins, -1.0, &low);
    return true;
}

static void secondary_metrics_of(
    const Vetter *v, int64_t index, const Secondary *s, double a_rs, Metrics *out) {
    const Tce *t = &v->tces[index];
    double primary = metric_value(out, "max_mes");
    bool half = fabs(fabs(s->where) - 0.5) < HALF_PHASE_DURATIONS * t->tdur / t->period &&
        fabs(s->secondary - primary) < HALF_DEPTH_MES;
    bool albedo_known = primary > 0 && isfinite(a_rs);
    metric_number(out, "binary_secondary_mes", s->secondary);
    metric_number(out, "binary_secondary_phase", s->where);
    metric_number(out, "binary_secondary_noise", s->noise);
    metric_number(out, "binary_next_dip_mes", s->next_dip);
    metric_number(out, "binary_brightening_mes", s->brightening);
    metric_bool(out, "binary_secondary_is_half_period", half);
    metric_number(out, "binary_occultation_albedo",
        albedo_known ? s->secondary / primary * (a_rs * a_rs) : NAN);
}

void binary_evidence(const Vetter *v, int64_t index, const bool *previous, Metrics *out) {
    (void)previous;
    const Tce *t = &v->tces[index];
    bool *others = other_signals_masked(v, index);
    Secondary s;
    if (!secondary_of(v, index, others, &s)) {
        metric_number(out, "binary_secondary_mes", NAN);
        return;
    }
    double a_rs = 4.2066 * km_pow(t->period, 2.0 / 3.0) * km_pow(v->density, 1.0 / 3.0);
    secondary_metrics_of(v, index, &s, a_rs, out);
    bool *use = kx_alloc((size_t)v->time.n + 1);
    for (int64_t i = 0; i < v->time.n; i++)
        use[i] = others[i] && isfinite(v->flux.v[i]);
    Events e = {v, use, t->period, t->t0, t->tdur};
    secondary_events(&e, s.where, out);
    odd_even_events(&e, out);
    ellipsoidal(&e, s.where, a_rs, out);
}

typedef struct {
    double *epoch;
    double *depth;
    double *error;
    int64_t count;
} BoxRows;

static double box_inner(const Vetter *v, const Tce *t) {
    double inner = (t->tdur - v->exposure) / 2.0;
    if (inner <= 0)
        return t->tdur / 4.0;
    for (int64_t i = 0; i < v->time.n; i++) {
        double epoch = rint((v->time.v[i] - t->t0) / t->period);
        if (fabs(v->time.v[i] - (t->t0 + epoch * t->period)) <= inner)
            return inner;
    }
    return t->tdur / 4.0;
}

typedef struct {
    double epoch;
    double wa, fa, na, wb, fb, nb;
} BoxSum;

static int64_t box_slot(BoxSum *sums, int64_t *count, double epoch) {
    int64_t lo = 0, hi = *count;
    while (lo < hi) {
        int64_t mid = (lo + hi) / 2;
        if (sums[mid].epoch < epoch)
            lo = mid + 1;
        else
            hi = mid;
    }
    if (lo < *count && sums[lo].epoch == epoch)
        return lo;
    memmove(sums + lo + 1, sums + lo, sizeof(BoxSum) * (size_t)(*count - lo));
    sums[lo] = (BoxSum){epoch, 0, 0, 0, 0, 0, 0};
    (*count)++;
    return lo;
}

static BoxRows box_depths(const Vetter *v, const Tce *t) {
    int64_t n = v->time.n, count = 0;
    double inner = box_inner(v, t);
    BoxSum *sums = kx_alloc(sizeof(BoxSum) * (size_t)(n + 1));
    for (int64_t i = 0; i < n; i++) {
        double epoch = rint((v->time.v[i] - t->t0) / t->period);
        double local = fabs(v->time.v[i] - (t->t0 + epoch * t->period));
        bool inside = local <= inner, around = local >= t->tdur && local <= 3.0 * t->tdur;
        if (!inside && !around)
            continue;
        BoxSum *s = &sums[box_slot(sums, &count, epoch)];
        double weight = 1.0 / (v->error.v[i] * v->error.v[i]);
        s->wa += inside ? weight : 0.0;
        s->fa += inside ? weight * v->flux.v[i] : 0.0;
        s->na += inside;
        s->wb += around ? weight : 0.0;
        s->fb += around ? weight * v->flux.v[i] : 0.0;
        s->nb += around;
    }
    BoxRows rows = {kx_alloc(sizeof(double) * (size_t)(count + 1)),
        kx_alloc(sizeof(double) * (size_t)(count + 1)),
        kx_alloc(sizeof(double) * (size_t)(count + 1)), 0};
    for (int64_t k = 0; k < count; k++) {
        const BoxSum *s = &sums[k];
        if (!(s->na > 0 && s->nb >= MIN_BASELINE))
            continue;
        rows.epoch[rows.count] = s->epoch;
        rows.depth[rows.count] = s->fb / s->wb - s->fa / s->wa;
        rows.error[rows.count++] = sqrt(1.0 / s->wa + 1.0 / s->wb);
    }
    return rows;
}

static void parity_depth(
    const double *depth, const double *error, int64_t n, double *mean, double *err) {
    double wsum = 0.0, dot = 0.0;
    double *w = kx_alloc(sizeof(double) * (size_t)n);
    for (int64_t k = 0; k < n; k++) {
        w[k] = 1.0 / (error[k] * error[k]);
        dot += w[k] * depth[k];
    }
    wsum = vec_sum((Vec){w, n});
    *mean = dot / wsum;
    *err = 1.0 / sqrt(wsum);
    if (n < 2)
        return;
    double spread = 0.0;
    for (int64_t k = 0; k < n; k++)
        spread += w[k] * ((depth[k] - *mean) * (depth[k] - *mean));
    *err *= sqrt(fmax(1.0, spread / (double)(n - 1)));
}

static void split_parity(
    const BoxRows *rows, int parity, double *depth, double *error, int64_t *n) {
    *n = 0;
    for (int64_t k = 0; k < rows->count; k++) {
        if (pymod(rows->epoch[k], 2.0) != (double)parity)
            continue;
        depth[*n] = rows->depth[k];
        error[(*n)++] = rows->error[k];
    }
}

void odd_even_box(const Vetter *v, int64_t index, const bool *previous, Metrics *out) {
    (void)previous;
    const Tce *t = &v->refined[index];
    const char *keys[5] = {"odd_even_box_stat", "odd_box_depth", "even_box_depth",
        "odd_box_depth_err", "even_box_depth_err"};
    for (int k = 0; k < 5; k++)
        metric_number(out, keys[k], NAN);
    metric_number(out, "odd_box_transits", NAN);
    metric_number(out, "even_box_transits", NAN);
    if (!(t->period > 0 && t->tdur > 0 && isfinite(t->period) && isfinite(t->t0) &&
            isfinite(t->tdur)))
        return;
    BoxRows rows = box_depths(v, t);
    double *depth[2], *error[2];
    int64_t n[2];
    for (int p = 0; p < 2; p++) {
        depth[p] = kx_alloc(sizeof(double) * (size_t)(rows.count + 1));
        error[p] = kx_alloc(sizeof(double) * (size_t)(rows.count + 1));
        split_parity(&rows, 1 - p, depth[p], error[p], &n[p]);
    }
    metric_integer(out, "odd_box_transits", n[0]);
    metric_integer(out, "even_box_transits", n[1]);
    if (!n[0] || !n[1])
        return;
    double mean[2], err[2];
    for (int p = 0; p < 2; p++)
        parity_depth(depth[p], error[p], n[p], &mean[p], &err[p]);
    metric_number(out, "odd_even_box_stat", fabs(mean[0] - mean[1]) / km_hypot(err[0], err[1]));
    metric_number(out, "odd_box_depth", mean[0]);
    metric_number(out, "even_box_depth", mean[1]);
    metric_number(out, "odd_box_depth_err", err[0]);
    metric_number(out, "even_box_depth_err", err[1]);
}
