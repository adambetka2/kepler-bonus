#include "fft.h"
#include "gpu.h"
#include "parallel.h"
#include "transit.h"
#include "vet.h"
#include "whiten.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static const double TEMPLATE_CADENCE = 0.020417;
static const double TEMPLATE_LIMB[4] = {0.4012, 0.5318, -0.2411, 0.0194};
static const double TEMPLATE_DEPTH = 100.0;
static const double TEMPLATE_IMPACT = 0.2;
static const double WINDOW_WIDTH = 7.0;
enum { CHANNELS = 16 };

typedef struct {
    double period;
    double width;
    double epoch;
    double cadence;
} Clock;

typedef struct {
    int64_t levels;
    int64_t count;
    double *num;
    double *den;
} Channels;

typedef struct {
    const FftPlan *plan;
    int64_t n;
    double *re, *im, *kernel_re, *kernel_im, *wave;
} Convolver;

typedef struct {
    const FftPlan *plan;
    const Matrix *rows;
    Clock clock;
    const int64_t *need;
    int64_t n;
    Channels *out;
} LevelJob;

static Vec numpy_arange(double start, double stop, double step) {
    double span = ceil((stop - start) / step);
    int64_t count = span > 0 ? (int64_t)span : 0;
    Vec x = vec_new(count);
    double delta = (start + step) - start;
    for (int64_t i = 0; i < count; i++)
        x.v[i] = i == 1 ? start + step : start + (double)i * delta;
    return x;
}

static Vec filled_times(Vec time, double cadence) {
    int64_t n = time.n;
    double span = time.v[n - 1] - time.v[0];
    Vec out = vec_new(2 * n + (int64_t)(span / cadence) + 16);
    int64_t m = 0;
    for (int64_t j = 0; j < n; j++) {
        out.v[m++] = time.v[j];
        if (j + 1 == n || !(time.v[j + 1] - time.v[j] > 1.1 * cadence))
            continue;
        Vec added = numpy_arange(time.v[j] + cadence, time.v[j + 1] - cadence / 2, cadence);
        memcpy(out.v + m, added.v, sizeof(double) * (size_t)added.n);
        m += added.n;
    }
    out.n = m;
    return out;
}

static Vec padded_time(Vec time, double cadence, int64_t size) {
    Vec x = filled_times(time, cadence);
    kx_require(x.n <= size, "padded time longer than its flux");
    int64_t right = (size - x.n) / 2, left = size - x.n - right;
    Vec out = vec_new(size);
    for (int64_t k = 0; k < left; k++)
        out.v[k] = x.v[0] - (double)(left - k) * cadence;
    memcpy(out.v + left, x.v, sizeof(double) * (size_t)x.n);
    for (int64_t k = 0; k < right; k++)
        out.v[left + x.n + k] = x.v[x.n - 1] + (double)(k + 1) * cadence;
    return out;
}

static int64_t template_minimum(double width) {
    int64_t steps = numpy_arange(TEMPLATE_CADENCE, width, TEMPLATE_CADENCE).n;
    return 2 * steps + 1 > 4 ? 2 * steps + 1 : 4;
}

static double interp_at(double x, const double *xp, const double *fp, int64_t m, int64_t *j) {
    if (x < xp[0])
        return fp[0];
    if (x > xp[m - 1])
        return fp[m - 1];
    while (*j + 1 < m && xp[*j + 1] <= x)
        (*j)++;
    if (*j == m - 1 || xp[*j] == x)
        return fp[*j];
    double slope = (fp[*j + 1] - fp[*j]) / (xp[*j + 1] - xp[*j]);
    return slope * (x - xp[*j]) + fp[*j];
}

static Vec transit_masked(Vec time, Vec flux, Clock c) {
    int64_t n = time.n, m = 0;
    double *xp = kx_alloc(sizeof(double) * (size_t)n);
    double *fp = kx_alloc(sizeof(double) * (size_t)n);
    for (int64_t i = 0; i < n; i++) {
        if (!(fabs(phase_offset(time.v[i], c.period, c.epoch)) > c.width))
            continue;
        xp[m] = time.v[i];
        fp[m++] = flux.v[i];
    }
    if (m == n)
        return vec_copy(flux);
    kx_require(m > 0, "array of sample points is empty");
    Vec out = vec_new(n);
    int64_t j = 0;
    for (int64_t i = 0; i < n; i++)
        out.v[i] = interp_at(time.v[i], xp, fp, m, &j);
    return out;
}

static Matrix centered_transform(Vec flux) {
    double center = median_of(flux.v, flux.n);
    Vec x = vec_new(flux.n);
    for (int64_t i = 0; i < flux.n; i++)
        x.v[i] = flux.v[i] - center;
    return ocwt_levels(x.v, x.n, CHANNELS - 1);
}

static Convolver convolver(const FftPlan *plan, int64_t n) {
    int64_t bins = n + 1;
    Convolver k = {plan, n, NULL, NULL, NULL, NULL, NULL};
    k.re = kx_alloc(sizeof(double) * (size_t)bins);
    k.im = kx_alloc(sizeof(double) * (size_t)bins);
    k.kernel_re = kx_alloc(sizeof(double) * (size_t)bins);
    k.kernel_im = kx_alloc(sizeof(double) * (size_t)bins);
    k.wave = kx_alloc(sizeof(double) * (size_t)(2 * n));
    return k;
}

static void kernel_spectrum(Convolver *k, const double *row, bool squared) {
    int64_t n = k->n;
    for (int64_t j = 0; j < n; j++) {
        double value = row[n - 1 - j];
        k->wave[j] = squared ? value * value : value;
    }
    rfft(k->plan, k->wave, n, k->kernel_re, k->kernel_im);
}

static void convolve(Convolver *k, const double *signal, const int64_t *need, int64_t count,
    double scale, double *out) {
    int64_t n = k->n;
    rfft(k->plan, signal, n, k->re, k->im);
    for (int64_t b = 0; b <= n; b++) {
        double ar = k->re[b], ai = k->im[b], br = k->kernel_re[b], bi = k->kernel_im[b];
        k->re[b] = ar * br - ai * bi;
        k->im[b] = ar * bi + ai * br;
    }
    irfft(k->plan, k->re, k->im, k->wave);
    int64_t start = (n - 1) / 2;
    for (int64_t j = 0; j < count; j++)
        out[j] = scale * k->wave[start + need[j]];
}

static int64_t window_points(double width, int64_t level, double cadence) {
    return 2 * (int64_t)(WINDOW_WIDTH * width * ldexp(1.0, (int)level) / cadence);
}

static void level_weights(const double *quiet, int64_t n, int64_t window, double *sig2) {
    Ranking ranks = {0, NULL, NULL};
    if (window < MAD_WINDOW)
        ranks = magnitude_ranking(quiet, n);
    mad_weights(quiet, n, window, window < MAD_WINDOW ? &ranks : NULL, sig2);
}

static void channel_level(
    Convolver *k, const Matrix *rows, Clock c, int64_t level, const int64_t *need, Channels *out) {
    int64_t n = k->n, levels = rows[0].rows;
    double *sig2 = kx_alloc(sizeof(double) * (size_t)n);
    double *product = kx_alloc(sizeof(double) * (size_t)n);
    level_weights(matrix_row(rows[1], level), n, window_points(c.width, level, c.cadence), sig2);
    const double *wave = matrix_row(rows[0], level);
    for (int64_t j = 0; j < n; j++)
        product[j] = wave[j] * sig2[j];
    double scale = ldexp(1.0, -(int)(level + 1 < levels ? level + 1 : levels - 1));
    int64_t at = level * out->count;
    kernel_spectrum(k, matrix_row(rows[2], level), false);
    convolve(k, product, need, out->count, scale, out->num + at);
    kernel_spectrum(k, matrix_row(rows[2], level), true);
    convolve(k, sig2, need, out->count, scale, out->den + at);
}

static void level_task(void *context, int64_t level, int worker) {
    (void)worker;
    const LevelJob *job = context;
    FftPlan plan = fft_plan_copy(job->plan);
    Convolver k = convolver(&plan, job->n);
    channel_level(&k, job->rows, job->clock, level, job->need, job->out);
}

struct Chi2Base {
    int64_t n;
    int64_t filled_len;
    int64_t count;
    int64_t levels;
    double *padded_flux;
    double *padded_time;
    int64_t *need;
    double *transform;
};

void vet_chi2_base_free(Chi2Base *base) {
    if (!base)
        return;
    free(base->padded_flux);
    free(base->padded_time);
    free(base->need);
    free(base->transform);
    free(base);
}

static Chi2Base *build_chi2_base(const Vetter *v) {
    Padded padded = pad_series(v->time, v->flux, v->exposure, 4);
    int64_t n = padded.flux.n;
    Vec pt = padded_time(v->time, v->exposure, n);
    Matrix tr = centered_transform(padded.flux);
    int64_t count = 0;
    for (int64_t i = 0; i < n; i++)
        count += padded.keep.v[i];
    int64_t filled_len = filled_times(v->time, v->exposure).n;
    Chi2Base *b = kx_heap(sizeof(Chi2Base));
    b->n = n;
    b->filled_len = filled_len;
    b->count = count;
    b->levels = tr.rows;
    b->padded_flux = kx_heap(sizeof(double) * (size_t)n);
    b->padded_time = kx_heap(sizeof(double) * (size_t)n);
    b->need = kx_heap(sizeof(int64_t) * (size_t)(count > 0 ? count : 1));
    b->transform = kx_heap(sizeof(double) * (size_t)(tr.rows * n));
    memcpy(b->padded_flux, padded.flux.v, sizeof(double) * (size_t)n);
    memcpy(b->padded_time, pt.v, sizeof(double) * (size_t)n);
    for (int64_t i = 0, m = 0; i < n; i++)
        if (padded.keep.v[i])
            b->need[m++] = i;
    memcpy(b->transform, tr.v, sizeof(double) * (size_t)(tr.rows * n));
    return b;
}

static bool gpu_channels(
    const FftPlan *plan, const Matrix *rows, Clock c, const int64_t *need, Channels *out) {
    int64_t n = rows[0].n, levels = rows[0].rows;
    if (!gpu_available() || n < 256 || n > GPU_MAD_MAX_N)
        return false;
    int64_t *level_window = kx_alloc(sizeof(int64_t) * (size_t)levels);
    for (int64_t l = 0; l < levels; l++) {
        int64_t win = window_points(c.width, l, c.cadence);
        if (win < 2)
            return false;
        level_window[l] = win;
    }
    GpuFftTables tables = {plan->size, plan->half, plan->cos_table, plan->sin_table, plan->reverse,
        plan->stage_cos, plan->stage_forward, plan->stage_inverse};
    GpuChi2Job gj = {
        &tables, n, levels, out->count, need, rows[0].v, rows[1].v, level_window, rows[2].v};
    parallel_leave();
    bool ok = gpu_chi2_channels(&gj, out->num, out->den);
    parallel_enter();
    gpu_tally(GPU_CHI2, ok);
    return ok;
}

static Channels channels(const Vetter *v, Clock c) {
    int64_t min_len = template_minimum(c.width);
    const Chi2Base *base = vet_cache_chi2(v->cache, v, build_chi2_base);
    int64_t n = 0, count = 0;
    const int64_t *need = NULL;
    Vec pf = {NULL, 0}, pt = {NULL, 0};
    Matrix flux_tr = {0, 0, NULL};
    if (base && base->filled_len >= min_len) {
        n = base->n;
        count = base->count;
        need = base->need;
        pf = (Vec){base->padded_flux, n};
        pt = (Vec){base->padded_time, n};
        flux_tr = (Matrix){base->levels, n, base->transform};
    } else {
        Padded padded = pad_series(v->time, v->flux, c.cadence, min_len);
        n = padded.flux.n;
        pf = padded.flux;
        pt = padded_time(v->time, c.cadence, n);
        flux_tr = centered_transform(pf);
        int64_t *buf = kx_alloc(sizeof(int64_t) * (size_t)n);
        for (int64_t i = 0; i < n; i++)
            if (padded.keep.v[i])
                buf[count++] = i;
        need = buf;
    }
    Vec quiet = transit_masked(pt, pf, c);
    Vec model = transit_template(
        c.width, TEMPLATE_DEPTH, TEMPLATE_LIMB, TEMPLATE_CADENCE, n, TEMPLATE_IMPACT);
    Matrix rows[3] = {flux_tr, centered_transform(quiet), ocwt_sparse(model.v, n, CHANNELS - 1)};
    int64_t levels = rows[0].rows;
    Channels out = {levels, count, kx_alloc(sizeof(double) * (size_t)(levels * count + 1)),
        kx_alloc(sizeof(double) * (size_t)(levels * count + 1))};
    FftPlan plan = fft_plan(2 * n);
    if (!gpu_channels(&plan, rows, c, need, &out)) {
        LevelJob job = {&plan, rows, c, need, n, &out};
        parallel_run((int)levels - 1, levels, level_task, &job);
    }
    return out;
}

static double level_total(const double *rows, int64_t levels, int64_t count, int64_t j) {
    double total = rows[j];
    for (int64_t level = 1; level < levels; level++)
        total += rows[level * count + j];
    return total;
}

static double chi2_of(const Channels *ch, int64_t j, double total_num, double total_den) {
    double root = sqrt(total_den), z = total_num / root, chi2 = 0.0;
    for (int64_t level = 0; level < ch->levels; level++) {
        double zi = ch->num[level * ch->count + j] / root;
        double qi = ch->den[level * ch->count + j] / total_den;
        double delta = zi - qi * z;
        double term = delta * delta / qi;
        chi2 = level == 0 ? term : chi2 + term;
    }
    return chi2;
}

static void channel_statistic(
    const Channels *ch, Vec time, Clock c, double *red_chi2, double *chi2_stat) {
    Vec num = vec_new(time.n), den = vec_new(time.n), chi2 = vec_new(time.n);
    int64_t m = 0;
    for (int64_t j = 0; j < time.n; j++) {
        if (!(fabs(phase_offset(time.v[j], c.period, c.epoch)) < c.cadence))
            continue;
        num.v[m] = level_total(ch->num, ch->levels, ch->count, j);
        den.v[m] = level_total(ch->den, ch->levels, ch->count, j);
        chi2.v[m] = chi2_of(ch, j, num.v[m], den.v[m]);
        m++;
    }
    num.n = den.n = chi2.n = m;
    double z = vec_sum(num) / sqrt(vec_sum(den));
    *red_chi2 = vec_sum(chi2) / (double)(m * (ch->levels - 1));
    *chi2_stat = z / sqrt(*red_chi2);
}

static void temporal_statistic(
    const Channels *ch, Vec time, Clock c, double *red_chi2, double *chi2_stat) {
    Vec num = vec_new(time.n), den = vec_new(time.n);
    int64_t m = 0;
    for (int64_t j = 0; j < time.n; j++) {
        if (!(fabs(phase_offset(time.v[j], c.period, c.epoch)) <= c.cadence))
            continue;
        num.v[m] = level_total(ch->num, ch->levels, ch->count, j);
        den.v[m++] = level_total(ch->den, ch->levels, ch->count, j);
    }
    num.n = den.n = m;
    double total_den = vec_sum(den), root = sqrt(total_den);
    double z = vec_sum(num) / root;
    Vec terms = vec_new(m);
    for (int64_t j = 0; j < m; j++) {
        double zj = num.v[j] / root, qj = den.v[j] / total_den;
        double delta = (zj - qj * z) * (zj - qj * z);
        terms.v[j] = delta / qj;
    }
    *red_chi2 = vec_sum(terms) / (double)(m - 1);
    *chi2_stat = z / sqrt(*red_chi2);
}

static double round3(double x) { return rint(x * 1000.0) / 1000.0; }

static Clock refined_clock(const Vetter *v, int64_t index) {
    const Tce *t = &v->refined[index];
    return (Clock){t->period, t->tdur, t->t0, v->exposure};
}

void chi2_metrics(const Vetter *v, int64_t index, const bool *previous, Metrics *out) {
    (void)previous;
    Clock c = refined_clock(v, index);
    Channels ch = channels(v, c);
    kx_require(ch.count == v->time.n, "channel cadence count mismatch");
    double channel_red = NAN, channel_stat = NAN, temporal_red = NAN, temporal_stat = NAN;
    channel_statistic(&ch, v->time, c, &channel_red, &channel_stat);
    temporal_statistic(&ch, v->time, c, &temporal_red, &temporal_stat);
    metric_number(out, "channel_red_chi2", round3(channel_red));
    metric_number(out, "temporal_red_chi2", round3(temporal_red));
    metric_number(out, "channel_chi2_stat", round3(channel_stat));
    metric_number(out, "temporal_chi2_stat", round3(temporal_stat));
}

void transit_cadences(const Vetter *v, int64_t index, const bool *previous, Metrics *out) {
    (void)previous;
    Clock c = refined_clock(v, index);
    int64_t count = 0;
    for (int64_t i = 0; i < v->time.n; i++)
        count += fabs(phase_offset(v->time.v[i], c.period, c.epoch)) <= c.cadence;
    metric_integer(out, "temporal_chi2_cadences", count);
}
