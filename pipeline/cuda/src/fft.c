#include "fft.h"

#include "kmath.h"

#include <pthread.h>
#include <string.h>

enum { NARROW_STAGE = 8, MAX_PLAN_BITS = 28 };

typedef struct {
    bool ready;
    FftPlan plan;
} CachedPlan;

static CachedPlan plan_cache[MAX_PLAN_BITS + 1];
static pthread_mutex_t plan_lock = PTHREAD_MUTEX_INITIALIZER;

static void stage_tables(FftPlan *plan) {
    int64_t m = plan->half;
    plan->stage_cos = kx_heap(sizeof(double) * (size_t)m);
    plan->stage_forward = kx_heap(sizeof(double) * (size_t)m);
    plan->stage_inverse = kx_heap(sizeof(double) * (size_t)m);
    for (int64_t length = 2; length <= m; length *= 2) {
        int64_t stride = plan->size / length, offset = length / 2 - 1;
        for (int64_t k = 0; k < length / 2; k++) {
            plan->stage_cos[offset + k] = plan->cos_table[k * stride];
            plan->stage_forward[offset + k] = -1.0 * plan->sin_table[k * stride];
            plan->stage_inverse[offset + k] = 1.0 * plan->sin_table[k * stride];
        }
    }
}

static FftPlan build_tables(int64_t size) {
    FftPlan plan = {size, size / 2, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL};
    plan.cos_table = kx_heap(sizeof(double) * (size_t)(plan.half + 1));
    plan.sin_table = kx_heap(sizeof(double) * (size_t)(plan.half + 1));
    for (int64_t k = 0; k <= plan.half; k++) {
        double angle = 2.0 * KM_PI * (double)k / (double)size;
        plan.cos_table[k] = km_cos(angle);
        plan.sin_table[k] = km_sin(angle);
    }
    plan.reverse = kx_heap(sizeof(int64_t) * (size_t)plan.half);
    int bits = 0;
    while (((int64_t)1 << bits) < plan.half)
        bits++;
    for (int64_t i = 0; i < plan.half; i++) {
        int64_t r = 0;
        for (int b = 0; b < bits; b++)
            r |= ((i >> b) & 1) << (bits - 1 - b);
        plan.reverse[i] = r;
    }
    stage_tables(&plan);
    return plan;
}

static int plan_bits(int64_t size) {
    int bits = 0;
    while (((int64_t)1 << bits) < size)
        bits++;
    return bits;
}

FftPlan fft_plan(int64_t size) {
    kx_require(size >= 4 && (size & (size - 1)) == 0, "fft size %lld is not 2^k", (long long)size);
    int bits = plan_bits(size);
    kx_require(bits <= MAX_PLAN_BITS, "fft size %lld exceeds cache", (long long)size);
    pthread_mutex_lock(&plan_lock);
    if (!plan_cache[bits].ready) {
        plan_cache[bits].plan = build_tables(size);
        plan_cache[bits].ready = true;
    }
    FftPlan plan = plan_cache[bits].plan;
    pthread_mutex_unlock(&plan_lock);
    plan.work_re = kx_alloc(sizeof(double) * (size_t)(plan.half + 1));
    plan.work_im = kx_alloc(sizeof(double) * (size_t)(plan.half + 1));
    return plan;
}

FftPlan fft_plan_copy(const FftPlan *plan) {
    FftPlan copy = *plan;
    copy.work_re = kx_alloc(sizeof(double) * (size_t)(plan->half + 1));
    copy.work_im = kx_alloc(sizeof(double) * (size_t)(plan->half + 1));
    return copy;
}

static void permute(const FftPlan *plan, double *restrict re, double *restrict im) {
    const int64_t *restrict rev = plan->reverse;
    int64_t m = plan->half;
    for (int64_t i = 0; i < m; i++) {
        int64_t j = rev[i];
        if (j <= i)
            continue;
        double tr = re[i], ti = im[i];
        re[i] = re[j];
        im[i] = im[j];
        re[j] = tr;
        im[j] = ti;
    }
}

static inline void butterfly(
    double *restrict re, double *restrict im, int64_t a, int64_t b, double wr, double wi) {
    double rb = re[b], ib = im[b];
    double xr = rb * wr - ib * wi, xi = rb * wi + ib * wr;
    double ra = re[a], ia = im[a];
    re[b] = ra - xr;
    im[b] = ia - xi;
    re[a] = ra + xr;
    im[a] = ia + xi;
}

static void narrow_stage(double *restrict re, double *restrict im, int64_t m, int64_t half,
    const double *restrict wc, const double *restrict ws) {
    int64_t step = 2 * half;
    for (int64_t k = 0; k < half; k++) {
        double wr = wc[k], wi = ws[k];
        for (int64_t a = k; a < m; a += step)
            butterfly(re, im, a, a + half, wr, wi);
    }
}

static void wide_stage(double *restrict re, double *restrict im, int64_t m, int64_t half,
    const double *restrict wc, const double *restrict ws) {
    for (int64_t start = 0; start < m; start += 2 * half) {
        double *restrict ra = re + start, *restrict rb = re + start + half;
        double *restrict ia = im + start, *restrict ib = im + start + half;
        for (int64_t k = 0; k < half; k++) {
            double wr = wc[k], wi = ws[k];
            double br = rb[k], bi = ib[k];
            double xr = br * wr - bi * wi, xi = br * wi + bi * wr;
            double ar = ra[k], ai = ia[k];
            rb[k] = ar - xr;
            ib[k] = ai - xi;
            ra[k] = ar + xr;
            ia[k] = ai + xi;
        }
    }
}

static void butterflies(
    const FftPlan *plan, double *restrict re, double *restrict im, bool inverse) {
    int64_t m = plan->half;
    const double *sines = inverse ? plan->stage_inverse : plan->stage_forward;
    permute(plan, re, im);
    for (int64_t half = 1; half < m; half *= 2) {
        const double *wc = plan->stage_cos + half - 1, *ws = sines + half - 1;
        if (half < NARROW_STAGE)
            narrow_stage(re, im, m, half, wc, ws);
        else
            wide_stage(re, im, m, half, wc, ws);
    }
}

void rfft(const FftPlan *plan, const double *restrict x, int64_t count, double *restrict re,
    double *restrict im) {
    int64_t m = plan->half;
    double *restrict zr = plan->work_re, *restrict zi = plan->work_im;
    int64_t pairs = count / 2 < m ? count / 2 : m;
    for (int64_t k = 0; k < pairs; k++) {
        zr[k] = x[2 * k];
        zi[k] = x[2 * k + 1];
    }
    int64_t k = pairs;
    if (k < m && 2 * k < count) {
        zr[k] = x[2 * k];
        zi[k] = 0.0;
        k++;
    }
    if (k < m) {
        memset(zr + k, 0, sizeof(double) * (size_t)(m - k));
        memset(zi + k, 0, sizeof(double) * (size_t)(m - k));
    }
    butterflies(plan, zr, zi, false);
    zr[m] = zr[0];
    zi[m] = zi[0];
    const double *restrict ct = plan->cos_table, *restrict st = plan->sin_table;
    for (int64_t j = 0; j <= m; j++) {
        double ar = zr[j], ai = zi[j], br = zr[m - j], bi = -zi[m - j];
        double er = 0.5 * (ar + br), ei = 0.5 * (ai + bi);
        double orr = 0.5 * (ai - bi), oi = -0.5 * (ar - br);
        double wr = ct[j], wi = -st[j];
        re[j] = er + (wr * orr - wi * oi);
        im[j] = ei + (wr * oi + wi * orr);
    }
}

void irfft(
    const FftPlan *plan, const double *restrict re, const double *restrict im, double *restrict x) {
    int64_t m = plan->half;
    double *restrict zr = plan->work_re, *restrict zi = plan->work_im;
    const double *restrict ct = plan->cos_table, *restrict st = plan->sin_table;
    {
        double ar = re[0], br = re[m];
        double er = 0.5 * (ar + br), dr = 0.5 * (ar - br);
        double wr = ct[0], wi = st[0];
        double orr = dr * wr - 0.0 * wi, oi = dr * wi + 0.0 * wr;
        zr[0] = er - oi;
        zi[0] = 0.0 + orr;
    }
    for (int64_t k = 1; k < m; k++) {
        double ar = re[k], ai = im[k];
        double br = re[m - k], bi = -im[m - k];
        double er = 0.5 * (ar + br), ei = 0.5 * (ai + bi);
        double dr = 0.5 * (ar - br), di = 0.5 * (ai - bi);
        double wr = ct[k], wi = st[k];
        double orr = dr * wr - di * wi, oi = dr * wi + di * wr;
        zr[k] = er - oi;
        zi[k] = ei + orr;
    }
    butterflies(plan, zr, zi, true);
    double scale = 1.0 / (double)m;
    for (int64_t k = 0; k < m; k++) {
        x[2 * k] = zr[k] * scale;
        x[2 * k + 1] = zi[k] * scale;
    }
}
