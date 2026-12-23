#include "vet.h"
#include "whiten.h"

#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

typedef struct FoldCacheEntry {
    double tdur, period, t0;
    uint64_t hash;
    int64_t n;
    bool *mask;
    int64_t bins;
    double *edges;
    double *mes;
    struct FoldCacheEntry *next;
} FoldCacheEntry;

typedef struct SegCacheEntry {
    int64_t begin, end, count;
    double tdur;
    uint64_t hash;
    bool *mask;
    double *num, *den;
    bool usable;
    struct SegCacheEntry *next;
} SegCacheEntry;

struct VetCache {
    pthread_mutex_t lock;
    FoldCacheEntry *folds;
    SegCacheEntry *segs;
    Chi2Base *chi2;
};

static uint64_t hash_bools(const bool *mask, int64_t n) {
    uint64_t h = 1469598103934665603ULL;
    for (int64_t i = 0; i < n; i++)
        h = (h ^ (uint64_t)(unsigned char)mask[i]) * 1099511628211ULL;
    return h;
}

VetCache *vet_cache_new(void) {
    VetCache *c = kx_heap(sizeof(VetCache));
    memset(c, 0, sizeof(*c));
    pthread_mutex_init(&c->lock, NULL);
    return c;
}

void vet_cache_free(VetCache *cache) {
    if (!cache)
        return;
    FoldCacheEntry *e = cache->folds;
    while (e) {
        FoldCacheEntry *next = e->next;
        free(e->mask);
        free(e->edges);
        free(e->mes);
        free(e);
        e = next;
    }
    SegCacheEntry *s = cache->segs;
    while (s) {
        SegCacheEntry *next = s->next;
        free(s->mask);
        free(s->num);
        free(s->den);
        free(s);
        s = next;
    }
    if (cache->chi2)
        vet_chi2_base_free(cache->chi2);
    pthread_mutex_destroy(&cache->lock);
    free(cache);
}

bool vet_cache_get_fold(VetCache *cache, double tdur, double period, double t0, const bool *mask,
    int64_t n, Folded *out) {
    if (!cache)
        return false;
    uint64_t h = hash_bools(mask, n);
    pthread_mutex_lock(&cache->lock);
    for (const FoldCacheEntry *e = cache->folds; e; e = e->next) {
        if (e->hash != h || e->n != n || e->tdur != tdur || e->period != period || e->t0 != t0)
            continue;
        if (memcmp(e->mask, mask, (size_t)n) != 0)
            continue;
        out->bins = e->bins;
        out->edges = kx_alloc(sizeof(double) * (size_t)e->bins);
        out->mes = kx_alloc(sizeof(double) * (size_t)e->bins);
        memcpy(out->edges, e->edges, sizeof(double) * (size_t)e->bins);
        memcpy(out->mes, e->mes, sizeof(double) * (size_t)e->bins);
        pthread_mutex_unlock(&cache->lock);
        return true;
    }
    pthread_mutex_unlock(&cache->lock);
    return false;
}

void vet_cache_put_fold(VetCache *cache, double tdur, double period, double t0, const bool *mask,
    int64_t n, const Folded *f) {
    if (!cache)
        return;
    FoldCacheEntry *e = kx_heap(sizeof(FoldCacheEntry));
    e->tdur = tdur;
    e->period = period;
    e->t0 = t0;
    e->hash = hash_bools(mask, n);
    e->n = n;
    e->mask = kx_heap((size_t)(n > 0 ? n : 1));
    memcpy(e->mask, mask, (size_t)n);
    e->bins = f->bins;
    e->edges = kx_heap(sizeof(double) * (size_t)f->bins);
    e->mes = kx_heap(sizeof(double) * (size_t)f->bins);
    memcpy(e->edges, f->edges, sizeof(double) * (size_t)f->bins);
    memcpy(e->mes, f->mes, sizeof(double) * (size_t)f->bins);
    pthread_mutex_lock(&cache->lock);
    e->next = cache->folds;
    cache->folds = e;
    pthread_mutex_unlock(&cache->lock);
}

const Chi2Base *vet_cache_chi2(
    VetCache *cache, const Vetter *v, Chi2Base *(*build)(const Vetter *v)) {
    if (!cache)
        return NULL;
    pthread_mutex_lock(&cache->lock);
    const Chi2Base *base = cache->chi2;
    pthread_mutex_unlock(&cache->lock);
    if (base)
        return base;
    Chi2Base *fresh = build(v);
    pthread_mutex_lock(&cache->lock);
    if (!cache->chi2) {
        cache->chi2 = fresh;
        fresh = NULL;
    }
    base = cache->chi2;
    pthread_mutex_unlock(&cache->lock);
    if (fresh)
        vet_chi2_base_free(fresh);
    return base;
}

double py_floordiv(double a, double b) {
    double mod = fmod(a, b);
    double div = (a - mod) / b;
    if (mod != 0.0 && ((b < 0.0) != (mod < 0.0)))
        div -= 1.0;
    if (div == 0.0)
        return copysign(0.0, a / b);
    double floordiv = floor(div);
    if (div - floordiv > 0.5)
        floordiv += 1.0;
    return floordiv;
}

double nan_median(const double *x, int64_t n) {
    double *kept = kx_alloc(sizeof(double) * (size_t)(n > 0 ? n : 1));
    int64_t count = 0;
    for (int64_t i = 0; i < n; i++)
        if (!isnan(x[i]))
            kept[count++] = x[i];
    return count ? median_of(kept, count) : NAN;
}

double scaled_mad(const double *x, int64_t n) {
    double center = nan_median(x, n);
    double *deviation = kx_alloc(sizeof(double) * (size_t)(n > 0 ? n : 1));
    for (int64_t i = 0; i < n; i++)
        deviation[i] = fabs(x[i] - center);
    return 1.4826 * nan_median(deviation, n);
}

bool *previous_masks(const Vetter *v, int64_t index) {
    bool *mask = kx_alloc((size_t)v->time.n + 1);
    memset(mask, 1, (size_t)v->time.n + 1);
    for (int64_t k = 0; k < index; k++) {
        const Tce *t = &v->tces[k];
        for (int64_t i = 0; i < v->time.n; i++)
            mask[i] = mask[i] && fabs(phase_offset(v->time.v[i], t->period, t->t0)) > t->tdur;
    }
    return mask;
}

static int64_t nan_arg(const double *x, int64_t n, double sign) {
    int64_t best = -1;
    for (int64_t i = 0; i < n; i++) {
        if (isnan(x[i]))
            continue;
        if (best < 0 || sign * x[i] > sign * x[best])
            best = i;
    }
    return best;
}

static double *edges(int64_t bins, double period) {
    double *e = kx_alloc(sizeof(double) * (size_t)bins);
    double step = period / (double)(bins - 1);
    for (int64_t i = 0; i < bins; i++)
        e[i] = (double)i * step;
    e[bins - 1] = period;
    return e;
}

static Folded calc_mes(const double *fold, const double *num, const double *den, int64_t n,
    double period, double texp) {
    Folded f = {(int64_t)py_floordiv(period, texp) + 1, NULL, NULL};
    f.edges = edges(f.bins, period);
    double *sum_num = kx_zalloc(sizeof(double) * (size_t)f.bins);
    double *sum_den = kx_zalloc(sizeof(double) * (size_t)f.bins);
    double *counts = kx_zalloc(sizeof(double) * (size_t)f.bins);
    double norm = 1.0 / period, fnx = (double)f.bins;
    for (int64_t i = 0; i < n; i++) {
        if (!(fold[i] >= 0.0 && fold[i] < period))
            continue;
        int64_t bin = (int64_t)((fold[i] - 0.0) * norm * fnx);
        sum_num[bin] += num[i];
        sum_den[bin] += den[i];
        counts[bin] += 1.0;
    }
    f.mes = kx_alloc(sizeof(double) * (size_t)f.bins);
    for (int64_t b = 0; b < f.bins; b++)
        f.mes[b] = counts[b] < 1.0 ? NAN : sum_num[b] / sqrt(sum_den[b]);
    return f;
}

static bool seg_cache_get(void *ctx, int64_t begin, int64_t end, double tdur, const bool *mask,
    uint64_t hash, int64_t *count, double **num, double **den, bool *usable) {
    VetCache *cache = ctx;
    if (!cache)
        return false;
    size_t len = (size_t)(end - begin);
    pthread_mutex_lock(&cache->lock);
    for (const SegCacheEntry *e = cache->segs; e; e = e->next) {
        if (e->begin != begin || e->end != end || e->hash != hash || e->tdur != tdur)
            continue;
        if (memcmp(e->mask, mask, len) != 0)
            continue;
        *count = e->count;
        *usable = e->usable;
        if (e->count > 0) {
            *num = kx_alloc(sizeof(double) * (size_t)e->count);
            *den = kx_alloc(sizeof(double) * (size_t)e->count);
            memcpy(*num, e->num, sizeof(double) * (size_t)e->count);
            memcpy(*den, e->den, sizeof(double) * (size_t)e->count);
        } else {
            *num = NULL;
            *den = NULL;
        }
        pthread_mutex_unlock(&cache->lock);
        return true;
    }
    pthread_mutex_unlock(&cache->lock);
    return false;
}

static void seg_cache_put(void *ctx, int64_t begin, int64_t end, double tdur, const bool *mask,
    uint64_t hash, int64_t count, const double *num, const double *den, bool usable) {
    VetCache *cache = ctx;
    if (!cache)
        return;
    size_t len = (size_t)(end - begin);
    SegCacheEntry *e = kx_heap(sizeof(SegCacheEntry));
    e->begin = begin;
    e->end = end;
    e->count = count;
    e->tdur = tdur;
    e->hash = hash;
    e->usable = usable;
    e->mask = kx_heap(len > 0 ? len : 1);
    memcpy(e->mask, mask, len);
    if (count > 0) {
        e->num = kx_heap(sizeof(double) * (size_t)count);
        e->den = kx_heap(sizeof(double) * (size_t)count);
        memcpy(e->num, num, sizeof(double) * (size_t)count);
        memcpy(e->den, den, sizeof(double) * (size_t)count);
    } else {
        e->num = NULL;
        e->den = NULL;
    }
    pthread_mutex_lock(&cache->lock);
    e->next = cache->segs;
    cache->segs = e;
    pthread_mutex_unlock(&cache->lock);
}

Folded fold_mes(const Vetter *v, const bool *keep, const Tce *t, bool mask_own) {
    int64_t n = v->time.n;
    bool *mask = kx_alloc((size_t)n + 1);
    for (int64_t i = 0; i < n; i++)
        mask[i] =
            keep[i] && (!mask_own || fabs(phase_offset(v->time.v[i], t->period, t->t0)) > t->tdur);
    Folded cached;
    if (vet_cache_get_fold(v->cache, t->tdur, t->period, t->t0, mask, n, &cached))
        return cached;
    bool *input_mask = kx_alloc((size_t)n + 1);
    memcpy(input_mask, mask, (size_t)n);
    Vec tdurs = vec_fill(1, t->tdur);
    SegmentStore store = {v->cache, seg_cache_get, seg_cache_put};
    WhitenContext context = {v->exposure, {v->u[0], v->u[1], v->u[2], v->u[3]}, tdurs, NULL, NULL,
        NULL, v->whiten, v->cache ? &store : NULL};
    bool active[2] = {true, true};
    Whitened w;
    kx_require(whiten(&context, v->time, v->flux, mask, active, &w),
        "No segment whitens: every one is degenerate");
    double *fold = kx_alloc(sizeof(double) * (size_t)(w.n > 0 ? w.n : 1));
    int64_t m = 0;
    for (int64_t i = 0; i < n; i++)
        if (mask[i])
            fold[m++] = pymod(v->time.v[i] - t->t0 + t->period / 4.0, t->period);
    kx_require(m == w.n, "whitened cadence count mismatch");
    Folded f = calc_mes(fold, w.num, w.den, w.n, t->period, v->exposure);
    vet_cache_put_fold(v->cache, t->tdur, t->period, t->t0, input_mask, n, &f);
    return f;
}

void mes_metrics(const Vetter *v, int64_t index, const bool *previous, Metrics *out) {
    Folded f = fold_mes(v, previous, &v->tces[index], false);
    int64_t best = nan_arg(f.mes, f.bins, 1.0);
    double max_mes = best < 0 ? NAN : f.mes[best];
    double mad = scaled_mad(f.mes, f.bins);
    metric_number(out, "max_mes", max_mes);
    metric_number(out, "mad_mes", mad);
    metric_number(out, "mes_over_mad", max_mes / mad);
}

void secondary_metrics(const Vetter *v, int64_t index, const bool *previous, Metrics *out) {
    Folded f = fold_mes(v, previous, &v->tces[index], true);
    for (int64_t b = 0; b < f.bins; b++)
        if (f.mes[b] == 0.0)
            f.mes[b] = NAN;
    double period = v->tces[index].period;
    int64_t high = nan_arg(f.mes, f.bins, 1.0), low = nan_arg(f.mes, f.bins, -1.0);
    metric_number(out, "max_sec_mes", high < 0 ? NAN : f.mes[high]);
    metric_number(out, "max_sec_mes_phase", high < 0 ? NAN : f.edges[high] / period - 0.25);
    metric_number(out, "min_sec_mes", low < 0 ? NAN : f.mes[low]);
    metric_number(out, "min_sec_mes_phase", low < 0 ? NAN : f.edges[low] / period - 0.25);
    metric_number(out, "mad_sec_mes", scaled_mad(f.mes, f.bins));
}
