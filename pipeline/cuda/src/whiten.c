#include "whiten.h"

#include "bspline.h"
#include "fft.h"
#include "gpu.h"
#include "parallel.h"
#include "transit.h"

#include <math.h>
#include <stdatomic.h>
#include <string.h>

static const double GAP_DAYS = 0.5;
static const double SECTOR_DAYS = 13.0;
static const double LONG_GAP_DAYS = 30.0;
static const double DEGENERATE = 1e12;
static const double SHORTEST_DAYS = 0.25;
static const double KNOT_DAYS = 2.0;
static const double WINDOW_WIDTH = 7.0;
static const double TEMPLATE_DEPTH = 100.0;
static const double TEMPLATE_IMPACT = 0.25;
enum { PHASES = 16, REACH = 3 };

typedef struct {
    double *re, *im, *square_re, *square_im;
    bool ready;
} Spectrum;

struct TemplateEntry {
    uint64_t id;
    int64_t duration;
    int64_t n;
    Matrix transform;
    double *spec_re, *spec_im, *spec_sq_re, *spec_sq_im;
    Spectrum *spectra;
    TemplateEntry *next;
};

static atomic_ullong next_template_id = 1;

struct SegmentEntry {
    int64_t begin, end, count;
    int64_t raw_len, padded_n, rows;
    uint64_t mask_hash;
    bool *mask;
    bool *active;
    double *num, *den;
    bool usable;
    SegmentEntry *next;
};

static uint64_t hash_mask(const bool *mask, int64_t n) {
    uint64_t h = 1469598103934665603ULL;
    for (int64_t i = 0; i < n; i++)
        h = (h ^ (uint64_t)(unsigned char)mask[i]) * 1099511628211ULL;
    return h;
}

typedef struct {
    double *values;
    bool *keep;
    int64_t count;
} Builder;

static void push(Builder *b, double value, bool keep) {
    b->values[b->count] = value;
    b->keep[b->count++] = keep;
}

static void reflect_values(
    Builder *b, const double *flux, const double *negative, int64_t n, int64_t j, int64_t count) {
    int64_t left = (count + 1) / 2, right = count / 2;
    bool wrap = j - left < 0;
    for (int64_t k = left - 1; k >= 0; k--) {
        int64_t c = ((j + n - left + k) % (2 * n) + 2 * n) % (2 * n);
        double value = wrap ? (c < n ? flux[c] : negative[2 * n - 1 - c]) : negative[j - left + k];
        push(b, value, false);
    }
    for (int64_t k = right - 1; k >= 0; k--) {
        int64_t index = j + k;
        double value = 0.0;
        if (j + right > n - 1) {
            int64_t c = index % (2 * n);
            value = c < n ? flux[c] : negative[2 * n - 1 - c];
        } else {
            value = negative[index];
        }
        push(b, value, false);
    }
}

static int64_t gap_count(Vec time, int64_t j, double cadence, double dx) {
    double start = time.v[j] + cadence, stop = time.v[j + 1] - cadence / 2;
    double span = ceil((stop - start) / cadence);
    int64_t added = span > 0 ? (int64_t)span : 0;
    int64_t count = (int64_t)rint(dx / cadence) - 1;
    kx_require(added == count, "Gap timestamps and cadence count differ");
    return count;
}

static void fill_gap(
    Builder *b, Vec time, Vec flux, const double *negative, int64_t j, double cadence) {
    double dx = time.v[j + 1] - time.v[j];
    int64_t count = gap_count(time, j, cadence, dx);
    if (count >= 3) {
        reflect_values(b, flux.v, negative, flux.n, j, count);
        return;
    }
    double slope = (flux.v[j + 1] - flux.v[j]) / dx;
    for (int64_t k = 0; k < count; k++) {
        double added = (time.v[j] + cadence) + (double)k * cadence;
        push(b, flux.v[j] + slope * (added - time.v[j]), false);
    }
}

static int64_t power_of_two(int64_t length) {
    int64_t size = 1;
    while (size < length)
        size *= 2;
    return size;
}

static Builder filled(Vec time, Vec flux, double cadence) {
    int64_t n = flux.n;
    double span = time.v[n - 1] - time.v[0];
    int64_t capacity = 2 * n + (int64_t)(span / cadence) + 16;
    Builder b = {kx_alloc(sizeof(double) * (size_t)capacity), kx_alloc((size_t)capacity), 0};
    double twice = 2.0 * median_of(flux.v, n);
    double *negative = kx_alloc(sizeof(double) * (size_t)n);
    for (int64_t i = 0; i < n; i++)
        negative[i] = -1 * flux.v[i] + twice;
    for (int64_t j = 0; j < n; j++) {
        push(&b, flux.v[j], true);
        if (j + 1 < n && time.v[j + 1] - time.v[j] > 1.1 * cadence)
            fill_gap(&b, time, flux, negative, j, cadence);
    }
    return b;
}

static Padded pad_series_len(
    Vec time, Vec flux, double cadence, int64_t minimum, int64_t *raw_len) {
    Builder b = filled(time, flux, cadence);
    int64_t length = b.count;
    kx_require(length > 0, "padding an empty segment");
    if (raw_len)
        *raw_len = length;
    int64_t size = power_of_two(length > minimum ? length : minimum);
    int64_t right = (size - length) / 2, left = size - length - right;
    Padded out = {vec_new(size), mask_new(size, false)};
    for (int64_t k = 0; k < left; k++)
        out.flux.v[k] = b.values[(left - 1 - k) % length];
    for (int64_t i = 0; i < length; i++) {
        out.flux.v[left + i] = b.values[i];
        out.keep.v[left + i] = b.keep[i];
    }
    for (int64_t k = 0; k < right; k++)
        out.flux.v[left + length + k] = b.values[length - 1 - (k % length)];
    return out;
}

Padded pad_series(Vec time, Vec flux, double cadence, int64_t minimum) {
    return pad_series_len(time, flux, cadence, minimum, NULL);
}

static Vec arange(double start, double stop, double step) {
    double span = ceil((stop - start) / step);
    int64_t count = span > 0 ? (int64_t)span : 0;
    Vec x = vec_new(count);
    for (int64_t i = 0; i < count; i++)
        x.v[i] = start + (double)i * step;
    return x;
}

static Vec phase_knots(Vec t, double spacing, int k) {
    double start = -spacing * (k + 0.5) / PHASES;
    Vec inner = arange(start + spacing, t.v[t.n - 1], spacing);
    Vec knots = vec_new(inner.n + 8);
    int64_t m = 0;
    for (int i = 0; i < 4; i++)
        knots.v[m++] = t.v[0];
    for (int64_t i = 0; i < inner.n; i++)
        if (inner.v[i] > t.v[0])
            knots.v[m++] = inner.v[i];
    for (int i = 0; i < 4; i++)
        knots.v[m++] = t.v[t.n - 1];
    knots.n = m;
    return knots;
}

Vec flattened_template(Vec model, double exposure, double spacing) {
    int64_t first = -1, last = -1;
    for (int64_t i = 0; i < model.n; i++) {
        if (model.v[i] == 0.0)
            continue;
        if (first < 0)
            first = i;
        last = i;
    }
    if (first < 0)
        return model;
    int64_t reach = (int64_t)ceil(REACH * spacing / exposure);
    int64_t lo = first - reach > 0 ? first - reach : 0;
    int64_t hi = last + reach + 1 < model.n ? last + reach + 1 : model.n;
    Vec y = {model.v + lo, hi - lo};
    Vec t = vec_new(y.n), fit = vec_zero(y.n);
    for (int64_t i = 0; i < y.n; i++)
        t.v[i] = (double)i * exposure;
    for (int k = 0; k < PHASES; k++) {
        Vec part = spline_fit_knots(t, y, NULL, phase_knots(t, spacing, k), 0.0);
        for (int64_t i = 0; i < y.n; i++)
            fit.v[i] += part.v[i];
    }
    Vec out = vec_copy(model);
    for (int64_t i = 0; i < y.n; i++)
        out.v[lo + i] = y.v[i] - fit.v[i] / PHASES;
    return out;
}

typedef struct {
    const FftPlan *plan;
    const TemplateEntry *entry;
} SpecBuildJob;

static void spec_build_task(void *argument, int64_t level, int worker) {
    (void)worker;
    const SpecBuildJob *job = argument;
    const TemplateEntry *e = job->entry;
    int64_t n = e->n;
    const double *t = matrix_row(e->transform, level);
    Spectrum *s = &e->spectra[level];
    FftPlan plan = fft_plan_copy(job->plan);
    double *rev = kx_alloc(sizeof(double) * (size_t)n);
    for (int64_t j = 0; j < n; j++)
        rev[j] = t[n - 1 - j];
    rfft(&plan, rev, n, s->re, s->im);
    for (int64_t j = 0; j < n; j++)
        rev[j] = rev[j] * rev[j];
    rfft(&plan, rev, n, s->square_re, s->square_im);
    s->ready = true;
}

static const TemplateEntry *shared_template(const WhitenContext *context, int64_t d, int64_t n) {
    if (!context->shared)
        return NULL;
    double width = context->tdurs.v[d];
    for (const TemplateEntry *e = context->shared->templates; e; e = e->next)
        if (e->n == n && context->shared->tdurs.v[e->duration] == width)
            return e;
    return NULL;
}

static GpuFftTables gpu_tables(const FftPlan *plan) {
    return (GpuFftTables){plan->size, plan->half, plan->cos_table, plan->sin_table, plan->reverse,
        plan->stage_cos, plan->stage_forward, plan->stage_inverse};
}

static const TemplateEntry *template_entry(
    WhitenContext *context, int64_t d, int64_t n, const FftPlan *plan) {
    for (const TemplateEntry *e = context->templates; e; e = e->next)
        if (e->duration == d && e->n == n)
            return e;
    const TemplateEntry *shared = shared_template(context, d, n);
    if (shared)
        return shared;
    double width = context->tdurs.v[d];
    Vec model =
        transit_template(width, TEMPLATE_DEPTH, context->u, context->exposure, n, TEMPLATE_IMPACT);
    if (width >= SHORTEST_DAYS)
        model = flattened_template(model, context->exposure, KNOT_DAYS);
    TemplateEntry *entry = kx_alloc(sizeof(TemplateEntry));
    Matrix transform = ocwt_sparse(model.v, n, 14);
    int64_t levels = transform.rows, bins = n + 1;
    size_t part_bytes = sizeof(double) * (size_t)(levels * bins);
    double *spec_re = kx_alloc(part_bytes), *spec_im = kx_alloc(part_bytes);
    double *spec_sq_re = kx_alloc(part_bytes), *spec_sq_im = kx_alloc(part_bytes);
    Spectrum *spectra = kx_alloc(sizeof(Spectrum) * (size_t)levels);
    for (int64_t level = 0; level < levels; level++)
        spectra[level] = (Spectrum){spec_re + level * bins, spec_im + level * bins,
            spec_sq_re + level * bins, spec_sq_im + level * bins, false};
    uint64_t id = (uint64_t)atomic_fetch_add(&next_template_id, 1);
    *entry = (TemplateEntry){
        id, d, n, transform, spec_re, spec_im, spec_sq_re, spec_sq_im, spectra, context->templates};
    bool done_gpu = false;
    if (gpu_available() && n >= 256) {
        GpuFftTables tables = gpu_tables(plan);
        parallel_leave();
        done_gpu = gpu_template_spectra(
            &tables, id, levels, n, transform.v, spec_re, spec_im, spec_sq_re, spec_sq_im);
        parallel_enter();
        gpu_tally(GPU_TEMPLATES, done_gpu);
    }
    if (done_gpu) {
        for (int64_t level = 0; level < levels; level++)
            spectra[level].ready = true;
    } else {
        SpecBuildJob job = {plan, entry};
        parallel_run((int)(levels > 1 ? levels - 1 : 0), levels, spec_build_task, &job);
    }
    context->templates = entry;
    return entry;
}

typedef struct {
    FftPlan plan;
    double *sig2, *product, *wave;
} Workspace;

static double *buffer(int64_t n) { return kx_alloc(sizeof(double) * (size_t)n); }

struct WorkspacePool {
    int64_t n;
    int64_t count;
    FftPlan plan;
    Workspace *items;
    WorkspacePool *next;
};

static Workspace workspace(const FftPlan *shared, int64_t n);

static WorkspacePool *pool_for(WhitenContext *context, int64_t n, int64_t want) {
    WorkspacePool *pool = context->pools;
    while (pool && pool->n != n)
        pool = pool->next;
    if (!pool) {
        pool = kx_zalloc(sizeof(WorkspacePool));
        pool->n = n;
        pool->plan = fft_plan(2 * n);
        pool->next = context->pools;
        context->pools = pool;
    }
    if (pool->count < want) {
        Workspace *items = kx_alloc(sizeof(Workspace) * (size_t)want);
        if (pool->count)
            memcpy(items, pool->items, sizeof(Workspace) * (size_t)pool->count);
        for (int64_t k = pool->count; k < want; k++)
            items[k] = workspace(&pool->plan, n);
        pool->items = items;
        pool->count = want;
    }
    return pool;
}

static Workspace workspace(const FftPlan *shared, int64_t n) {
    FftPlan plan = *shared;
    plan.work_re = buffer(plan.half + 1);
    plan.work_im = buffer(plan.half + 1);
    Workspace w = {plan, buffer(n), buffer(n), buffer(2 * n)};
    return w;
}

static int64_t window_points(double duration, int64_t level, double exposure) {
    return 2 * (int64_t)(WINDOW_WIDTH * duration * ldexp(1.0, (int)level) / exposure);
}

typedef struct {
    int64_t begin, end, count;
    int64_t raw_len, padded_n;
    double *num, *den;
    bool usable;
} Segment;

static int64_t padding_minimum(const WhitenContext *context) {
    double longest = vec_max(context->tdurs);
    double span = ceil((longest - context->exposure) / context->exposure);
    int64_t steps = span > 0 ? (int64_t)span : 0;
    int64_t minimum = 2 * steps + 1;
    return minimum > 4 ? minimum : 4;
}

static Vec baseline(Vec flux) {
    double mean = vec_mean(flux);
    Vec out = vec_new(flux.n);
    for (int64_t i = 0; i < flux.n; i++)
        out.v[i] = flux.v[i] - mean + 1.0;
    return out;
}

static bool finite_segment(const Segment *s, int64_t rows) {
    for (int64_t i = 0; i < rows * s->count; i++) {
        if (!isfinite(s->num[i]) || !isfinite(s->den[i]) || s->den[i] > DEGENERATE)
            return false;
        if (!isfinite(s->num[i] / sqrt(s->den[i])))
            return false;
    }
    return true;
}

static bool needs_ranking(
    const WhitenContext *context, const int64_t *rows, int64_t active, int64_t level) {
    for (int64_t k = 0; k < active; k++)
        if (window_points(context->tdurs.v[rows[k]], level, context->exposure) < MAD_WINDOW)
            return true;
    return false;
}

typedef struct {
    Matrix flux;
    Ranking *ranks;
} RankJob;

static void rank_task(void *argument, int64_t level, int worker) {
    (void)worker;
    RankJob *job = argument;
    Ranking *out = &job->ranks[level];
    if (out->n == 0)
        return;
    Ranking r = magnitude_ranking(matrix_row(job->flux, level), job->flux.n);
    memcpy(out->rank, r.rank, sizeof(int32_t) * (size_t)r.n);
    memcpy(out->sorted, r.sorted, sizeof(double) * (size_t)r.n);
}

static const Ranking *level_rankings(
    const WhitenContext *context, Matrix flux, const int64_t *rows, int64_t active) {
    Ranking *ranks = kx_zalloc(sizeof(Ranking) * (size_t)flux.rows);
    for (int64_t level = 0; level < flux.rows; level++) {
        if (!needs_ranking(context, rows, active, level))
            continue;
        ranks[level] = (Ranking){flux.n, kx_alloc(sizeof(int32_t) * (size_t)flux.n),
            kx_alloc(sizeof(double) * (size_t)flux.n)};
    }
    RankJob job = {flux, ranks};
    parallel_run((int)(flux.rows > 1 ? flux.rows - 1 : 0), flux.rows, rank_task, &job);
    return ranks;
}

typedef struct {
    int64_t window;
    int64_t key;
} UniqueWindow;

typedef struct {
    Matrix transform;
    const Ranking *ranks;
    int64_t level;
    const UniqueWindow *unique;
    Workspace *workspaces;
    double *prod_re, *prod_im, *sig2_re, *sig2_im;
} UniqueJob;

static void unique_task(void *argument, int64_t u, int worker) {
    UniqueJob *job = argument;
    Workspace *w = &job->workspaces[worker];
    int64_t n = job->transform.n, bins = n + 1;
    const double *x = matrix_row(job->transform, job->level);
    int64_t win = job->unique[u].window;
    const Ranking *ranks = win < MAD_WINDOW ? &job->ranks[job->level] : NULL;
    mad_weights(x, n, win, ranks, w->sig2);
    for (int64_t j = 0; j < n; j++)
        w->product[j] = w->sig2[j] * x[j];
    rfft(&w->plan, w->product, n, job->prod_re + u * bins, job->prod_im + u * bins);
    rfft(&w->plan, w->sig2, n, job->sig2_re + u * bins, job->sig2_im + u * bins);
}

static void add_spectrum(int64_t bins, double weight, const double *restrict pre,
    const double *restrict pim, const double *restrict kr, const double *restrict ki,
    double *restrict acc_re, double *restrict acc_im) {
    for (int64_t b = 0; b < bins; b++) {
        double wr = weight * kr[b], wi = weight * ki[b];
        acc_re[b] += pre[b] * wr - pim[b] * wi;
        acc_im[b] += pre[b] * wi + pim[b] * wr;
    }
}

typedef struct {
    int64_t n, level;
    double weight;
    const int64_t *u_of;
    const TemplateEntry *const *templates;
    const double *prod_re, *prod_im, *sig2_re, *sig2_im;
    double *num_re, *num_im, *den_re, *den_im;
} AccumJob;

static void accum_task(void *argument, int64_t k, int worker) {
    (void)worker;
    AccumJob *job = argument;
    int64_t bins = job->n + 1, u = job->u_of[k];
    const Spectrum *s = &job->templates[k]->spectra[job->level];
    add_spectrum(bins, job->weight, job->prod_re + u * bins, job->prod_im + u * bins, s->re, s->im,
        job->num_re + k * bins, job->num_im + k * bins);
    add_spectrum(bins, job->weight, job->sig2_re + u * bins, job->sig2_im + u * bins, s->square_re,
        s->square_im, job->den_re + k * bins, job->den_im + k * bins);
}

typedef struct {
    int64_t n, count;
    const int64_t *rows, *need;
    Workspace *workspaces;
    const double *num_re, *num_im, *den_re, *den_im;
    Segment *segment;
} IrfftJob;

static void irfft_task(void *argument, int64_t k, int worker) {
    IrfftJob *job = argument;
    Workspace *w = &job->workspaces[worker];
    int64_t n = job->n, bins = n + 1, d = job->rows[k], start = (n - 1) / 2;
    double *num = job->segment->num + d * job->count;
    double *den = job->segment->den + d * job->count;
    irfft(&w->plan, job->num_re + k * bins, job->num_im + k * bins, w->wave);
    for (int64_t j = 0; j < job->count; j++)
        num[j] = w->wave[start + job->need[j]];
    irfft(&w->plan, job->den_re + k * bins, job->den_im + k * bins, w->wave);
    for (int64_t j = 0; j < job->count; j++)
        den[j] = w->wave[start + job->need[j]];
}

typedef struct {
    const WhitenContext *context;
    Matrix transform;
    const Ranking *ranks;
    double duration;
    Workspace *workspaces;
    double *prod_re, *prod_im, *sig2_re, *sig2_im;
} SingleLevelJob;

static void single_level_task(void *argument, int64_t level, int worker) {
    SingleLevelJob *job = argument;
    Workspace *w = &job->workspaces[worker];
    int64_t n = job->transform.n, bins = n + 1;
    const double *x = matrix_row(job->transform, level);
    int64_t win = window_points(job->duration, level, job->context->exposure);
    const Ranking *ranks = win < MAD_WINDOW ? &job->ranks[level] : NULL;
    mad_weights(x, n, win, ranks, w->sig2);
    for (int64_t j = 0; j < n; j++)
        w->product[j] = w->sig2[j] * x[j];
    rfft(&w->plan, w->product, n, job->prod_re + level * bins, job->prod_im + level * bins);
    rfft(&w->plan, w->sig2, n, job->sig2_re + level * bins, job->sig2_im + level * bins);
}

static void whiten_single_row(const WhitenContext *context, Matrix transform, const Ranking *ranks,
    const TemplateEntry *e, int64_t d, const int64_t *need, Workspace *workspaces, Segment *s) {
    int64_t n = transform.n, bins = n + 1, levels = transform.rows;
    double *prod_re = buffer(levels * bins), *prod_im = buffer(levels * bins);
    double *sig2_re = buffer(levels * bins), *sig2_im = buffer(levels * bins);
    SingleLevelJob job = {context, transform, ranks, context->tdurs.v[d], workspaces, prod_re,
        prod_im, sig2_re, sig2_im};
    parallel_run((int)(levels > 1 ? levels - 1 : 0), levels, single_level_task, &job);
    double *num_re = kx_zalloc(sizeof(double) * (size_t)bins);
    double *num_im = kx_zalloc(sizeof(double) * (size_t)bins);
    double *den_re = kx_zalloc(sizeof(double) * (size_t)bins);
    double *den_im = kx_zalloc(sizeof(double) * (size_t)bins);
    for (int64_t level = 0; level < levels; level++) {
        double weight = ldexp(1.0, -(int)(level + 1 < levels ? level + 1 : levels - 1));
        const Spectrum *sp = &e->spectra[level];
        add_spectrum(bins, weight, prod_re + level * bins, prod_im + level * bins, sp->re, sp->im,
            num_re, num_im);
        add_spectrum(bins, weight, sig2_re + level * bins, sig2_im + level * bins, sp->square_re,
            sp->square_im, den_re, den_im);
    }
    IrfftJob ij = {n, s->count, &d, need, workspaces, num_re, num_im, den_re, den_im, s};
    irfft_task(&ij, 0, 0);
}

static int64_t dedup_level(const WhitenContext *context, int64_t n, int64_t level,
    const int64_t *rows, int64_t active, UniqueWindow *unique, int64_t *u_of) {
    int64_t u_count = 0;
    for (int64_t k = 0; k < active; k++) {
        int64_t win = window_points(context->tdurs.v[rows[k]], level, context->exposure);
        int64_t key = mad_window_key(n, win);
        int64_t found = -1;
        for (int64_t u = 0; u < u_count; u++)
            if (unique[u].key == key) {
                found = u;
                break;
            }
        if (found < 0) {
            found = u_count++;
            unique[found] = (UniqueWindow){win, key};
        }
        u_of[k] = found;
    }
    return u_count;
}

static void whiten_multi_row(const WhitenContext *context, Matrix transform, const Ranking *ranks,
    const TemplateEntry *const *templates, const int64_t *rows, int64_t active, const int64_t *need,
    Workspace *workspaces, Segment *s) {
    int64_t n = transform.n, bins = n + 1, levels = transform.rows;
    double *num_re = kx_zalloc(sizeof(double) * (size_t)(active * bins));
    double *num_im = kx_zalloc(sizeof(double) * (size_t)(active * bins));
    double *den_re = kx_zalloc(sizeof(double) * (size_t)(active * bins));
    double *den_im = kx_zalloc(sizeof(double) * (size_t)(active * bins));
    double *prod_re = buffer(active * bins), *prod_im = buffer(active * bins);
    double *sig2_re = buffer(active * bins), *sig2_im = buffer(active * bins);
    UniqueWindow *unique = kx_alloc(sizeof(UniqueWindow) * (size_t)active);
    int64_t *u_of = kx_alloc(sizeof(int64_t) * (size_t)active);
    for (int64_t level = 0; level < levels; level++) {
        int64_t u_count = dedup_level(context, n, level, rows, active, unique, u_of);
        UniqueJob uj = {
            transform, ranks, level, unique, workspaces, prod_re, prod_im, sig2_re, sig2_im};
        parallel_run((int)(u_count > 1 ? u_count - 1 : 0), u_count, unique_task, &uj);
        double weight = ldexp(1.0, -(int)(level + 1 < levels ? level + 1 : levels - 1));
        AccumJob aj = {n, level, weight, u_of, templates, prod_re, prod_im, sig2_re, sig2_im,
            num_re, num_im, den_re, den_im};
        parallel_run((int)(active > 1 ? active - 1 : 0), active, accum_task, &aj);
    }
    IrfftJob ij = {n, s->count, rows, need, workspaces, num_re, num_im, den_re, den_im, s};
    parallel_run((int)(active > 1 ? active - 1 : 0), active, irfft_task, &ij);
}

static bool whiten_gpu_rows(const WhitenContext *context, const FftPlan *plan, Matrix transform,
    const TemplateEntry *const *templates, const int64_t *rows, int64_t active, const int64_t *need,
    Segment *s) {
    int64_t n = transform.n, levels = transform.rows;
    if (!gpu_available() || n < 256 || n > GPU_MAD_MAX_N || active <= 0)
        return false;
    int64_t *level_off = kx_alloc(sizeof(int64_t) * (size_t)(levels + 1));
    int64_t *u_of = kx_alloc(sizeof(int64_t) * (size_t)(levels * active));
    int64_t *u_level = kx_alloc(sizeof(int64_t) * (size_t)(levels * active));
    int64_t *u_window = kx_alloc(sizeof(int64_t) * (size_t)(levels * active));
    UniqueWindow *unique = kx_alloc(sizeof(UniqueWindow) * (size_t)active);
    int64_t total_u = 0;
    for (int64_t l = 0; l < levels; l++) {
        level_off[l] = total_u;
        int64_t u_count = dedup_level(context, n, l, rows, active, unique, u_of + l * active);
        for (int64_t u = 0; u < u_count; u++) {
            if (unique[u].window < 2)
                return false;
            u_level[total_u] = l;
            u_window[total_u] = unique[u].window;
            total_u++;
        }
    }
    level_off[levels] = total_u;
    if (total_u * n > (int64_t)(32 << 20))
        return false;

    uint64_t *tpl_ids = kx_alloc(sizeof(uint64_t) * (size_t)active);
    const double **tpl_re = kx_alloc(sizeof(double *) * (size_t)active);
    const double **tpl_im = kx_alloc(sizeof(double *) * (size_t)active);
    const double **tpl_sq_re = kx_alloc(sizeof(double *) * (size_t)active);
    const double **tpl_sq_im = kx_alloc(sizeof(double *) * (size_t)active);
    for (int64_t k = 0; k < active; k++) {
        tpl_ids[k] = templates[k]->id;
        tpl_re[k] = templates[k]->spec_re;
        tpl_im[k] = templates[k]->spec_im;
        tpl_sq_re[k] = templates[k]->spec_sq_re;
        tpl_sq_im[k] = templates[k]->spec_sq_im;
    }
    GpuFftTables tables = gpu_tables(plan);
    GpuWhitenJob gj = {&tables, n, levels, active, s->count, need, transform.v, tpl_ids, tpl_re,
        tpl_im, tpl_sq_re, tpl_sq_im, total_u, level_off, u_of, u_level, u_window};
    double *num_compact = buffer(active * s->count);
    double *den_compact = buffer(active * s->count);
    parallel_leave();
    bool ok = gpu_whiten_segment(&gj, num_compact, den_compact);
    parallel_enter();
    gpu_tally(GPU_WHITEN, ok);
    if (!ok)
        return false;
    for (int64_t k = 0; k < active; k++) {
        int64_t d = rows[k];
        memcpy(
            s->num + d * s->count, num_compact + k * s->count, sizeof(double) * (size_t)s->count);
        memcpy(
            s->den + d * s->count, den_compact + k * s->count, sizeof(double) * (size_t)s->count);
    }
    return true;
}

static void whiten_segment(
    WhitenContext *context, Vec time, Vec flux, const bool *mask, const bool *active, Segment *s) {
    int64_t rows = context->tdurs.n, n = s->end - s->begin;
    Vec t = vec_new(n), f = vec_new(n);
    s->count = 0;
    for (int64_t i = s->begin; i < s->end; i++) {
        if (!mask[i])
            continue;
        t.v[s->count] = time.v[i];
        f.v[s->count++] = flux.v[i];
    }
    if (s->count == 0)
        return;
    t.n = f.n = s->count;
    Padded padded =
        pad_series_len(t, baseline(f), context->exposure, padding_minimum(context), &s->raw_len);
    s->padded_n = padded.flux.n;
    s->num = kx_zalloc(sizeof(double) * (size_t)(rows * s->count));
    s->den = kx_alloc(sizeof(double) * (size_t)(rows * s->count));
    for (int64_t i = 0; i < rows * s->count; i++)
        s->den[i] = 1.0;
    int64_t *active_rows = kx_alloc(sizeof(int64_t) * (size_t)rows), active_count = 0;
    for (int64_t d = 0; d < rows; d++)
        if (active[d])
            active_rows[active_count++] = d;
    int64_t want = active_count > 16 ? active_count : 16;
    WorkspacePool *pool = pool_for(context, padded.flux.n, want);
    const TemplateEntry **templates =
        kx_alloc(sizeof(TemplateEntry *) * (size_t)(active_count > 0 ? active_count : 1));
    for (int64_t k = 0; k < active_count; k++)
        templates[k] = template_entry(context, active_rows[k], padded.flux.n, &pool->plan);
    ArenaMark mark = kx_mark();
    for (int64_t i = 0; i < padded.flux.n; i++)
        padded.flux.v[i] -= 1.0;
    Matrix transform = ocwt(padded.flux.v, padded.flux.n);
    int64_t *need = kx_alloc(sizeof(int64_t) * (size_t)s->count);
    for (int64_t i = 0, m = 0; i < padded.keep.n; i++)
        if (padded.keep.v[i])
            need[m++] = i;
    if (!whiten_gpu_rows(
            context, &pool->plan, transform, templates, active_rows, active_count, need, s)) {
        const Ranking *ranks = level_rankings(context, transform, active_rows, active_count);
        if (active_count == 1)
            whiten_single_row(
                context, transform, ranks, templates[0], active_rows[0], need, pool->items, s);
        else if (active_count > 1)
            whiten_multi_row(context, transform, ranks, templates, active_rows, active_count, need,
                pool->items, s);
    }
    kx_release(mark);
    s->usable = finite_segment(s, rows);
}

static int64_t segment_starts(Vec time, int64_t *starts) {
    int64_t count = 1;
    starts[0] = 0;
    for (int64_t gap = 0; gap + 1 < time.n; gap++) {
        if (!(time.v[gap + 1] - time.v[gap] > GAP_DAYS))
            continue;
        if (time.v[gap + 1] - time.v[gap] > LONG_GAP_DAYS)
            starts[count++] = gap + 1;
        else if (time.v[gap] - time.v[starts[count - 1]] > SECTOR_DAYS)
            starts[count++] = gap;
    }
    return count;
}

static void unit_spread(const WhitenContext *context, Whitened *out) {
    for (int64_t d = 0; d < out->rows; d++) {
        if (context->tdurs.v[d] < SHORTEST_DAYS)
            continue;
        double *ses = out->ses + d * out->n, *num = out->num + d * out->n;
        double center = median_of(ses, out->n);
        Vec deviation = vec_new(out->n);
        for (int64_t j = 0; j < out->n; j++)
            deviation.v[j] = fabs(ses[j] - center);
        double spread = 1.4826 * vec_median(deviation);
        if (!(spread > 1.0))
            continue;
        for (int64_t j = 0; j < out->n; j++) {
            ses[j] = ses[j] / spread;
            num[j] = num[j] / spread;
        }
    }
}

static void gather(const Segment *segments, int64_t count, int64_t rows, Whitened *out) {
    out->rows = rows;
    out->n = 0;
    for (int64_t k = 0; k < count; k++)
        out->n += segments[k].usable ? segments[k].count : 0;
    size_t bytes = sizeof(double) * (size_t)(rows * out->n > 0 ? rows * out->n : 1);
    out->num = kx_alloc(bytes);
    out->den = kx_alloc(bytes);
    out->ses = kx_alloc(bytes);
    int64_t offset = 0;
    for (int64_t k = 0; k < count; k++) {
        const Segment *s = &segments[k];
        if (!s->usable)
            continue;
        for (int64_t d = 0; d < rows; d++) {
            memcpy(out->num + d * out->n + offset, s->num + d * s->count,
                sizeof(double) * (size_t)s->count);
            memcpy(out->den + d * out->n + offset, s->den + d * s->count,
                sizeof(double) * (size_t)s->count);
        }
        offset += s->count;
    }
    for (int64_t i = 0; i < rows * out->n; i++)
        out->ses[i] = out->num[i] / sqrt(out->den[i]);
}

static const SegmentEntry *cached_segment(
    const WhitenContext *context, const Segment *s, const bool *mask, uint64_t hash) {
    size_t length = (size_t)(s->end - s->begin);
    for (const SegmentEntry *e = context->segments; e; e = e->next)
        if (e->begin == s->begin && e->end == s->end && e->mask_hash == hash &&
            memcmp(e->mask, mask + s->begin, length) == 0)
            return e;
    return NULL;
}

static bool reuse_shared_segment(
    const WhitenContext *context, const Segment *s, const bool *mask, uint64_t hash, Segment *out) {
    if (!context->shared || context->tdurs.n != 1)
        return false;
    const WhitenContext *shared = context->shared;
    int64_t row = -1;
    for (int64_t d = 0; d < shared->tdurs.n; d++)
        if (shared->tdurs.v[d] == context->tdurs.v[0]) {
            row = d;
            break;
        }
    if (row < 0)
        return false;
    int64_t my_min = padding_minimum(context);
    size_t length = (size_t)(s->end - s->begin);
    for (const SegmentEntry *e = shared->segments; e; e = e->next) {
        if (e->begin != s->begin || e->end != s->end || e->mask_hash != hash || !e->usable ||
            !e->active[row])
            continue;
        if (memcmp(e->mask, mask + s->begin, length) != 0)
            continue;
        int64_t need_n = power_of_two(e->raw_len > my_min ? e->raw_len : my_min);
        if (need_n != e->padded_n)
            continue;
        out->count = e->count;
        out->num = e->num + row * e->count;
        out->den = e->den + row * e->count;
        out->usable = true;
        return true;
    }
    return false;
}

static void remember_segment(
    WhitenContext *context, const Segment *s, const bool *mask, uint64_t hash, const bool *active) {
    SegmentEntry *e = kx_zalloc(sizeof(SegmentEntry));
    size_t length = (size_t)(s->end - s->begin);
    e->begin = s->begin;
    e->end = s->end;
    e->count = s->count;
    e->raw_len = s->raw_len;
    e->padded_n = s->padded_n;
    e->rows = context->tdurs.n;
    e->mask_hash = hash;
    e->mask = kx_alloc(length + 1);
    memcpy(e->mask, mask + s->begin, length);
    e->active = kx_alloc((size_t)context->tdurs.n + 1);
    memcpy(e->active, active, (size_t)context->tdurs.n);
    e->num = s->num;
    e->den = s->den;
    e->usable = s->usable;
    e->next = context->segments;
    context->segments = e;
}

static void segment_result(
    WhitenContext *context, Vec time, Vec flux, const bool *mask, const bool *active, Segment *s) {
    uint64_t hash = hash_mask(mask + s->begin, s->end - s->begin);
    const SegmentEntry *e = cached_segment(context, s, mask, hash);
    if (e) {
        s->count = e->count;
        s->num = e->num;
        s->den = e->den;
        s->usable = e->usable;
        return;
    }
    if (reuse_shared_segment(context, s, mask, hash, s))
        return;
    if (context->store && context->tdurs.n == 1 &&
        context->store->get(context->store->context, s->begin, s->end, context->tdurs.v[0],
            mask + s->begin, hash, &s->count, &s->num, &s->den, &s->usable))
        return;
    whiten_segment(context, time, flux, mask, active, s);
    if (s->count == 0)
        s->usable = false;
    if (context->store && context->tdurs.n == 1)
        context->store->put(context->store->context, s->begin, s->end, context->tdurs.v[0],
            mask + s->begin, hash, s->count, s->num, s->den, s->usable);
    remember_segment(context, s, mask, hash, active);
}

bool whiten(
    WhitenContext *context, Vec time, Vec flux, bool *mask, const bool *active, Whitened *out) {
    int64_t *starts = kx_alloc(sizeof(int64_t) * (size_t)(time.n + 1));
    int64_t count = segment_starts(time, starts);
    Segment *segments = kx_zalloc(sizeof(Segment) * (size_t)count);
    bool any = false;
    for (int64_t k = 0; k < count; k++) {
        segments[k].begin = starts[k];
        segments[k].end = k + 1 < count ? starts[k + 1] : time.n;
        segment_result(context, time, flux, mask, active, &segments[k]);
        any |= segments[k].usable;
    }
    if (!any)
        return false;
    for (int64_t k = 0; k < count; k++) {
        if (segments[k].usable || segments[k].count == 0)
            continue;
        for (int64_t i = segments[k].begin; i < segments[k].end; i++)
            mask[i] = false;
    }
    gather(segments, count, context->tdurs.n, out);
    unit_spread(context, out);
    return true;
}
