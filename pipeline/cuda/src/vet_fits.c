#include "kernels.h"
#include "parallel.h"
#include "vet.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

enum {
    TRAP_COUNT = 7,
    SHAPE_COUNT = 6,
    NTDUR = 3,
};

static const double MIN_FRAC = 0.8;
static const int TRAP_MAP[KERNEL_PARAMS] = {1, 2, 3, 0, 4, 5, 6};
static const int BOX_MAP[KERNEL_PARAMS] = {0, 2, 1, 3, 4, 5, 0};
static const int SPSD_MAP[KERNEL_PARAMS] = {0, 1, 2, 3, 4, 5, 6};
static const int SINE_MAP[KERNEL_PARAMS] = {0, 2, 1, 3, 4, 5, 0};

typedef struct {
    double *x;
    double *y;
    double *err;
    int64_t n;
} Series;

static Series series_new(int64_t n) {
    Series s = {kx_alloc(sizeof(double) * (size_t)(n + 1)),
        kx_alloc(sizeof(double) * (size_t)(n + 1)), kx_alloc(sizeof(double) * (size_t)(n + 1)), 0};
    return s;
}

static void series_push(Series *s, double x, double y, double err) {
    s->x[s->n] = x;
    s->y[s->n] = y;
    s->err[s->n++] = err;
}

static FitResult kernel_fit(KernelKind kind, const int *map, const Series *s,
    const FitParameter *params, int count, FitMethod method, FitReduce reduce) {
    KernelFit k = {
        kind, s->n, s->x, s->y, s->err, kind == KERNEL_BOX || kind == KERNEL_SINE ? 6 : 7, {0}};
    memcpy(k.map, map, sizeof(k.map));
    FitProblem problem = {count, params, s->n, kernel_residual, &k, method, reduce, 0};
    FitResult result = fit_minimize(&problem);
    fit_require(&result);
    return result;
}

static void carry(FitParameter *params, const FitResult *result, int count) {
    for (int k = 0; k < count; k++)
        params[k].value = result->values[k];
}

static double depth_error(const FitResult *r) { return r->covariance ? r->stderror[1] : NAN; }

typedef struct {
    const Series *series[2];
    const FitParameter *params;
    double depth[2];
    double error[2];
    bool failed[2];
    char message[2][512];
} HalfFits;

static void half_task(void *context, int64_t index, int worker) {
    (void)worker;
    HalfFits *job = context;
    Scope *scope = kx_scope();
    jmp_buf here;
    jmp_buf *saved = scope->fail;
    scope->fail = &here;
    if (setjmp(here) == 0) {
        FitResult r = kernel_fit(KERNEL_TRAP, TRAP_MAP, job->series[index], job->params, TRAP_COUNT,
            FIT_LEASTSQ, REDUCE_NEGLOGCAUCHY);
        job->depth[index] = r.values[1];
        job->error[index] = depth_error(&r);
    } else {
        job->failed[index] = true;
        snprintf(job->message[index], sizeof(job->message[index]), "%s", scope->message);
    }
    scope->fail = saved;
}

void odd_even_depths(const Vetter *v, int64_t index, const bool *previous, Metrics *out) {
    (void)previous;
    const Tce *t = &v->refined[index];
    double period = t->period, width = t->tdur;
    int64_t n = v->time.n;
    Series both = series_new(n), odd = series_new(n), even = series_new(n);
    for (int64_t i = 0; i < n; i++) {
        double phase = pymod(v->time.v[i] - t->t0 + period / 4, 2 * period);
        series_push(&both, pymod(phase, period), v->flux.v[i], v->error.v[i]);
        if (phase < period)
            series_push(&odd, phase, v->flux.v[i], v->error.v[i]);
        else
            series_push(&even, phase - period, v->flux.v[i], v->error.v[i]);
    }
    kx_require(odd.n > 4 && even.n > 4, "Odd or even transits hold too few cadences to compare");
    FitParameter params[TRAP_COUNT] = {
        {0.25 * period, 0.2 * period, 0.3 * period, true},
        {1e-3, 1e-6, 0.99, true},
        {1e3, 100.0, 1e4, true},
        {width, 0.2 * width, 5 * width, true},
        {1.0, -INFINITY, INFINITY, true},
        {0.0, -INFINITY, INFINITY, false},
        {0.0, -INFINITY, INFINITY, false},
    };
    FitResult init = kernel_fit(
        KERNEL_TRAP, TRAP_MAP, &both, params, TRAP_COUNT, FIT_LBFGSB, REDUCE_NEGLOGCAUCHY);
    carry(params, &init, TRAP_COUNT);
    FitResult joint = kernel_fit(
        KERNEL_TRAP, TRAP_MAP, &both, params, TRAP_COUNT, FIT_LEASTSQ, REDUCE_NEGLOGCAUCHY);
    carry(params, &joint, TRAP_COUNT);
    params[2].vary = false;
    HalfFits halves = {{&even, &odd}, params, {0}, {0}, {false}, {{0}}};
    parallel_run(1, 2, half_task, &halves);
    for (int k = 0; k < 2; k++)
        if (halves.failed[k])
            kx_fail("%s", halves.message[k]);
    double even_err = halves.error[0], odd_err = halves.error[1];
    double even_depth = halves.depth[0], odd_depth = halves.depth[1];
    double stat = fabs(odd_depth - even_depth) / sqrt(even_err * even_err + odd_err * odd_err);
    metric_number(out, "odd_even_depth_stat", stat);
    metric_number(out, "odd_depth", odd_depth);
    metric_number(out, "even_depth", even_depth);
    metric_number(out, "odd_depth_err", odd_err);
    metric_number(out, "even_depth_err", even_err);
}

typedef struct {
    FitParameter box[SHAPE_COUNT];
    FitParameter ramp[TRAP_COUNT];
    FitParameter spsd[TRAP_COUNT];
    FitParameter sine[SHAPE_COUNT];
} Shapes;

static Shapes shapes_for(double center, double tdur, double depth) {
    Shapes s = {
        {{depth, 0.0, INFINITY, true}, {0.0, -2 * tdur, 2 * tdur, true},
            {tdur * 0.75, 0.5 * tdur, 2 * tdur, true}, {center, -INFINITY, INFINITY, true},
            {0.0, -INFINITY, INFINITY, true}, {0.0, -INFINITY, INFINITY, true}},
        {{depth * 2.0, 0.0, 1.0, true}, {2.0, 1.0, 100.0, true}, {-tdur / 4.0, -tdur, tdur, true},
            {tdur, 0.0, 4 * tdur, true}, {center, -INFINITY, INFINITY, true},
            {0.0, -INFINITY, INFINITY, true}, {0.0, -INFINITY, INFINITY, true}},
        {{depth * 2.0, 0.0, 1.0, true}, {2.0, 1.0, 100.0, true}, {-tdur / 4.0, -tdur, tdur, true},
            {tdur, 0.0, 2 * tdur, true}, {center, -INFINITY, INFINITY, true},
            {0.0, -INFINITY, INFINITY, true}, {0.0, -INFINITY, INFINITY, true}},
        {{depth * 2.0, 0.0, 1.0, true}, {0.0, -tdur, tdur, true},
            {tdur / 4.0, tdur / 8.0, 2 * tdur, true}, {center, -INFINITY, INFINITY, true},
            {0.0, -INFINITY, INFINITY, true}, {0.0, -INFINITY, INFINITY, true}},
    };
    return s;
}

typedef struct {
    double *ramp;
    double *spsd;
    double *sine;
    int64_t good;
    int64_t transits;
    double frac;
} Morphology;

static double shape_bic(
    KernelKind kind, const int *map, const Series *s, const FitParameter *params, int count) {
    FitResult r = kernel_fit(kind, map, s, params, count, FIT_LBFGSB, REDUCE_CHISQUARE);
    return r.bic;
}

typedef struct {
    const Series *events;
    const Shapes *shapes;
    double *ramp;
    double *spsd;
    double *sine;
} MorphJob;

static void fit_event_task(void *argument, int64_t k, int worker) {
    (void)worker;
    MorphJob *job = argument;
    const Series *event = &job->events[k];
    ArenaMark mark = kx_mark();
    Series flipped = *event;
    flipped.x = kx_alloc(sizeof(double) * (size_t)(event->n + 1));
    for (int64_t i = 0; i < event->n; i++)
        flipped.x[i] = -1 * event->x[i];
    double box = shape_bic(KERNEL_BOX, BOX_MAP, event, job->shapes->box, SHAPE_COUNT);
    double ramp = shape_bic(KERNEL_SPSD, SPSD_MAP, &flipped, job->shapes->ramp, TRAP_COUNT);
    double spsd = shape_bic(KERNEL_SPSD, SPSD_MAP, event, job->shapes->spsd, TRAP_COUNT);
    double sine = shape_bic(KERNEL_SINE, SINE_MAP, event, job->shapes->sine, SHAPE_COUNT);
    job->ramp[k] = (box - ramp) / 2.0;
    job->spsd[k] = (box - spsd) / 2.0;
    job->sine[k] = (box - sine) / 2.0;
    kx_release(mark);
}

static bool ascending_finite(const Series *s) {
    for (int64_t i = 0; i < s->n; i++)
        if (!isfinite(s->x[i]) || (i && s->x[i] < s->x[i - 1]))
            return false;
    return true;
}

static void cut_event(
    const Series *s, bool ordered, double tn, double t_min, double t_max, Series *event) {
    event->n = 0;
    if (ordered && t_min <= t_max) {
        int64_t to = search_left(s->x, s->n, t_max);
        for (int64_t i = search_right(s->x, s->n, t_min); i < to; i++)
            series_push(event, s->x[i] - tn, s->y[i], s->err[i]);
        return;
    }
    for (int64_t i = 0; i < s->n; i++)
        if (s->x[i] > t_min && s->x[i] < t_max)
            series_push(event, s->x[i] - tn, s->y[i], s->err[i]);
}

static Series series_clone(const Series *src) {
    Series dst = series_new(src->n);
    dst.n = src->n;
    memcpy(dst.x, src->x, sizeof(double) * (size_t)src->n);
    memcpy(dst.y, src->y, sizeof(double) * (size_t)src->n);
    memcpy(dst.err, src->err, sizeof(double) * (size_t)src->n);
    return dst;
}

static Morphology morphology(
    const Series *s, double period, double t0, double tdur, double depth, double texp) {
    Shapes shapes = shapes_for(median_of(s->y, s->n), tdur, depth);
    double reach = (vec_max((Vec){s->x, s->n}) - t0) / period;
    int64_t capacity = reach > 0 ? (int64_t)reach + 3 : 1;
    Morphology m = {kx_alloc(sizeof(double) * (size_t)capacity),
        kx_alloc(sizeof(double) * (size_t)capacity), kx_alloc(sizeof(double) * (size_t)capacity), 0,
        0, 0.0};
    Series *events = kx_alloc(sizeof(Series) * (size_t)capacity);
    double tn = t0, t_maximum = vec_max((Vec){s->x, s->n});
    bool ordered = tn < t_maximum && ascending_finite(s);
    Series event = series_new(s->n);
    double needed = MIN_FRAC * (2 * NTDUR * tdur / texp);
    while (tn < t_maximum) {
        cut_event(s, ordered, tn, tn - NTDUR * tdur, tn + NTDUR * tdur, &event);
        m.transits++;
        tn += period;
        if ((double)event.n < needed)
            continue;
        int64_t count = 0;
        for (int64_t i = 0; i < event.n; i++)
            count += fabs(event.x[i]) < tdur;
        m.frac += (double)count / (2 * tdur / texp);
        events[m.good++] = series_clone(&event);
    }
    MorphJob job = {events, &shapes, m.ramp, m.spsd, m.sine};
    if (m.good > 0)
        parallel_run((int)(m.good > 1 ? m.good - 1 : 0), m.good, fit_event_task, &job);
    return m;
}

static void stats(Metrics *out, const char *prefix, const double *values, int64_t n) {
    Vec v = {(double *)values, n};
    char name[64];
    snprintf(name, sizeof name, "%s_median_bic_stat", prefix);
    metric_number(out, kx_strdup(name), n ? median_of(values, n) : NAN);
    snprintf(name, sizeof name, "%s_min_bic_stat", prefix);
    metric_number(out, kx_strdup(name), n ? vec_min(v) : NAN);
    snprintf(name, sizeof name, "%s_bic_stat", prefix);
    metric_number(out, kx_strdup(name), n ? vec_sum(v) : NAN);
}

static void morphology_metrics(const Morphology *m, int64_t size, Metrics *out) {
    double frac = m->good ? m->frac / (double)m->good : 0.0;
    metric_integer(out, "num_transits", m->transits);
    metric_integer(out, "num_good_transits", m->good);
    metric_number(out, "frac_points_in_tran", m->good && size ? frac / (double)size : frac);
    stats(out, "ramp", m->ramp, m->good);
    stats(out, "spsd", m->spsd, m->good);
    stats(out, "sine", m->sine, m->good);
}

static int64_t grouped(const Vetter *v, const Tce *t, Series *s) {
    int64_t n = v->time.n, near_count = 0;
    double *epoch = kx_alloc(sizeof(double) * (size_t)(n + 1));
    double *local = kx_alloc(sizeof(double) * (size_t)(n + 1));
    double *observed = kx_alloc(sizeof(double) * (size_t)(n + 1));
    int64_t *near = kx_alloc(sizeof(int64_t) * (size_t)(n + 1));
    for (int64_t i = 0; i < n; i++) {
        epoch[i] = rint((v->time.v[i] - t->t0) / t->period);
        local[i] = v->time.v[i] - (t->t0 + epoch[i] * t->period);
        if (fabs(local[i]) < NTDUR * t->tdur) {
            observed[near_count] = epoch[i];
            near[near_count++] = i;
        }
    }
    if (!near_count)
        return 0;
    sort_doubles(observed, near_count);
    int64_t unique = 0;
    for (int64_t k = 0; k < near_count; k++)
        if (!unique || observed[k] != observed[unique - 1])
            observed[unique++] = observed[k];
    int64_t size = (int64_t)ceil((double)unique / (double)v->groups);
    double *pseudo = kx_alloc(sizeof(double) * (size_t)near_count);
    for (int64_t k = 0; k < near_count; k++) {
        int64_t i = near[k];
        int64_t group = search_left(observed, unique, epoch[i]) / size;
        pseudo[k] = t->t0 + (double)group * t->period + local[i];
    }
    int64_t *order = kx_alloc(sizeof(int64_t) * (size_t)near_count);
    argsort_stable(pseudo, near_count, order);
    *s = series_new(near_count);
    for (int64_t k = 0; k < near_count; k++)
        series_push(s, pseudo[order[k]], v->flux.v[near[order[k]]], v->error.v[near[order[k]]]);
    return size;
}

static int64_t count_transits(const Series *s, double period, double t0) {
    if (!(period > 0.0) || s->n <= 0)
        return 0;
    double tn = t0, t_maximum = vec_max((Vec){s->x, s->n});
    int64_t transits = 0;
    while (tn < t_maximum) {
        transits++;
        tn += period;
    }
    return transits;
}

int64_t local_morphology_transits(const Vetter *v, int64_t index) {
    const Tce *t = &v->refined[index];
    if (!((double)v->time.n * v->exposure / t->period > 100)) {
        Series s = {v->time.v, v->flux.v, v->error.v, v->time.n};
        return count_transits(&s, t->period, t->t0);
    }
    Series s;
    int64_t size = v->groups > 0 ? grouped(v, t, &s) : 0;
    return size ? count_transits(&s, t->period, t->t0) : 0;
}

void local_morphology(const Vetter *v, int64_t index, const bool *previous, Metrics *out) {
    (void)previous;
    const Tce *t = &v->refined[index];
    double texp = v->exposure;
    if (!((double)v->time.n * texp / t->period > 100)) {
        Series s = {v->time.v, v->flux.v, v->error.v, v->time.n};
        Morphology m = morphology(&s, t->period, t->t0, t->tdur, t->mes, texp);
        morphology_metrics(&m, 0, out);
        return;
    }
    Series s;
    int64_t size = v->groups > 0 ? grouped(v, t, &s) : 0;
    if (!size)
        return;
    Morphology m = morphology(&s, t->period, t->t0, t->tdur, t->mes, texp);
    morphology_metrics(&m, size, out);
    metric_integer(out, "morphology_transits_per_group", size);
}
