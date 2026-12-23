#include "detect.h"
#include "parallel.h"
#include "profile.h"

#include "grid.h"
#include "transit.h"
#include "whiten.h"

#include <math.h>
#include <string.h>

enum {
    MIN_SEARCH_CADENCES = 100,
    REFINED = 64,
    PERIOD_STEPS = 10,
    EPOCH_STEPS = 6,
    REPEAT_PASSES = 1
};
static const double SCREEN_THRESHOLD = 6.6;
static const double HARMONIC_TOLERANCE = 1e-4;
static const double REPEAT_TOLERANCE = 5e-4;
static const double FRACTION_TOLERANCE = 5e-5;

typedef struct {
    int64_t count, capacity;
    Tce *rows;
} TceList;

typedef struct {
    double centre, width;
} MaskedEvent;

typedef struct {
    int64_t count, capacity;
    MaskedEvent *rows;
} EventList;

typedef struct {
    const Detection *d;
    const DetectConfig *config;
    WhitenContext whiten;
    SearchGrid grid;
    bool *active;
    bool *tce_mask;
    EventList events;
    const char *degenerate;
} Search;

static void tce_push(TceList *list, Tce row) {
    if (list->count == list->capacity) {
        int64_t grown = list->capacity ? list->capacity * 2 : 16;
        list->rows =
            kx_grow(list->rows, sizeof(Tce) * (size_t)list->capacity, sizeof(Tce) * (size_t)grown);
        list->capacity = grown;
    }
    list->rows[list->count++] = row;
}

static void event_push(EventList *list, MaskedEvent row) {
    if (list->count == list->capacity) {
        int64_t grown = list->capacity ? list->capacity * 2 : 16;
        list->rows = kx_grow(list->rows, sizeof(MaskedEvent) * (size_t)list->capacity,
            sizeof(MaskedEvent) * (size_t)grown);
        list->capacity = grown;
    }
    list->rows[list->count++] = row;
}

typedef struct {
    FoldInput series;
    double t0;
    Vec mask_time;
} Whitening;

static Vec selected(Vec x, const bool *mask) {
    Vec y = vec_new(x.n);
    int64_t m = 0;
    for (int64_t i = 0; i < x.n; i++)
        if (mask[i])
            y.v[m++] = x.v[i];
    y.n = m;
    return y;
}

static bool whiten_pass(Search *s, bool *mask, Whitening *out) {
    Whitened w;
    if (!whiten(&s->whiten, s->d->time, s->d->flux, mask, s->active, &w)) {
        s->degenerate = "No segment whitens: every one is degenerate";
        return false;
    }
    out->mask_time = selected(s->d->time, mask);
    if (out->mask_time.n < MIN_SEARCH_CADENCES) {
        s->degenerate = kx_format("%lld cadences whiten; %d are needed",
            (long long)out->mask_time.n, MIN_SEARCH_CADENCES);
        return false;
    }
    out->t0 = vec_min(out->mask_time);
    double *t = kx_alloc(sizeof(double) * (size_t)out->mask_time.n);
    for (int64_t i = 0; i < out->mask_time.n; i++)
        t[i] = out->mask_time.v[i] - out->t0;
    out->series = (FoldInput){out->mask_time.n, t, w.rows, w.num, w.den};
    return true;
}

typedef struct {
    int64_t count;
    int64_t *index;
    Vec period, mes, t0, tdur;
    int32_t *nbins, *rows, *bins;
} Winners;

static Winners collect_winners(const Search *s, const Whitening *w, const FoldResult *fold) {
    Winners out = {0};
    int64_t n = s->grid.count;
    out.index = kx_alloc(sizeof(int64_t) * (size_t)(n + 1));
    for (int64_t i = 0; i < n; i++)
        if (fold->dur[i] >= 0)
            out.index[out.count++] = i;
    int64_t m = out.count;
    out.period = vec_new(m), out.mes = vec_new(m), out.t0 = vec_new(m), out.tdur = vec_new(m);
    out.nbins = kx_alloc(sizeof(int32_t) * (size_t)(m + 1));
    out.rows = kx_alloc(sizeof(int32_t) * (size_t)(m + 1));
    out.bins = kx_alloc(sizeof(int32_t) * (size_t)(m + 1));
    for (int64_t k = 0; k < m; k++) {
        int64_t i = out.index[k];
        double p = s->grid.period[i];
        out.period.v[k] = p;
        out.mes.v[k] = fold->mes[i];
        out.t0.v[k] = w->t0 + (fold->bin[i] + 0.5) * (p / s->grid.nbins[i]);
        out.tdur.v[k] = s->d->tdurs.v[fold->dur[i]];
        out.nbins[k] = s->grid.nbins[i];
        out.rows[k] = fold->dur[i];
        out.bins[k] = fold->bin[i];
    }
    return out;
}

static int64_t clean_survivors(
    const Search *s, const Whitening *w, const TimeTable *table, const Winners *win, int64_t *out) {
    const double *t = w->series.t;
    int64_t n = w->series.n;
    CleanInput in = {win->period, win->mes, win->t0, win->tdur, w->t0 + 0.5 * t[n - 1], t[n - 1],
        &w->series, table, win->nbins, win->rows, win->bins,
        expected_maxima((int64_t)(t[n - 1] / vec_min(win->period)) + 2), s->config->mes_threshold};
    Mask kept = vetted_clean(&in);
    int64_t count = 0;
    for (int64_t k = 0; k < win->count; k++)
        if (kept.v[k])
            out[count++] = k;
    if (count <= REFINED)
        return count;
    Vec mes = vec_new(count);
    for (int64_t k = 0; k < count; k++)
        mes.v[k] = win->mes.v[out[k]];
    int64_t *order = kx_alloc(sizeof(int64_t) * (size_t)count);
    argsort_descending_stable(mes.v, count, order);
    bool *chosen = kx_zalloc((size_t)count);
    for (int64_t k = 0; k < REFINED; k++)
        chosen[order[k]] = true;
    int64_t m = 0;
    for (int64_t k = 0; k < count; k++)
        if (chosen[k])
            out[m++] = out[k];
    return m;
}

static double neighbour_step(const SearchGrid *g, int64_t index) {
    int64_t lo = index > 0 ? index - 1 : 0, hi = index + 2 < g->count ? index + 2 : g->count;
    if (hi - lo < 2)
        return 0.0;
    double sum = 0.0;
    for (int64_t i = lo; i + 1 < hi; i++)
        sum += fabs(g->period[i + 1] - g->period[i]);
    return sum / (double)(hi - lo - 1);
}

typedef struct {
    const Search *s;
    const Whitening *w;
    const TimeTable *table;
    const FoldResult *fold;
    const int64_t *index;
    const bool *use;
    Refined *refined;
    bool *kept;
} RefineJob;

static bool refined_epoch(const Search *s, const Whitening *w, const TimeTable *table,
    const FoldResult *fold, int64_t index, const bool *use, Refined *out) {
    const SearchGrid *g = &s->grid;
    const FoldInput *series = &w->series;
    double texp = s->whiten.exposure, threshold = s->config->mes_threshold;
    int64_t transits = (int64_t)s->config->min_transits;
    double p = g->period[index], phase = (fold->bin[index] + 0.5) * (p / g->nbins[index]);
    Refined r = refine(series, table, use, p, neighbour_step(g, index), PERIOD_STEPS,
        mid_epoch(series->t, series->n, p, phase), texp, EPOCH_STEPS, g->lo[index], g->hi[index],
        transits);
    if (!isfinite(r.mes))
        r = (Refined){fold->mes[index], p, phase, fold->dur[index], 0};
    if (r.mes < threshold)
        return false;
    *out = strongest_alias(series, table, use, g, texp, transits, r);
    return true;
}

static void refine_task(void *argument, int64_t k, int worker) {
    (void)worker;
    RefineJob *job = argument;
    job->kept[k] = refined_epoch(
        job->s, job->w, job->table, job->fold, job->index[k], job->use, &job->refined[k]);
}

static bool accepted_candidate(
    Search *s, const Whitening *w, const Refined *r, const bool *use, Tce *row) {
    double texp = s->whiten.exposure, threshold = s->config->mes_threshold;
    int64_t transits = (int64_t)s->config->min_transits;
    double *centres = kx_alloc(sizeof(double) * (size_t)(transits + 1));
    int64_t carried = carrying_events(&w->series, use, r, texp, threshold, transits, centres);
    for (int64_t i = 0; i < carried; i++)
        event_push(&s->events, (MaskedEvent){w->t0 + centres[i], s->d->tdurs.v[r->row]});
    if (carried)
        return false;
    *row = (Tce){
        0.0, r->period, r->mes, w->t0 + first_epoch(r->period, r->epoch), s->d->tdurs.v[r->row]};
    return true;
}

static TceList epoch_candidates(Search *s, const Whitening *w, const FoldResult *fold) {
    TceList rows = {0};
    Winners win = collect_winners(s, w, fold);
    if (win.count == 0)
        return rows;
    TimeTable table = time_table_new(w->series.t, w->series.n);
    int64_t *survivors = kx_alloc(sizeof(int64_t) * (size_t)win.count);
    int64_t count = clean_survivors(s, w, &table, &win, survivors);
    bool *use = kx_alloc((size_t)w->series.n);
    memset(use, 1, (size_t)w->series.n);
    int64_t *index = kx_alloc(sizeof(int64_t) * (size_t)(count + 1));
    for (int64_t k = 0; k < count; k++)
        index[k] = win.index[survivors[k]];
    RefineJob job = {s, w, &table, fold, index, use,
        kx_alloc(sizeof(Refined) * (size_t)(count + 1)), kx_zalloc((size_t)(count + 1))};
    parallel_run((int)(count > 1 ? count - 1 : 0), count, refine_task, &job);
    for (int64_t k = 0; k < count; k++) {
        Tce row;
        if (job.kept[k] && accepted_candidate(s, w, &job.refined[k], use, &row))
            tce_push(&rows, row);
    }
    return rows;
}

static bool search_pass(Search *s, bool use_tce_mask, TceList *out) {
    int64_t n = s->d->time.n;
    bool *mask = kx_alloc((size_t)n);
    for (int64_t i = 0; i < n; i++)
        mask[i] = !use_tce_mask || s->tce_mask[i];
    s->events.count = 0;
    Whitening w;
    double start = profile_now();
    bool whitened = whiten_pass(s, mask, &w);
    profile_add(PROFILE_WHITEN, start);
    if (!whitened)
        return false;
    double screen = fmin(SCREEN_THRESHOLD, s->config->mes_threshold);
    FoldResult fold = fold_search(&w.series, &s->grid, s->config->min_transits, screen);
    start = profile_now();
    *out = epoch_candidates(s, &w, &fold);
    profile_add(PROFILE_CANDIDATES, start);
    start = profile_now();
    out->count = check_others(
        out->rows, out->count, w.mask_time, &w.series, s->d->tdurs, s->config->mes_threshold);
    profile_add(PROFILE_OTHERS, start);
    return true;
}

static void apply_transit_mask(Search *s, const Tce *tce) {
    for (int64_t i = 0; i < s->d->time.n; i++) {
        double t = s->d->time.v[i];
        double fold = tce->period < 0
            ? t - tce->t0
            : pymod(t - tce->t0 + tce->period / 2.0, tce->period) - tce->period / 2.0;
        s->tce_mask[i] = s->tce_mask[i] && fabs(fold) > tce->tdur;
    }
}

static Tce *sorted_by_mes_descending(const Tce *rows, int64_t count) {
    Vec mes = vec_new(count);
    for (int64_t i = 0; i < count; i++)
        mes.v[i] = rows[i].mes;
    int64_t *order = kx_alloc(sizeof(int64_t) * (size_t)(count + 1));
    argsort_descending_stable(mes.v, count, order);
    Tce *sorted = kx_alloc(sizeof(Tce) * (size_t)(count + 1));
    for (int64_t i = 0; i < count; i++)
        sorted[i] = rows[order[i]];
    return sorted;
}

static bool harmonic_of(const Vec *known_periods, double p, double tolerance) {
    for (int64_t k = 0; k < known_periods->n; k++) {
        double a = pymod(known_periods->v[k] / p, 1.0), b = pymod(p / known_periods->v[k], 1.0);
        if (a < tolerance || b < tolerance)
            return true;
        if (1.0 - a < tolerance || 1.0 - b < tolerance)
            return true;
    }
    return false;
}

static int64_t drop_same_epoch(Tce *rows, const bool *drop, int64_t count) {
    int64_t kept = 0;
    for (int64_t i = 0; i < count; i++)
        if (!drop[i])
            rows[kept++] = rows[i];
    bool *same = kx_zalloc((size_t)(kept + 1));
    for (int64_t i = 1; i < kept; i++)
        for (int64_t k = 0; k < i; k++)
            if (fabs(rows[k].t0 - rows[i].t0) < 2 * rows[i].tdur)
                same[i] = true;
    int64_t out = 0;
    for (int64_t i = 0; i < kept; i++)
        if (!same[i])
            rows[out++] = rows[i];
    return out;
}

static bool near_epoch(const TceList *known, const Tce *tce) {
    for (int64_t k = 0; k < known->count; k++)
        if (fabs(known->rows[k].t0 - tce->t0) < 2.0 * tce->tdur)
            return true;
    return false;
}

static bool same_period(const TceList *known, double p, double tolerance) {
    for (int64_t k = 0; k < known->count; k++)
        if (fabs(known->rows[k].period / p - 1.0) < tolerance)
            return true;
    return false;
}

static int64_t harmonic_filter(TceList *test, const TceList *known, bool repeats) {
    if (!repeats && test->count == 1)
        return 1;
    Tce *sorted = sorted_by_mes_descending(test->rows, test->count);
    bool *drop = kx_zalloc((size_t)(test->count + 1));
    Vec periods = vec_new(known->count + test->count);
    periods.n = known->count;
    for (int64_t k = 0; k < known->count; k++)
        periods.v[k] = known->rows[k].period;
    double tolerance = repeats ? REPEAT_TOLERANCE : HARMONIC_TOLERANCE;
    for (int64_t i = 0; i < test->count; i++) {
        if (!harmonic_of(&periods, sorted[i].period, tolerance)) {
            periods.v[periods.n++] = sorted[i].period;
            continue;
        }
        bool matched = near_epoch(known, &sorted[i]);
        if (repeats)
            matched = matched || same_period(known, sorted[i].period, tolerance);
        drop[i] = matched;
    }
    test->count = drop_same_epoch(sorted, drop, test->count);
    test->rows = sorted;
    return test->count;
}

static double offset(double a, double b, double spacing) {
    return fabs(pymod(a - b + spacing / 2, spacing) - spacing / 2);
}

static bool repeat_alias(const Tce *tce, const Tce *known, bool same_pass) {
    double ratio = tce->period / known->period, duration = fmax(tce->tdur, known->tdur);
    for (int x = 1; x <= 10; x++) {
        if (fabs(ratio / x - 1.0) < REPEAT_TOLERANCE)
            return true;
        if (x > 1 && fabs(ratio * x - 1.0) < REPEAT_TOLERANCE)
            return !(offset(tce->t0, known->t0, tce->period) < duration) || same_pass;
    }
    double short_p = fmin(tce->period, known->period), long_p = fmax(tce->period, known->period);
    for (int q = 2; q <= 4; q++) {
        double value = q * long_p / short_p, p = rint(value);
        if (q < p && p <= 10 * q && fabs(value - p) < FRACTION_TOLERANCE * p &&
            offset(tce->t0, known->t0, short_p / q) < duration)
            return true;
    }
    return false;
}

static void alias_repeats(const TceList *tces, const TceList *searched, bool *flags) {
    Vec mes = vec_new(tces->count);
    for (int64_t i = 0; i < tces->count; i++)
        mes.v[i] = tces->rows[i].mes;
    int64_t *order = kx_alloc(sizeof(int64_t) * (size_t)(tces->count + 1));
    argsort_descending_stable(mes.v, tces->count, order);
    for (int64_t rank = 0; rank < tces->count; rank++) {
        int64_t i = order[rank];
        bool repeat = false;
        for (int64_t k = 0; k < rank && !repeat; k++)
            repeat = repeat_alias(&tces->rows[i], &tces->rows[order[k]], true);
        for (int64_t k = 0; k < searched->count && !repeat; k++)
            repeat = repeat_alias(&tces->rows[i], &searched->rows[k], false);
        if (repeat)
            flags[i] = false;
    }
}

static bool same_row(const Tce *a, const Tce *b) {
    return a->star == b->star && a->period == b->period && a->mes == b->mes && a->t0 == b->t0 &&
        a->tdur == b->tdur;
}

static bool *record_pass(
    Search *s, TceList *tces, int pass, const TceList *searched, const TceList *candidates) {
    if (pass > 1)
        harmonic_filter(tces, searched, false);
    for (int64_t i = 0; i < tces->count; i++)
        apply_transit_mask(s, &tces->rows[i]);
    TceList fresh = {tces->count, tces->count, kx_alloc(sizeof(Tce) * (size_t)(tces->count + 1))};
    memcpy(fresh.rows, tces->rows, sizeof(Tce) * (size_t)tces->count);
    if (pass > 1)
        harmonic_filter(&fresh, candidates, true);
    bool *flags = kx_zalloc((size_t)(tces->count + 1));
    for (int64_t i = 0; i < tces->count; i++)
        for (int64_t k = 0; k < fresh.count && !flags[i]; k++)
            flags[i] = same_row(&tces->rows[i], &fresh.rows[k]);
    alias_repeats(tces, searched, flags);
    return flags;
}

typedef struct {
    TceList candidates, searched;
    bool *is_candidate;
    int64_t flags_count, flags_capacity;
} History;

static void remember(History *h, const TceList *tces, const bool *flags) {
    for (int64_t i = 0; i < tces->count; i++) {
        tce_push(&h->searched, tces->rows[i]);
        if (flags[i])
            tce_push(&h->candidates, tces->rows[i]);
        if (h->flags_count == h->flags_capacity) {
            int64_t grown = h->flags_capacity ? h->flags_capacity * 2 : 16;
            h->is_candidate = kx_grow(h->is_candidate, (size_t)h->flags_capacity, (size_t)grown);
            h->flags_capacity = grown;
        }
        h->is_candidate[h->flags_count++] = flags[i];
    }
}

static void mask_events(Search *s) {
    for (int64_t e = 0; e < s->events.count; e++)
        for (int64_t i = 0; i < s->d->time.n; i++)
            s->tce_mask[i] = s->tce_mask[i] &&
                fabs(s->d->time.v[i] - s->events.rows[e].centre) > s->events.rows[e].width;
}

static bool later_pass(Search *s, TceList *tces) {
    int64_t open = 0;
    for (int64_t i = 0; i < s->d->time.n; i++)
        open += s->tce_mask[i];
    if (open < MIN_SEARCH_CADENCES)
        return false;
    return search_pass(s, true, tces);
}

static int64_t pass_progress(Search *s, History *h, TceList *tces, int n, int *idle) {
    if (tces->count == 0) {
        (*idle)++;
        return s->events.count && *idle <= REPEAT_PASSES ? 1 : 0;
    }
    bool *flags = record_pass(s, tces, n, &h->searched, &h->candidates);
    remember(h, tces, flags);
    bool any = false;
    for (int64_t i = 0; i < tces->count; i++)
        any |= flags[i];
    *idle = any ? 0 : *idle + 1;
    return *idle > REPEAT_PASSES ? 0 : tces->count;
}

static bool iterate(Search *s, History *h) {
    int n = 0, idle = 0;
    int64_t ntces = 1;
    while (n < s->config->max_passes && ntces > 0) {
        n++;
        TceList tces = {0};
        if (n == 1) {
            if (!search_pass(s, false, &tces))
                return false;
        } else if (!later_pass(s, &tces)) {
            break;
        }
        mask_events(s);
        ntces = pass_progress(s, h, &tces, n, &idle);
        if (h->searched.count > 10)
            ntces = 0;
    }
    return true;
}

static void prepare_detection(Detection *d, const Lightcurve *lc) {
    int64_t usable = lightcurve_usable(lc);
    d->time = vec_take(lc->time, lc->mask);
    d->flux = vec_take(lc->flux, lc->mask);
    d->error = vec_take(lc->error, lc->mask);
    kx_require(usable == d->time.n, "mask count mismatch");
    limb_darkening_nearest(lc->stellar.teff, lc->stellar.logg, d->u);
}

static const char *unsearchable_reason(const Detection *d, Vec periods) {
    if (d->time.n < MIN_SEARCH_CADENCES)
        return "Fewer than 100 usable cadences";
    if (d->tdurs.n == 0)
        return "No template duration is admitted for this baseline and density";
    if (periods.n == 0)
        return "No trial period is admitted for this baseline";
    return NULL;
}

static void setup_search(Search *s, Detection *d, const Lightcurve *lc, Vec periods) {
    s->grid = search_grid(periods, d->tdurs, lc->exposure_days, lc->stellar.density);
    s->active = kx_alloc((size_t)(d->tdurs.n + 1));
    active_rows(&s->grid, d->tdurs.n, s->active);
    bool any = false;
    for (int64_t i = 0; i < d->tdurs.n; i++)
        any |= s->active[i];
    if (!any)
        memset(s->active, 1, (size_t)d->tdurs.n);
    s->whiten = (WhitenContext){lc->exposure_days, {d->u[0], d->u[1], d->u[2], d->u[3]}, d->tdurs,
        NULL, NULL, NULL, NULL, NULL};
    s->tce_mask = kx_alloc((size_t)d->time.n);
    memset(s->tce_mask, 1, (size_t)d->time.n);
}

Detection detect(const Lightcurve *lc, const DetectConfig *config) {
    Detection d;
    memset(&d, 0, sizeof(d));
    prepare_detection(&d, lc);
    d.final_mask = mask_new(d.time.n, true);
    if (d.time.n < MIN_SEARCH_CADENCES) {
        d.unsearchable = "Fewer than 100 usable cadences";
        return d;
    }
    d.tdurs = template_bank(d.time, lc->exposure_days, lc->stellar.density, config->min_transits);
    Vec periods = period_sampling(
        d.time, lc->stellar.density, config->min_transits, config->period_min, config->period_max);
    d.period_trials = periods.n;
    d.unsearchable = unsearchable_reason(&d, periods);
    if (d.unsearchable)
        return d;
    Search s;
    memset(&s, 0, sizeof(s));
    s.d = &d;
    s.config = config;
    setup_search(&s, &d, lc, periods);
    History h = {0};
    if (!iterate(&s, &h)) {
        d.unsearchable = kx_format("Whitening: %s", s.degenerate);
        return d;
    }
    memcpy(d.final_mask.v, s.tce_mask, (size_t)d.time.n);
    d.count = h.candidates.count;
    d.candidates = h.candidates.rows;
    d.searched_count = h.searched.count;
    d.searched = h.searched.rows;
    d.is_candidate = h.is_candidate;
    WhitenContext *wc = kx_alloc(sizeof(WhitenContext));
    *wc = s.whiten;
    d.whiten = wc;
    return d;
}
