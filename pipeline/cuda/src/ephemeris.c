#include "ephemeris.h"

#include "kmath.h"

#include <math.h>
#include <string.h>

static const double MULTIPLES[] = {2, 3, 4, 5, 6, 7, 8, 9, 10};
enum { MULTIPLE_COUNT = 9, CHEAP_TRANSITS = 48, PERIOD_STEPS = 10, EPOCH_STEPS = 6, ALIAS_Q = 3 };
static const double SAME_PERIOD = 0.02;
static const double HARMONIC = 0.01;
static const double EPOCH_DURATIONS = 2.0;
static const double TABLE_DAYS = 0.004;
static const double WIDEN = 1e-9;
static const double OUTLIER_MARGIN = 3.0;
static const double ALIAS_MARGIN = 1.05;
static const double CHECK_SHARE = 0.85;
static const double ALIAS_TOLERANCE = 2e-4;
static const double CARRIED_FRACTION = 0.2;

static double circular(double x, double m) { return fabs(pymod(x + 0.5 * m, m) - 0.5 * m); }

static double num_at(const FoldInput *s, int64_t row, int64_t i) { return s->num[row * s->n + i]; }

static double den_at(const FoldInput *s, int64_t row, int64_t i) { return s->den[row * s->n + i]; }

Vec expected_maxima(int64_t count) {
    Vec e = vec_new(count + 1);
    e.v[0] = 0.0;
    for (int64_t k = 1; k <= count; k++)
        e.v[k] = km_normal_ppf((k - 0.375) / (k + 0.25));
    return e;
}

TimeTable time_table_new(const double *t, int64_t n) {
    TimeTable table = {(int64_t)(t[n - 1] / TABLE_DAYS) + 3, NULL};
    table.index = kx_alloc(sizeof(int64_t) * (size_t)table.size);
    int64_t j = 0;
    for (int64_t g = 0; g < table.size; g++) {
        while (j < n && t[j] < (double)g * TABLE_DAYS)
            j++;
        table.index[g] = j;
    }
    return table;
}

static int64_t table_start(const TimeTable *table, double start) {
    int64_t g = (int64_t)floor(start / TABLE_DAYS) - 1;
    if (g < 0)
        g = 0;
    if (g > table->size - 1)
        g = table->size - 1;
    return table->index[g];
}

typedef struct {
    double total, strongest, s_num, s_den, drop_num, drop_den;
    int64_t count;
} EventTally;

static void tally(EventTally *e, double num, double den) {
    double ses = num / sqrt(den);
    e->total += ses;
    e->count++;
    e->s_num += num;
    e->s_den += den;
    if (ses > e->strongest) {
        e->strongest = ses;
        e->drop_num = num;
        e->drop_den = den;
    }
}

static bool winner_kept(const FoldInput *s, const TimeTable *table, double period, int32_t nb,
    int32_t d, int32_t b, Vec expected, double threshold) {
    double width = period / nb;
    EventTally e = {0.0, -INFINITY, 0.0, 0.0, 0.0, 0.0, 0};
    for (int64_t k = 0; (double)k * period + b * width <= s->t[s->n - 1]; k++) {
        double start = (double)k * period + b * width;
        int64_t j = table_start(table, start);
        while (j < s->n && s->t[j] < start)
            j++;
        for (; j < s->n && s->t[j] < start + width; j++)
            if (den_at(s, d, j) > 0)
                tally(&e, num_at(s, d, j), den_at(s, d, j));
    }
    if (e.count < 2)
        return false;
    double others = (e.total - e.strongest) / (double)(e.count - 1);
    double limit = expected.v[e.count < expected.n - 1 ? e.count : expected.n - 1];
    bool outlier = e.strongest - others > limit + OUTLIER_MARGIN;
    double rest = (e.s_num - e.drop_num) / sqrt(e.s_den - e.drop_den);
    return !outlier || rest >= threshold;
}

typedef struct {
    double origin, bucket;
    int64_t buckets;
    int64_t *head, *next;
    const double *period, *mid, *tdur;
    double baseline;
} Buckets;

static int64_t bucket_of(const Buckets *b, double period) {
    return (int64_t)floor((km_log(period) - b->origin) / b->bucket);
}

static bool shared(const Buckets *b, int64_t i, int64_t j) {
    double tol = EPOCH_DURATIONS * fmax(b->tdur[i], b->tdur[j]);
    double d = b->mid[j] - b->mid[i], r = b->period[j] / b->period[i];
    if (fabs(r - 1.0) < SAME_PERIOD)
        return circular(d, b->period[i]) < tol;
    double ratio_tol = fmin(HARMONIC, 2.0 * tol / b->baseline);
    for (int k = 0; k < MULTIPLE_COUNT; k++) {
        double x = MULTIPLES[k];
        if (fabs(r / x - 1.0) < ratio_tol && circular(d, b->period[i]) < tol)
            return true;
        if (fabs(r * x - 1.0) < ratio_tol && circular(d, b->period[j]) < tol)
            return true;
    }
    return false;
}

static bool shared_any(const Buckets *b, double lo, double hi, int64_t j) {
    int64_t first = bucket_of(b, lo), last = bucket_of(b, hi);
    if (first < 0)
        first = 0;
    if (last > b->buckets - 1)
        last = b->buckets - 1;
    for (int64_t k = first; k <= last; k++)
        for (int64_t a = b->head[k]; a >= 0; a = b->next[a])
            if (shared(b, a, j))
                return true;
    return false;
}

static bool suppressed(const Buckets *b, int64_t j) {
    double p = b->period[j];
    if (shared_any(
            b, p / (1.0 + SAME_PERIOD) * (1.0 - WIDEN), p / (1.0 - SAME_PERIOD) * (1.0 + WIDEN), j))
        return true;
    for (int k = 0; k < MULTIPLE_COUNT; k++) {
        double centres[2] = {p / MULTIPLES[k], p * MULTIPLES[k]};
        for (int c = 0; c < 2; c++)
            if (shared_any(b, centres[c] / (1.0 + HARMONIC) * (1.0 - WIDEN),
                    centres[c] / (1.0 - HARMONIC) * (1.0 + WIDEN), j))
                return true;
    }
    return false;
}

static Buckets make_buckets(const CleanInput *in, const double *mid) {
    Buckets b = {0.0, km_log(1.02), 0, NULL, NULL, in->period.v, mid, in->tdur.v, in->baseline};
    double top = MULTIPLES[MULTIPLE_COUNT - 1];
    b.origin =
        km_log(vec_min(in->period) / (top * (1.0 + HARMONIC)) / (1.0 + SAME_PERIOD)) - 2 * b.bucket;
    b.buckets =
        bucket_of(&b, vec_max(in->period) * top / (1.0 - HARMONIC) / (1.0 - SAME_PERIOD)) + 3;
    b.head = kx_alloc(sizeof(int64_t) * (size_t)b.buckets);
    b.next = kx_alloc(sizeof(int64_t) * (size_t)in->period.n);
    for (int64_t k = 0; k < b.buckets; k++)
        b.head[k] = -1;
    for (int64_t k = 0; k < in->period.n; k++)
        b.next[k] = -1;
    return b;
}

static bool vetoed(const CleanInput *in, const TimeTable *table, int64_t j) {
    return !winner_kept(in->series, table, in->period.v[j], in->nbins[j], in->rows[j], in->bins[j],
        in->expected, in->threshold);
}

Mask vetted_clean(const CleanInput *in) {
    int64_t n = in->period.n;
    Mask kept = mask_new(n, false);
    if (n == 0)
        return kept;
    int64_t *order = kx_alloc(sizeof(int64_t) * (size_t)n);
    argsort_descending_stable(in->mes.v, n, order);
    double *mid = kx_alloc(sizeof(double) * (size_t)n);
    for (int64_t i = 0; i < n; i++)
        mid[i] = in->t0.v[i] +
            floor((in->t_mid - in->t0.v[i]) / in->period.v[i] + 0.5) * in->period.v[i];
    Buckets b = make_buckets(in, mid);
    TimeTable local;
    const TimeTable *table = in->table;
    if (!table) {
        local = time_table_new(in->series->t, in->series->n);
        table = &local;
    }
    double span = in->series->t[in->series->n - 1];
    for (int64_t jj = 0; jj < n; jj++) {
        int64_t j = order[jj];
        bool cheap = span / in->period.v[j] < CHEAP_TRANSITS;
        if (cheap && vetoed(in, table, j))
            continue;
        if (suppressed(&b, j))
            continue;
        if (!cheap && vetoed(in, table, j))
            continue;
        int64_t k = bucket_of(&b, in->period.v[j]);
        b.next[j] = b.head[k];
        b.head[k] = j;
        kept.v[j] = true;
    }
    return kept;
}

static int64_t transit_sums(const FoldInput *s, const TimeTable *table, const bool *use,
    double period, double epoch, double texp, int64_t lo, int64_t rows, double *sum_num,
    double *sum_den, int64_t *hits, int64_t hits_cap) {
    int64_t first = (int64_t)ceil((0.5 * texp - epoch) / period);
    int64_t last = (int64_t)floor((s->t[s->n - 1] + 0.5 * texp - epoch) / period);
    int64_t transits = 0;
    const double *t = s->t;
    int64_t n = s->n;
    double half = 0.5 * texp;
    for (int64_t k = first; k <= last; k++) {
        double c = epoch + (double)k * period, start = c - half, stop = c + half;
        int64_t j = table_start(table, start);
        while (j < n && t[j] < start)
            j++;
        while (j < n && t[j] < stop && !use[j])
            j++;
        if (j < n && t[j] < stop && transits < hits_cap)
            hits[transits++] = j;
    }
    if (transits == 0)
        return 0;
    for (int64_t r = 0; r < rows; r++) {
        const double *nr = s->num + (lo + r) * n;
        const double *dr = s->den + (lo + r) * n;
        double sn = 0.0, sd = 0.0;
        for (int64_t h = 0; h < transits; h++) {
            int64_t j = hits[h];
            sn += nr[j];
            sd += dr[j];
        }
        sum_num[r] = sn;
        sum_den[r] = sd;
    }
    return transits;
}

static void consider(Refined *best, const double *sum_num, const double *sum_den, int64_t rows,
    double period, double epoch, int64_t lo, int64_t transits) {
    for (int64_t r = 0; r < rows; r++) {
        if (!(sum_den[r] > 0))
            continue;
        double m = sum_num[r] / sqrt(sum_den[r]);
        if (m > best->mes)
            *best = (Refined){m, period, epoch, lo + r, transits};
    }
}

Refined refine(const FoldInput *s, const TimeTable *table, const bool *use, double period,
    double step, int n_period, double centre, double texp, int n_epoch, int64_t lo, int64_t hi,
    int64_t min_transits) {
    TimeTable local;
    if (!table) {
        local = time_table_new(s->t, s->n);
        table = &local;
    }
    int64_t rows = hi - lo;
    double *sum_num = kx_alloc(sizeof(double) * (size_t)(rows > 0 ? rows : 1));
    double *sum_den = kx_alloc(sizeof(double) * (size_t)(rows > 0 ? rows : 1));
    int64_t hits_cap = s->n > 0 ? s->n : 1;
    int64_t *hits = kx_alloc(sizeof(int64_t) * (size_t)hits_cap);
    Refined best = {-INFINITY, period, centre, lo, 0};
    for (int kp = -n_period; kp <= n_period; kp++) {
        double p = period + step * kp / (n_period > 1 ? n_period : 1);
        if (p <= 0)
            continue;
        for (int ke = -n_epoch; ke <= n_epoch; ke++) {
            double epoch = centre + 0.25 * texp * ke;
            int64_t transits = transit_sums(
                s, table, use, p, epoch, texp, lo, rows, sum_num, sum_den, hits, hits_cap);
            if (transits >= min_transits)
                consider(&best, sum_num, sum_den, rows, p, epoch, lo, transits);
        }
    }
    return best;
}

typedef void (*EventVisitor)(void *state, int64_t i, double centre);

static void visit_events(const FoldInput *s, const bool *use, double period, double epoch,
    double texp, EventVisitor visit, void *state) {
    int64_t first = (int64_t)ceil((-0.5 * texp - epoch) / period);
    int64_t last = (int64_t)floor((s->t[s->n - 1] + 0.5 * texp - epoch) / period);
    int64_t j = 0;
    for (int64_t k = first; k <= last; k++) {
        double c = epoch + (double)k * period;
        while (j < s->n && s->t[j] < c - 0.5 * texp)
            j++;
        int64_t i = j;
        while (i < s->n && s->t[i] < c + 0.5 * texp && !use[i])
            i++;
        if (i < s->n && s->t[i] < c + 0.5 * texp)
            visit(state, i, c);
    }
}

typedef struct {
    const FoldInput *s;
    int64_t row;
    double sum_num, sum_den, top_num, top_den;
    int64_t transits;
    double *nums, *dens, *centres;
    int64_t count;
} EventState;

static void add_event(void *state, int64_t i, double centre) {
    EventState *e = state;
    double num = num_at(e->s, e->row, i), den = den_at(e->s, e->row, i);
    (void)centre;
    e->sum_num += num;
    e->sum_den += den;
    e->transits++;
    if (num > e->top_num) {
        e->top_num = num;
        e->top_den = den;
    }
}

static void keep_event(void *state, int64_t i, double centre) {
    EventState *e = state;
    double den = den_at(e->s, e->row, i);
    if (!(den > 0))
        return;
    e->nums[e->count] = num_at(e->s, e->row, i);
    e->dens[e->count] = den;
    e->centres[e->count++] = centre;
}

static EventState event_sums(
    const FoldInput *s, const bool *use, double period, double epoch, double texp, int64_t row) {
    EventState e = {s, row, 0.0, 0.0, -INFINITY, 0.0, 0, NULL, NULL, NULL, 0};
    visit_events(s, use, period, epoch, texp, add_event, &e);
    return e;
}

static double mes_without_strongest(
    const FoldInput *s, const bool *use, double period, double epoch, double texp, int64_t row) {
    EventState e = event_sums(s, use, period, epoch, texp, row);
    if (e.sum_den - e.top_den <= 0.0)
        return -INFINITY;
    return (e.sum_num - e.top_num) / sqrt(e.sum_den - e.top_den);
}

static bool better_alias(const FoldInput *s, const bool *use, double texp, Refined base,
    Refined candidate, const Refined *best) {
    return candidate.mes > base.mes * ALIAS_MARGIN && candidate.mes > best->mes &&
        mes_without_strongest(s, use, candidate.period, candidate.epoch, texp, candidate.row) >
        base.mes * ALIAS_MARGIN;
}

static int64_t search_left_reversed(const double *desc, int64_t count, double value) {
    int64_t lo = 0, hi = count;
    while (lo < hi) {
        int64_t mid = lo + (hi - lo) / 2;
        if (desc[count - 1 - mid] < value)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

Refined strongest_alias(const FoldInput *s, const TimeTable *table, const bool *use,
    const SearchGrid *g, double texp, int64_t min_transits, Refined found) {
    static const double ratios[4] = {1.0 / 2.0, 1.0 / 3.0, 2.0, 3.0};
    int64_t count = g->count;
    Refined best = found;
    for (int r = 0; r < 4; r++) {
        double alias = found.period * ratios[r];
        int64_t k = search_left_reversed(g->period, count, alias);
        if (k <= 0 || k >= count)
            continue;
        double step = g->period[count - 1 - k] - g->period[count - k];
        int64_t index = count - 1 - k;
        int repeats = ratios[r] > 1 ? (int)ratios[r] : 1;
        for (int j = 0; j < repeats; j++) {
            Refined candidate =
                refine(s, table, use, alias, step, PERIOD_STEPS, found.epoch + j * found.period,
                    texp, EPOCH_STEPS, g->lo[index], g->hi[index], min_transits);
            if (better_alias(s, use, texp, found, candidate, &best))
                best = candidate;
        }
    }
    return best;
}

int64_t carrying_events(const FoldInput *s, const bool *use, const Refined *r, double texp,
    double threshold, int64_t min_transits, double *centres) {
    int64_t capacity = (int64_t)(s->t[s->n - 1] / r->period) + 4;
    EventState e = {s, r->row, 0, 0, 0, 0, 0, kx_alloc(sizeof(double) * (size_t)capacity),
        kx_alloc(sizeof(double) * (size_t)capacity), kx_alloc(sizeof(double) * (size_t)capacity),
        0};
    visit_events(s, use, r->period, r->epoch, texp, keep_event, &e);
    double *ses = kx_alloc(sizeof(double) * (size_t)(e.count + 1));
    for (int64_t i = 0; i < e.count; i++)
        ses[i] = e.nums[i] / sqrt(e.dens[i]);
    int64_t *order = kx_alloc(sizeof(int64_t) * (size_t)(e.count + 1));
    argsort_descending_stable(ses, e.count, order);
    for (int64_t k = 1; k < min_transits; k++) {
        if (!(e.count > k && ses[order[k]] < CARRIED_FRACTION * ses[order[k - 1]]))
            continue;
        int64_t rest = e.count - k;
        Vec nums = vec_new(rest), dens = vec_new(rest);
        for (int64_t i = 0; i < rest; i++) {
            nums.v[i] = e.nums[order[k + i]];
            dens.v[i] = e.dens[order[k + i]];
        }
        if (!(rest < min_transits || vec_sum(nums) / sqrt(vec_sum(dens)) < threshold))
            return 0;
        for (int64_t i = 0; i < k; i++)
            centres[i] = e.centres[order[i]];
        return k;
    }
    return 0;
}

double mid_epoch(const double *t, int64_t n, double period, double phase) {
    double middle = 0.5 * (t[0] + t[n - 1]) - t[0];
    return phase + floor((middle - phase) / period + 0.5) * period;
}

double first_epoch(double period, double epoch) { return epoch - floor(epoch / period) * period; }

static bool check_alias(const Tce *weak, const Tce *strong) {
    double short_p = fmin(weak->period, strong->period),
           long_p = fmax(weak->period, strong->period);
    for (int q = 1; q <= ALIAS_Q; q++) {
        double ratio = q * long_p / short_p, p = rint(ratio);
        if (p < 1 || fabs(ratio - p) > ALIAS_TOLERANCE * p)
            continue;
        double spacing = short_p / q;
        double offset = pymod(weak->t0 - strong->t0 + 0.5 * spacing, spacing) - 0.5 * spacing;
        if (fabs(offset) < fmax(weak->tdur, strong->tdur))
            return true;
    }
    return false;
}

static void and_transit_mask(bool *use, const FoldInput *s, const Tce *tce, double origin) {
    for (int64_t i = 0; i < s->n; i++) {
        double fold =
            pymod(s->t[i] + origin - tce->t0 + tce->period / 2.0, tce->period) - tce->period / 2.0;
        use[i] = use[i] && fabs(fold) > tce->tdur;
    }
}

static int64_t nearest_row(Vec tdurs, double tdur) {
    int64_t best = 0;
    for (int64_t i = 1; i < tdurs.n; i++)
        if (fabs(tdur - tdurs.v[i]) < fabs(tdur - tdurs.v[best]))
            best = i;
    return best;
}

static bool depth_consistent(const FoldInput *s, const bool *every, const bool *use, const Tce *tce,
    double origin, double texp, Vec tdurs, double threshold) {
    int64_t row = nearest_row(tdurs, tce->tdur);
    double epoch = tce->t0 - origin;
    EventState all = event_sums(s, every, tce->period, epoch, texp, row);
    EventState rem = event_sums(s, use, tce->period, epoch, texp, row);
    if (rem.transits < 2 || rem.sum_den <= 0 || all.sum_den <= 0 || all.sum_num <= 0)
        return false;
    double depth_all = all.sum_num / all.sum_den, depth_rem = rem.sum_num / rem.sum_den;
    return depth_rem >= CHECK_SHARE * depth_all && rem.sum_num / sqrt(rem.sum_den) > threshold;
}

static double smallest_step(Vec time) {
    double texp = INFINITY;
    for (int64_t i = 0; i + 1 < time.n; i++)
        texp = fmin(texp, fabs(time.v[i + 1] - time.v[i]));
    return texp;
}

static Tce *sorted_by_mes(const Tce *tces, int64_t count) {
    double *mes = kx_alloc(sizeof(double) * (size_t)count);
    int64_t *order = kx_alloc(sizeof(int64_t) * (size_t)count);
    for (int64_t i = 0; i < count; i++)
        mes[i] = tces[i].mes;
    argsort_stable(mes, count, order);
    Tce *sorted = kx_alloc(sizeof(Tce) * (size_t)count);
    for (int64_t i = 0; i < count; i++)
        sorted[i] = tces[order[count - 1 - i]];
    return sorted;
}

static bool aliases_kept(const Tce *sorted, const bool *keep, int64_t i) {
    for (int64_t k = 0; k < i; k++)
        if (keep[k] && check_alias(&sorted[i], &sorted[k]))
            return true;
    return false;
}

int64_t check_others(
    Tce *tces, int64_t count, Vec time, const FoldInput *s, Vec tdurs, double threshold) {
    if (count < 2)
        return count;
    Tce *sorted = sorted_by_mes(tces, count);
    double texp = smallest_step(time), origin = time.v[0];
    bool *every = kx_alloc((size_t)s->n), *use = kx_alloc((size_t)s->n),
         *keep = kx_zalloc((size_t)count);
    memset(every, 1, (size_t)s->n);
    memset(use, 1, (size_t)s->n);
    and_transit_mask(use, s, &sorted[0], origin);
    keep[0] = true;
    for (int64_t i = 1; i < count; i++) {
        if (aliases_kept(sorted, keep, i))
            continue;
        if (!depth_consistent(s, every, use, &sorted[i], origin, texp, tdurs, threshold))
            continue;
        keep[i] = true;
        and_transit_mask(use, s, &sorted[i], origin);
    }
    int64_t kept = 0;
    for (int64_t i = 0; i < count; i++)
        if (keep[i])
            tces[kept++] = sorted[i];
    return kept;
}
