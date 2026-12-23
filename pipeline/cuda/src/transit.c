#include "transit.h"

#include "json.h"
#include "kmath.h"
#include "npz.h"
#include "parallel.h"

#include <math.h>
#include <pthread.h>
#include <string.h>

enum { MIN_NODES = 4, MAX_NODES = 64, CHEB = 24 };

static const double CLAMP = 0.99995;
static const double XM = 0.9;
static const double NODE_K = 36.0;

typedef struct {
    double c1, c2, c3, c4, norm, sc, ic;
} Law;

typedef struct {
    double node[MAX_NODES + 1][MAX_NODES];
    double weight[MAX_NODES + 1][MAX_NODES];
    double cheb_x[CHEB];
    double cheb_cos[CHEB][CHEB];
} GaussTable;

static GaussTable gauss;
static pthread_once_t gauss_once = PTHREAD_ONCE_INIT;

static void legendre(int n, double x, double *value, double *derivative) {
    double p0 = 1.0, p1 = x;
    for (int k = 2; k <= n; k++) {
        double p2 = ((2.0 * k - 1.0) * x * p1 - (k - 1.0) * p0) / k;
        p0 = p1;
        p1 = p2;
    }
    *value = p1;
    *derivative = n * (x * p1 - p0) / (x * x - 1.0);
}

static void gauss_rule(int n) {
    for (int i = 0; i < n; i++) {
        double x = km_cos(KM_PI * (i + 0.75) / (n + 0.5));
        double value = 0.0, derivative = 1.0;
        for (int iteration = 0; iteration < 100; iteration++) {
            legendre(n, x, &value, &derivative);
            double step = value / derivative;
            x -= step;
            if (fabs(step) < 1e-16)
                break;
        }
        legendre(n, x, &value, &derivative);
        double phi = KM_PI * (-x + 1.0) / 2.0;
        double w = 2.0 / ((1.0 - x * x) * derivative * derivative);
        gauss.node[n][i] = km_cos(phi);
        gauss.weight[n][i] = km_sin(phi) * w * KM_PI / 2.0;
    }
}

static void build_gauss(void) {
    for (int n = MIN_NODES; n <= MAX_NODES; n++)
        gauss_rule(n);
    for (int j = 0; j < CHEB; j++) {
        gauss.cheb_x[j] = km_cos(KM_PI * (j + 0.5) / CHEB);
        for (int k = 0; k < CHEB; k++)
            gauss.cheb_cos[k][j] = km_cos(KM_PI * k * (j + 0.5) / CHEB);
    }
}

static double intensity(const Law *law, double s) {
    if (s < law->sc)
        s = law->sc;
    double s2 = s * s;
    return (1.0 - law->c1 * (1.0 - s) - law->c2 * (1.0 - s2) - law->c3 * (1.0 - s2 * s) -
               law->c4 * (1.0 - s2 * s2)) /
        law->norm;
}

static double s_of(double x) { return sqrt(sqrt(fmax(1.0 - x * x, 0.0))); }

static double disc(const Law *law, double s) {
    double a = 1.0 - law->c1 - law->c2 - law->c3 - law->c4;
    double s2 = s * s, s4 = s2 * s2;
    return 4.0 * KM_PI / law->norm * s4 *
        (a / 4.0 +
            s * (law->c1 / 5.0 + s * (law->c2 / 6.0 + s * (law->c3 / 7.0 + s * law->c4 / 8.0))));
}

static double theta(double d, double p, double x) {
    double arg = (d * d + x * x - p * p) / (2.0 * d * x);
    return km_acos(arg > 1.0 ? 1.0 : (arg < -1.0 ? -1.0 : arg));
}

static double bernstein_rho(double y) {
    double r_minus = km_hypot(0.0, y), r_plus = km_hypot(2.0, y);
    double a_minus = sqrt(r_minus / 2.0), b_minus = y / (2.0 * a_minus);
    double a_plus = sqrt((r_plus + 2.0) / 2.0), b_plus = y / (2.0 * a_plus);
    double real = a_minus * a_plus - b_minus * b_plus;
    double imag = a_minus * b_plus + b_minus * a_plus;
    return km_hypot(1.0 + real, y + imag);
}

static int node_count(double delta, double h) {
    if (!(h > 0.0))
        return MIN_NODES;
    double eta = delta > 0.0 ? km_acosh(1.0 + delta / h) : 1e-300;
    double rho = bernstein_rho(2.0 * eta / KM_PI);
    double n = ceil(NODE_K / (2.0 * km_log(rho)));
    return n < MIN_NODES ? MIN_NODES : (n > MAX_NODES ? MAX_NODES : (int)n);
}

static double gap_to(const double *points, int count, double a, double b) {
    double gap = 1.0;
    for (int i = 0; i < count; i++) {
        double g = points[i] < a ? a - points[i] : (points[i] > b ? points[i] - b : -1.0);
        if (g > 0.0 && g < gap)
            gap = g;
    }
    return gap;
}

static double ring_inner(
    const Law *law, double d, double p, double a, double b, const double *singular) {
    double c = 0.5 * (a + b), h = 0.5 * (b - a), sum = 0.0;
    int n = node_count(gap_to(singular, 5, a, b), h);
    for (int j = 0; j < n; j++) {
        double x = c - h * gauss.node[n][j];
        sum += gauss.weight[n][j] * intensity(law, s_of(x)) * 2.0 * x * theta(d, p, x);
    }
    return h * sum;
}

static double ring_outer(
    const Law *law, double d, double p, double a, double b, const double *singular) {
    double mapped[6];
    for (int i = 0; i < 4; i++)
        mapped[i] = s_of(singular[i]);
    mapped[4] = 1.0;
    mapped[5] = 1.0;
    double sa = s_of(a), sb = s_of(b);
    double c = 0.5 * (sa + sb), h = 0.5 * (sa - sb), sum = 0.0;
    int n = node_count(gap_to(mapped, 6, sb, sa), h);
    for (int j = 0; j < n; j++) {
        double s = c - h * gauss.node[n][j], s2 = s * s;
        double x = sqrt(fmax(1.0 - s2 * s2, 0.0));
        sum += gauss.weight[n][j] * intensity(law, s) * 4.0 * s2 * s * theta(d, p, x);
    }
    return h * sum;
}

static double ring(const Law *law, double d, double p, double a, double b, double lo, double hi) {
    double singular[5] = {0.0, lo, hi, CLAMP, 1.0};
    if (b <= XM)
        return ring_inner(law, d, p, a, b, singular);
    return ring_outer(law, d, p, a, b, singular);
}

static double covered(const Law *law, double whole, double d, double p) {
    if (d >= p)
        return 0.0;
    double top = fmin(p - d, 1.0);
    if (top <= CLAMP)
        return whole - disc(law, s_of(top));
    return whole - disc(law, law->sc) + law->ic * KM_PI * (top * top - CLAMP * CLAMP);
}

static double flux_at(const Law *law, double whole, double d, double p) {
    double x_in = fmax(d - p, 0.0), x_out = fmin(d + p, 1.0);
    if (x_in >= 1.0 || x_out - x_in < 1e-7)
        return 1.0;
    double delta = covered(law, whole, d, p);
    double lo = fabs(d - p), hi = x_out;
    if (lo < hi) {
        double cuts[4] = {lo, 0.0, 0.0, 0.0};
        int count = 1;
        if (lo < XM && XM < hi)
            cuts[count++] = XM;
        if (lo < CLAMP && CLAMP < hi)
            cuts[count++] = CLAMP;
        cuts[count++] = hi;
        for (int k = 0; k + 1 < count; k++)
            delta += ring(law, d, p, cuts[k], cuts[k + 1], lo, hi);
    }
    return 1.0 - delta;
}

static Law make_law(const double u[4]) {
    Law law = {u[0], u[1], u[2], u[3],
        (-u[0] / 10.0 - u[1] / 6.0 - 3.0 * u[2] / 14.0 - u[3] / 4.0 + 0.5) * 2.0 * KM_PI,
        s_of(CLAMP), 0.0};
    law.ic = intensity(&law, law.sc);
    return law;
}

typedef struct LdTable LdTable;

typedef struct {
    const Law *law;
    double whole;
    const double *d;
    int64_t n;
    double p;
    const LdTable *table;
    double scale;
    double *flux;
} FluxJob;

enum { FLUX_CHUNK = 512 };

static bool table_flux(const LdTable *t, double scale, double d, double *flux);

static void flux_chunk(void *context, int64_t chunk, int worker) {
    (void)worker;
    const FluxJob *job = context;
    int64_t end = (chunk + 1) * FLUX_CHUNK < job->n ? (chunk + 1) * FLUX_CHUNK : job->n;
    for (int64_t i = chunk * FLUX_CHUNK; i < end; i++)
        if (!job->table || !table_flux(job->table, job->scale, job->d[i], &job->flux[i]))
            job->flux[i] = flux_at(job->law, job->whole, job->d[i], job->p);
}

static void flux_all(FluxJob *job) {
    int64_t chunks = (job->n + FLUX_CHUNK - 1) / FLUX_CHUNK;
    if (chunks <= 1) {
        if (chunks == 1)
            flux_chunk(job, 0, 0);
        return;
    }
    parallel_run((int)(chunks - 1), chunks, flux_chunk, job);
}

void occulted_flux(const double *d, int64_t n, double p, const double u[4], double *flux) {
    pthread_once(&gauss_once, build_gauss);
    Law law = make_law(u);
    FluxJob job = {&law, disc(&law, 1.0), d, n, fabs(p), NULL, 0.0, flux};
    flux_all(&job);
}

enum { MAX_PIECES = 512, BUCKETS = 2048, STACK = 64 };

static const double CHEB_TOL = 1e-13;
static const double LD_GAP = 2e-3;
static const double MIN_WIDTH = 2e-4;

struct LdTable {
    double key[5];
    bool used;
    int pieces;
    double end;
    double a[MAX_PIECES], b[MAX_PIECES];
    bool ok[MAX_PIECES];
    double coef[MAX_PIECES][CHEB];
    int bucket[BUCKETS];
};

struct LdCache {
    LdTable tables[2];
    int clock;
};

LdCache *ld_cache_new(void) { return kx_zalloc(sizeof(LdCache)); }

static void cheb_fit(const Law *law, double whole, double p, double a, double b, double *coef) {
    double values[CHEB];
    double mid = 0.5 * (a + b), half = 0.5 * (b - a);
    for (int j = 0; j < CHEB; j++)
        values[j] = flux_at(law, whole, mid + half * gauss.cheb_x[j], p);
    for (int k = 0; k < CHEB; k++) {
        double sum = 0.0;
        for (int j = 0; j < CHEB; j++)
            sum += values[j] * gauss.cheb_cos[k][j];
        coef[k] = (k == 0 ? 1.0 : 2.0) * sum / CHEB;
    }
}

static bool cheb_converged(const double *coef) {
    return fabs(coef[CHEB - 1]) + fabs(coef[CHEB - 2]) + fabs(coef[CHEB - 3]) <= CHEB_TOL;
}

static bool add_piece(LdTable *t, double a, double b, bool ok) {
    if (t->pieces >= MAX_PIECES)
        return false;
    t->a[t->pieces] = a;
    t->b[t->pieces] = b;
    t->ok[t->pieces] = ok;
    t->pieces++;
    return true;
}

static bool cheb_region(LdTable *t, const Law *law, double whole, double p, double lo, double hi) {
    double end = t->pieces ? t->b[t->pieces - 1] : 0.0;
    if (lo > end && !add_piece(t, end, lo, false))
        return false;
    double stack_a[STACK], stack_b[STACK];
    int top = 0;
    stack_a[top] = lo;
    stack_b[top++] = hi;
    while (top > 0) {
        top--;
        double a = stack_a[top], b = stack_b[top];
        if (t->pieces >= MAX_PIECES)
            return false;
        double *coef = t->coef[t->pieces];
        cheb_fit(law, whole, p, a, b, coef);
        bool ok = cheb_converged(coef);
        if (!ok && b - a > MIN_WIDTH && top + 2 <= STACK) {
            double m = 0.5 * (a + b);
            stack_a[top] = m;
            stack_b[top++] = b;
            stack_a[top] = a;
            stack_b[top++] = m;
            continue;
        }
        add_piece(t, a, b, ok);
    }
    return true;
}

static void cheb_build(LdTable *t, const Law *law, double whole, double p) {
    t->pieces = 0;
    double inside = CLAMP - p - LD_GAP;
    double over_lo = 1.0 - p + LD_GAP, over_hi = CLAMP + p - LD_GAP;
    bool room = true;
    if (inside > MIN_WIDTH)
        room = cheb_region(t, law, whole, p, 0.0, inside);
    if (room && over_hi - over_lo > MIN_WIDTH && over_lo > (t->pieces ? t->b[t->pieces - 1] : 0.0))
        cheb_region(t, law, whole, p, over_lo, over_hi);
    t->end = t->pieces ? t->b[t->pieces - 1] : 0.0;
    int k = 0;
    for (int j = 0; j < BUCKETS; j++) {
        double start = t->end * j / BUCKETS;
        while (k + 1 < t->pieces && t->b[k] <= start)
            k++;
        t->bucket[j] = k;
    }
}

static bool same_key(const double *a, const double *b) {
    for (int i = 0; i < 5; i++)
        if (a[i] != b[i])
            return false;
    return true;
}

static const LdTable *cheb_lookup(
    LdCache *cache, double p, const double u[4], const Law *law, double whole) {
    double key[5] = {p, u[0], u[1], u[2], u[3]};
    for (int i = 0; i < 2; i++)
        if (cache->tables[i].used && same_key(cache->tables[i].key, key))
            return &cache->tables[i];
    LdTable *t = &cache->tables[cache->clock];
    cache->clock ^= 1;
    memcpy(t->key, key, sizeof key);
    t->used = true;
    cheb_build(t, law, whole, p);
    return t;
}

static double clenshaw(const double *coef, double a, double b, double d) {
    double x = (2.0 * d - a - b) / (b - a);
    double b1 = 0.0, b2 = 0.0;
    for (int k = CHEB - 1; k >= 1; k--) {
        double t = 2.0 * x * b1 - b2 + coef[k];
        b2 = b1;
        b1 = t;
    }
    return x * b1 - b2 + coef[0];
}

static bool table_flux(const LdTable *t, double scale, double d, double *flux) {
    if (!(d >= 0.0 && d < t->end))
        return false;
    int j = (int)(d * scale);
    int k = t->bucket[j < BUCKETS - 1 ? j : BUCKETS - 1];
    while (t->b[k] <= d)
        k++;
    if (!t->ok[k] || !(t->a[k] <= d))
        return false;
    *flux = clenshaw(t->coef[k], t->a[k], t->b[k], d);
    return true;
}

void occulted_flux_fast(
    LdCache *cache, const double *d, int64_t n, double p, const double u[4], double *flux) {
    pthread_once(&gauss_once, build_gauss);
    p = fabs(p);
    Law law = make_law(u);
    double whole = disc(&law, 1.0);
    if (!(p > 0.0) || !(p < 0.9) || !isfinite(u[0] + u[1] + u[2] + u[3])) {
        occulted_flux(d, n, p, u, flux);
        return;
    }
    const LdTable *t = cheb_lookup(cache, p, u, &law, whole);
    FluxJob job = {&law, whole, d, n, p, t, t->end > 0.0 ? BUCKETS / t->end : 0.0, flux};
    flux_all(&job);
}

double batman_separation(const TransitParams *params, double t) {
    double omega = 90.0 * KM_PI / 180.0, inc = params->inc_deg * KM_PI / 180.0;
    double tp = params->t0 - params->per * (KM_PI / 2.0 - omega) / 2.0 / KM_PI;
    double cycles = (t - tp) / params->per;
    double f = (cycles - (double)(int64_t)cycles) * 2.0 * KM_PI;
    double s = km_sin(omega + f), si = km_sin(inc);
    if (s * si <= 0.0)
        return 100.0;
    return params->a * sqrt(1.0 - s * s * si * si);
}

void batman_separations_runs(const TransitParams *params, const double *ts, const int64_t *order,
    const int64_t *runs, int64_t count, int factor, double *ds) {
    double omega = 90.0 * KM_PI / 180.0, inc = params->inc_deg * KM_PI / 180.0;
    double per = params->per, a = params->a;
    double tp = params->t0 - per * (KM_PI / 2.0 - omega) / 2.0 / KM_PI;
    double si = km_sin(inc);
    for (int64_t r = 0; r < count; r++) {
        int64_t cadence = order ? order[runs[r]] : runs[r];
        const double *tbase = ts + cadence * factor;
        double *dbase = ds + r * factor;
        for (int k = 0; k < factor; k++) {
            double cycles = (tbase[k] - tp) / per;
            double f = (cycles - (double)(int64_t)cycles) * 2.0 * KM_PI;
            double s = km_sin(omega + f);
            dbase[k] = s * si <= 0.0 ? 100.0 : a * sqrt(1.0 - s * s * si * si);
        }
    }
}
static Vec arange(double start, double stop, double step) {
    double span = ceil((stop - start) / step);
    int64_t count = span > 0 ? (int64_t)span : 0;
    Vec x = vec_new(count);
    for (int64_t i = 0; i < count; i++)
        x.v[i] = start + (double)i * step;
    return x;
}

static double rule_intensity(const Law *law, double x) {
    if (x > CLAMP)
        x = CLAMP;
    double mu = km_pow(1.0 - x * x, 0.25);
    return (1.0 - law->c1 * (1.0 - mu) - law->c2 * (1.0 - mu * mu) -
               law->c3 * (1.0 - km_pow(mu, 3.0)) - law->c4 * (1.0 - km_pow(mu, 4.0))) /
        law->norm;
}

static double overlap(double d, double x, double r) {
    if (x <= r - d)
        return KM_PI * x * x;
    if (x >= r + d)
        return KM_PI * r * r;
    double arg1 = (d * d + x * x - r * r) / (2.0 * d * x);
    double arg2 = (d * d + r * r - x * x) / (2.0 * d * r);
    double arg3 = fmax((-d + x + r) * (d + x - r) * (d - x + r) * (d + x + r), 0.0);
    return x * x * km_acos(arg1) + r * r * km_acos(arg2) - 0.5 * sqrt(arg3);
}

static double rule_flux(const Law *law, double d, double r, double fac) {
    double x_in = fmax(d - r, 0.0), x_out = fmin(d + r, 1.0);
    if (x_in >= 1.0 || x_out - x_in < 1.0e-7)
        return 1.0;
    double delta = 0.0, x = x_in, dx = fac * km_acos(x), a_i = 0.0;
    x += dx;
    while (x < x_out) {
        double a_f = overlap(d, x, r);
        delta += (a_f - a_i) * rule_intensity(law, x - dx / 2.0);
        dx = fac * km_acos(x);
        x = x + dx;
        a_i = a_f;
    }
    dx = x_out - x + dx;
    x = x_out;
    delta += (overlap(d, x, r) - a_i) * rule_intensity(law, x - dx / 2.0);
    return 1.0 - delta;
}

static Vec batman_light_curve(const TransitParams *params, Vec t, double exposure, double fac) {
    enum { FACTOR = 5 };
    double offsets[FACTOR], step = exposure / (double)(FACTOR - 1);
    for (int k = 0; k < FACTOR; k++)
        offsets[k] = (double)k * step + (-exposure / 2.0);
    offsets[FACTOR - 1] = exposure / 2.0;
    Law law = make_law(params->u);
    Vec lc = vec_new(t.n);
    for (int64_t i = 0; i < t.n; i++) {
        double sum = 0.0;
        for (int k = 0; k < FACTOR; k++)
            sum += rule_flux(&law, batman_separation(params, offsets[k] + t.v[i]), params->rp, fac);
        lc.v[i] = sum / (double)FACTOR;
    }
    return lc;
}

Vec transit_template(
    double width, double depth, const double u[4], double exposure, int64_t pad, double b) {
    double rp = sqrt(depth / 1.0e6);
    TransitParams params = {0.0, 0.0, rp, 20.0, 0.0, {u[0], u[1], u[2], u[3]}};
    params.per = KM_PI * width / km_asin(((1 + rp) * (1 + rp) - b * b) / params.a);
    params.inc_deg = km_acos(b / params.a) * (180.0 / KM_PI);
    Vec left = arange(exposure, width, exposure), right = arange(0.0, width, exposure);
    Vec t = vec_new(left.n + right.n);
    for (int64_t i = 0; i < left.n; i++)
        t.v[i] = -left.v[left.n - 1 - i];
    for (int64_t i = 0; i < right.n; i++)
        t.v[left.n + i] = right.v[i];
    Vec lc = batman_light_curve(&params, t, exposure, 0.001);
    kx_require(pad >= lc.n, "template longer than its padding");
    int64_t ends = pad - lc.n, first = (ends + 1) / 2;
    Vec out = vec_zero(pad);
    for (int64_t i = 0; i < lc.n; i++)
        out.v[first + i] = lc.v[i] - 1.0;
    return out;
}

typedef struct {
    int64_t count;
    double *teff, *logg, *coefficient;
    double offset[2], scale[2];
} Grid;

static Grid grid;

void limb_darkening_load(const char *path) {
    size_t length = 0;
    char *text = (char *)read_file(path, &length);
    Json *rows = json_get(json_parse(text, length), "rows");
    grid.count = rows->count;
    grid.teff = kx_heap(sizeof(double) * (size_t)grid.count);
    grid.logg = kx_heap(sizeof(double) * (size_t)grid.count);
    grid.coefficient = kx_heap(sizeof(double) * 4 * (size_t)grid.count);
    for (int64_t i = 0; i < grid.count; i++) {
        Json *row = json_at(rows, i);
        grid.teff[i] = json_at(row, 0)->number;
        grid.logg[i] = json_at(row, 1)->number;
        for (int k = 0; k < 4; k++)
            grid.coefficient[i * 4 + k] = json_at(row, 2 + k)->number;
    }
    Vec teff = {grid.teff, grid.count}, logg = {grid.logg, grid.count};
    grid.offset[0] = vec_mean(teff);
    grid.offset[1] = vec_mean(logg);
    grid.scale[0] = vec_max(teff) - vec_min(teff);
    grid.scale[1] = vec_max(logg) - vec_min(logg);
}

void limb_darkening_nearest(double teff, double logg, double u[4]) {
    kx_require(grid.count > 0, "limb darkening grid not loaded");
    double x = (teff - grid.offset[0]) / grid.scale[0], y = (logg - grid.offset[1]) / grid.scale[1];
    int64_t best = 0;
    double best_distance = INFINITY;
    for (int64_t i = 0; i < grid.count; i++) {
        double dx = (grid.teff[i] - grid.offset[0]) / grid.scale[0] - x;
        double dy = (grid.logg[i] - grid.offset[1]) / grid.scale[1] - y;
        double distance = dx * dx + dy * dy;
        if (distance < best_distance) {
            best_distance = distance;
            best = i;
        }
    }
    memcpy(u, grid.coefficient + best * 4, sizeof(double) * 4);
}
