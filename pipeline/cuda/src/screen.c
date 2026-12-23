#include "screen.h"
#include "parallel.h"
#include "profile.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

enum {
    INT_LIMIT_BITS = 19,
    MAX_EPOCHS = 4096,
    MAX_CADENCES = 1 << 26,
    LONG_BINS = 3072,
    MAX_TILE_LANES = 16
};

static const double GRID_DAYS = 0.004;
static const double EDGE_DAYS = 2e-10;

typedef struct {
    ScreenTile *tiles;
    int64_t tile_count, tile_capacity;
    ScreenGroup *groups;
    int64_t group_count, group_capacity;
    int64_t partials;
} Layout;

typedef struct {
    int32_t *pairs;
    float *factors;
} Quantized;

static bool finite_positive_range(double x) { return x > 1e-30 && x < 1e30; }

static bool plain_inputs(const FoldInput *in) {
    int64_t total = in->rows * in->n;
    for (int64_t i = 0; i < total; i++) {
        double a = in->num[i], b = in->den[i];
        if (!isfinite(a) || !isfinite(b) || !finite_positive_range(b))
            return false;
        if (a != 0.0 && !finite_positive_range(fabs(a)))
            return false;
    }
    return true;
}

static bool ascending(const double *t, int64_t n) {
    for (int64_t i = 1; i < n; i++)
        if (t[i] < t[i - 1])
            return false;
    return true;
}

static bool supported(const FoldInput *in, const SearchGrid *g, double threshold) {
    if (g->count == 0 || in->n < 2 || in->n >= MAX_CADENCES || !(threshold >= 4.0 * FLT_MIN))
        return false;
    double last = in->t[in->n - 1], shortest = INFINITY;
    for (int64_t q = 0; q < g->count; q++) {
        if (g->nbins[q] >= (1 << 24))
            return false;
        shortest = fmin(shortest, g->period[q]);
    }
    if (floor(last / shortest) + 1 > MAX_EPOCHS)
        return false;
    if (!(ldexp(1.0, -46) * last * 4 <= EDGE_DAYS))
        return false;
    return ascending(in->t, in->n) && plain_inputs(in);
}

static double power_step(const double *x, int64_t n) {
    double largest = 0.0;
    for (int64_t i = 0; i < n; i++)
        largest = fmax(largest, fabs(x[i]));
    if (!(largest > 0.0))
        largest = 1.0;
    int exponent = 0;
    double mantissa = frexp(ldexp(largest, -INT_LIMIT_BITS), &exponent);
    return ldexp(1.0, mantissa == 0.5 ? exponent - 1 : exponent);
}

static double row_min(const double *x, int64_t n) {
    double low = INFINITY;
    for (int64_t i = 0; i < n; i++)
        low = fmin(low, x[i]);
    return low;
}

typedef struct {
    const FoldInput *in;
    Quantized *out;
    bool *ok;
} QuantJob;

static void quantize_row(void *argument, int64_t d, int worker) {
    (void)worker;
    QuantJob *job = argument;
    const FoldInput *in = job->in;
    int64_t n = in->n;
    const double *num = in->num + d * n, *den = in->den + d * n;
    double step_num = power_step(num, n), step_den = power_step(den, n);
    float factor = (float)(step_num / sqrt(step_den));
    if (!(factor >= FLT_MIN && factor <= ldexp(1.0, 95)) ||
        !(row_min(den, n) / step_den >= 1e-37)) {
        job->ok[d] = false;
        return;
    }
    job->out->factors[d] = factor;
    int32_t *row = job->out->pairs + 2 * d * n;
    for (int64_t i = 0; i < n; i++) {
        row[2 * i] = (int32_t)rint(num[i] / step_num);
        row[2 * i + 1] = (int32_t)rint(den[i] / step_den);
    }
    job->ok[d] = true;
}

static bool quantize(const FoldInput *in, Quantized *out) {
    int64_t n = in->n;
    out->pairs = kx_alloc(sizeof(int32_t) * (size_t)(2 * in->rows * n));
    out->factors = kx_alloc(sizeof(float) * (size_t)in->rows);
    bool *ok = kx_zalloc((size_t)in->rows + 1);
    QuantJob job = {in, out, ok};
    parallel_run((int)(in->rows > 1 ? in->rows - 1 : 0), in->rows, quantize_row, &job);
    for (int64_t d = 0; d < in->rows; d++)
        if (!ok[d])
            return false;
    return true;
}

static int32_t *time_table(const double *t, int64_t n, int64_t *size) {
    *size = (int64_t)(t[n - 1] / GRID_DAYS) + 3;
    int32_t *table = kx_alloc(sizeof(int32_t) * (size_t)*size);
    int64_t i = 0;
    for (int64_t k = 0; k < *size; k++) {
        double edge = (double)k * GRID_DAYS;
        while (i < n && t[i] < edge)
            i++;
        table[k] = (int32_t)i;
    }
    return table;
}

static void push_tile(Layout *l, ScreenTile tile) {
    if (l->tile_count == l->tile_capacity) {
        int64_t grown = l->tile_capacity ? 2 * l->tile_capacity : 1024;
        l->tiles = kx_grow(l->tiles, sizeof(ScreenTile) * (size_t)l->tile_capacity,
            sizeof(ScreenTile) * (size_t)grown);
        l->tile_capacity = grown;
    }
    l->tiles[l->tile_count++] = tile;
}

static void push_group(Layout *l, ScreenGroup group) {
    if (l->group_count == l->group_capacity) {
        int64_t grown = l->group_capacity ? 2 * l->group_capacity : 256;
        l->groups = kx_grow(l->groups, sizeof(ScreenGroup) * (size_t)l->group_capacity,
            sizeof(ScreenGroup) * (size_t)grown);
        l->group_capacity = grown;
    }
    l->groups[l->group_count++] = group;
}

static int32_t clamp_lanes(int64_t lanes, int64_t cap, int64_t remaining) {
    int64_t g = lanes < cap ? lanes : cap;
    if (g > remaining)
        g = remaining;
    return (int32_t)(g > 1 ? g : 1);
}

static void add_group(Layout *l, int32_t first, int32_t lanes, int32_t bins, int32_t d0, int32_t m,
    int32_t nb, bool full) {
    int32_t spans = full ? 1 : (nb + bins - 1) / bins;
    ScreenGroup group = {first, lanes, d0, m, (int32_t)l->partials, spans};
    for (int32_t s = 0; s < spans; s++)
        push_tile(l,
            (ScreenTile){first, lanes, bins, s * bins, d0, m, full,
                (int32_t)(l->partials + (int64_t)s * lanes * m)});
    push_group(l, group);
    l->partials += (int64_t)spans * lanes * m;
}

static int32_t env_int(const char *name, int32_t fallback, int32_t lo, int32_t hi) {
    const char *s = getenv(name);
    if (!s)
        return fallback;
    char *end = NULL;
    long v = strtol(s, &end, 10);
    return end != s && *end == '\0' && v >= lo && v <= hi ? (int32_t)v : fallback;
}

static void layout_chunk(
    Layout *l, const SearchGrid *g, int64_t begin, int64_t end, int32_t d0, int32_t m) {
    int64_t width = 1 + 2 * (int64_t)m;
    int64_t hist_cap = gpu_hist_ints();
    int32_t short_bins = env_int("KBONUS_TILE_BINS_SHORT", 64, 16, 256);
    int32_t long_bins = env_int("KBONUS_TILE_BINS_LONG", 128, 32, 512);
    int32_t max_lanes = env_int("KBONUS_TILE_LANES", 8, 1, MAX_TILE_LANES);
    for (int64_t q = begin; q < end;) {
        int32_t nb = g->nbins[q];
        int64_t fit = hist_cap / ((int64_t)nb * width);
        if (fit >= 2) {
            int32_t lanes = clamp_lanes(fit, SCREEN_MAX_LANES, end - q);
            add_group(l, (int32_t)q, lanes, nb, d0, m, nb, true);
            q += lanes;
            continue;
        }
        int32_t bins = nb >= LONG_BINS ? long_bins : short_bins;
        int32_t rounded = (nb + 31) / 32 * 32;
        if (bins > rounded)
            bins = rounded;
        int32_t lanes = clamp_lanes(hist_cap / ((int64_t)bins * width), max_lanes, end - q);
        add_group(l, (int32_t)q, lanes, bins, d0, m, nb, false);
        q += lanes;
    }
}

static Layout make_layout(const SearchGrid *g) {
    Layout l;
    memset(&l, 0, sizeof(l));
    for (int64_t p = 0; p < g->count;) {
        int64_t end = p;
        while (end < g->count && g->lo[end] == g->lo[p] && g->hi[end] == g->hi[p])
            end++;
        int32_t width = g->hi[p] - g->lo[p];
        for (int32_t c = 0; c < width; c += SCREEN_CHUNK) {
            int32_t m = width - c < SCREEN_CHUNK ? width - c : SCREEN_CHUNK;
            layout_chunk(&l, g, p, end, g->lo[p] + c, m);
        }
        p = end;
    }
    return l;
}

static int32_t *cell_starts(const SearchGrid *g, int64_t *total) {
    int32_t *start = kx_alloc(sizeof(int32_t) * (size_t)(g->count + 1));
    int64_t sum = 0;
    for (int64_t q = 0; q < g->count; q++) {
        start[q] = (int32_t)sum;
        int32_t width = g->hi[q] - g->lo[q];
        sum += width > 0 ? width : 0;
    }
    *total = sum;
    return start;
}

static double fold_phase(double t, double period, double *cycle) {
    double k = *cycle, r = fma(-k, period, t);
    while (r >= period)
        r = fma(-(k += 1.0), period, t);
    while (r < 0.0)
        r = fma(-(k -= 1.0), period, t);
    *cycle = k;
    return r;
}

static double bin_mes(const FoldInput *in, const int32_t *table, int64_t table_size, double period,
    int32_t nb, int32_t d, int32_t b, double n_trans) {
    const double *t = in->t, *num = in->num + (int64_t)d * in->n,
                 *den = in->den + (int64_t)d * in->n;
    double scale = (double)nb / period, start = (double)b / scale, stop = (double)(b + 1) / scale;
    double count = 0.0, sn = 0.0, sd = 0.0;
    for (double k = 0.0;; k += 1.0) {
        double low = k * period + start - 1e-6, high = k * period + stop + 1e-6;
        if (!(low <= t[in->n - 1]))
            break;
        int64_t g = (int64_t)floor(low / GRID_DAYS) - 1;
        int64_t i = g <= 0 ? 0 : (g >= table_size ? table[table_size - 1] : table[g]);
        while (i < in->n && t[i] < low)
            i++;
        for (; i < in->n && t[i] <= high; i++) {
            double cycle = k;
            int32_t ix = (int32_t)(fold_phase(t[i], period, &cycle) * scale);
            if (ix - (ix == nb) != b)
                continue;
            count += 1.0;
            sn += num[i];
            sd += den[i];
        }
    }
    if (count < n_trans)
        return 0.0 / sqrt(1.0);
    return sn / sqrt(sd);
}

static void exact_cell(const FoldInput *in, double period, int32_t nb, int32_t d, double n_trans,
    double *value, int32_t *arg) {
    int32_t lo = d, hi = d + 1;
    SearchGrid one = {1, &period, &nb, &lo, &hi};
    double mes = 0.0;
    int32_t dur = -1;
    FoldResult result = {&mes, &dur, arg};
    fold_search_cpu(in, &one, 0, 1, n_trans, -INFINITY, &result);
    *value = mes;
}

static double lower_max(const ScreenTop *cells, int64_t count) {
    double low = -INFINITY;
    for (int64_t j = 0; j < count; j++)
        low = fmax(low, (double)cells[j].low);
    return low;
}

static void resolve_period(const FoldInput *in, const int32_t *table, int64_t table_size,
    const SearchGrid *g, int64_t q, const ScreenTop *cells, double n_trans, double threshold,
    FoldResult *out) {
    int32_t width = g->hi[q] - g->lo[q];
    double best = threshold;
    int32_t winner = -1, position = -1;
    double floor_value = fmax(threshold, width > 0 ? lower_max(cells, width) : -INFINITY);
    for (int32_t j = 0; j < width; j++) {
        ScreenTop c = cells[j];
        double upper = (double)c.best;
        if (!(upper > threshold && upper >= floor_value))
            continue;
        double value = 0.0;
        int32_t arg = c.arg;
        if ((double)c.second < floor_value)
            value = bin_mes(
                in, table, table_size, g->period[q], g->nbins[q], g->lo[q] + j, c.arg, n_trans);
        else
            exact_cell(in, g->period[q], g->nbins[q], g->lo[q] + j, n_trans, &value, &arg);
        if (value > best) {
            best = value;
            winner = g->lo[q] + j;
            position = arg;
        }
    }
    out->mes[q] = best;
    out->dur[q] = winner;
    out->bin[q] = position;
}

enum { RESOLVE_BLOCK = 16, RESOLVE_HELPERS = 63 };

typedef struct {
    const FoldInput *in;
    const int32_t *table;
    int64_t table_size;
    const SearchGrid *g;
    const ScreenTop *cells;
    const int32_t *offsets;
    double n_trans, threshold;
    FoldResult *out;
} ResolveJob;

static void resolve_block(void *argument, int64_t index, int worker) {
    (void)worker;
    const ResolveJob *job = argument;
    int64_t begin = index * RESOLVE_BLOCK, end = begin + RESOLVE_BLOCK;
    if (end > job->g->count)
        end = job->g->count;
    for (int64_t q = begin; q < end; q++)
        resolve_period(job->in, job->table, job->table_size, job->g, q,
            job->cells + job->offsets[q], job->n_trans, job->threshold, job->out);
}

static bool small_layout(const Layout *l, int64_t cells) {
    return l->partials < INT32_MAX && cells < INT32_MAX && l->tile_count < INT32_MAX &&
        l->group_count < INT32_MAX;
}

bool screen_search(
    const FoldInput *in, const SearchGrid *g, double n_trans, double threshold, FoldResult *out) {
    double start = profile_now();
    if (!supported(in, g, threshold))
        return false;
    Quantized quantized;
    if (!quantize(in, &quantized))
        return false;
    Layout layout = make_layout(g);
    int64_t total = 0;
    int32_t *offsets = cell_starts(g, &total);
    if (!small_layout(&layout, total))
        return false;
    int64_t table_size = 0;
    int32_t *table = time_table(in->t, in->n, &table_size);
    ScreenJob job = {in->n, in->t, NULL, (int32_t)in->rows, quantized.pairs, quantized.factors,
        table, table_size, GRID_DAYS, g->count, g->period, g->nbins, (float)n_trans,
        layout.tile_count, layout.tiles, layout.partials, layout.group_count, layout.groups, total,
        offsets, g->lo};
    ScreenTop *cells = kx_alloc(sizeof(ScreenTop) * (size_t)(total + 1));
    double device = profile_now();
    parallel_leave();
    bool screened = layout.partials == 0 || gpu_screen(&job, cells);
    parallel_enter();
    if (layout.partials)
        gpu_tally(GPU_SCREEN, screened);
    if (!screened)
        return false;
    profile_add(PROFILE_GPU, device);
    profile_add(PROFILE_SCREEN, start);
    start = profile_now();
    ResolveJob resolve = {in, table, table_size, g, cells, offsets, n_trans, threshold, out};
    int64_t blocks = (g->count + RESOLVE_BLOCK - 1) / RESOLVE_BLOCK;
    int64_t wanted = blocks - 1 < RESOLVE_HELPERS ? blocks - 1 : RESOLVE_HELPERS;
    parallel_run((int)wanted, blocks, resolve_block, &resolve);
    profile_add(PROFILE_RESOLVE, start);
    return true;
}
