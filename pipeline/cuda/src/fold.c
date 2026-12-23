#include "fold.h"
#include "profile.h"

#include <math.h>
#include <string.h>

static FoldBackend backend;

void fold_set_backend(FoldBackend chosen) { backend = chosen; }

static double screen_limit(double bar) { return bar * bar * (1.0 - 1e-12); }

static int32_t plain_best_bin(
    int32_t width, int32_t nb, const double *sums, int32_t j, double n_trans, double *bar) {
    double limit = screen_limit(*bar);
    int32_t arg = -1;
    for (int32_t b = 0; b < nb; b++) {
        const double *cell = sums + (int64_t)b * width;
        double numerator = cell[1 + 2 * j];
        if (cell[0] < n_trans || !(numerator > 0.0))
            continue;
        double denominator = cell[2 + 2 * j];
        if (!(numerator * numerator > limit * denominator))
            continue;
        double mes = numerator / sqrt(denominator);
        if (mes > *bar) {
            *bar = mes;
            limit = screen_limit(mes);
            arg = b;
        }
    }
    return arg;
}

static bool general_best_bin(int32_t width, int32_t nb, const double *sums, int32_t j,
    double n_trans, double *best, int32_t *arg) {
    double cell_max = 0.0;
    *arg = 0;
    for (int32_t b = 0; b < nb; b++) {
        const double *cell = sums + (int64_t)b * width;
        double numerator = 0.0, denominator = 1.0;
        if (!(cell[0] < n_trans)) {
            numerator = cell[1 + 2 * j];
            denominator = cell[2 + 2 * j];
        }
        double mes = numerator / sqrt(denominator);
        if (isnan(mes))
            return false;
        if (b == 0 || mes > cell_max) {
            cell_max = mes;
            *arg = b;
        }
    }
    *best = cell_max;
    return true;
}

void fold_evaluate(int32_t m, int32_t width, int32_t nb, const double *sums, int32_t lo,
    double n_trans, double threshold, bool plain, double *out_mes, int32_t *out_dur,
    int32_t *out_bin) {
    double max_mes = threshold;
    int32_t best_dur = -1, best_bin = -1;
    for (int32_t j = 0; j < m; j++) {
        if (plain) {
            double bar = max_mes;
            int32_t arg = plain_best_bin(width, nb, sums, j, n_trans, &bar);
            if (arg < 0)
                continue;
            max_mes = bar;
            best_dur = lo + j;
            best_bin = arg;
            continue;
        }
        double cell_max = 0.0;
        int32_t arg = 0;
        if (general_best_bin(width, nb, sums, j, n_trans, &cell_max, &arg) && cell_max > max_mes) {
            max_mes = cell_max;
            best_dur = lo + j;
            best_bin = arg;
        }
    }
    *out_mes = max_mes;
    *out_dur = best_dur;
    *out_bin = best_bin;
}

static double *interleave(const FoldInput *in, int32_t lo, int32_t m) {
    int64_t width = 2 * m + 1;
    double *rows = kx_alloc(sizeof(double) * (size_t)(in->n * width));
    for (int64_t i = 0; i < in->n; i++) {
        rows[i * width] = 1.0;
        for (int32_t j = 0; j < m; j++) {
            rows[i * width + 1 + 2 * j] = in->num[(int64_t)(lo + j) * in->n + i];
            rows[i * width + 2 + 2 * j] = in->den[(int64_t)(lo + j) * in->n + i];
        }
    }
    return rows;
}

bool fold_rows_plain(const FoldInput *in, int32_t lo, int32_t m) {
    for (int64_t i = (int64_t)lo * in->n; i < (int64_t)(lo + m) * in->n; i++)
        if (!isfinite(in->num[i]) || !isfinite(in->den[i]) || !(in->den[i] > 0.0))
            return false;
    return true;
}

enum { FOLD_CHUNK = 512, FOLD_BLOCK = 64, FOLD_BUDGET = 1 << 20 };

typedef struct {
    double period;
    double scale;
    double cycle;
    int32_t nb;
    double *sums;
} Fold;

static inline void accumulate(const double *restrict t, const double *restrict rows, int64_t first,
    int64_t last, int32_t width, Fold *f) {
    double k = f->cycle, period = f->period;
    for (int64_t i = first; i < last; i++) {
        double r = fma(-k, period, t[i]);
        while (r >= period)
            r = fma(-(k += 1.0), period, t[i]);
        while (r < 0.0)
            r = fma(-(k -= 1.0), period, t[i]);
        int32_t ix = (int32_t)(r * f->scale);
        ix -= ix == f->nb;
        double *restrict cell = f->sums + (int64_t)ix * width;
        const double *restrict row = rows + i * width;
        for (int32_t j = 0; j < width; j++)
            cell[j] += row[j];
    }
    f->cycle = k;
}

static void accumulate_width(
    const double *t, const double *rows, int64_t first, int64_t last, int32_t width, Fold *f) {
    switch (width) {
    case 3: accumulate(t, rows, first, last, 3, f); break;
    case 5: accumulate(t, rows, first, last, 5, f); break;
    case 7: accumulate(t, rows, first, last, 7, f); break;
    case 9: accumulate(t, rows, first, last, 9, f); break;
    case 11: accumulate(t, rows, first, last, 11, f); break;
    case 13: accumulate(t, rows, first, last, 13, f); break;
    case 15: accumulate(t, rows, first, last, 15, f); break;
    default: accumulate(t, rows, first, last, width, f); break;
    }
}

static int64_t block_end(const SearchGrid *g, int64_t q, int64_t end, int32_t width) {
    int64_t last = q, cells = 0;
    while (last < end && last - q < FOLD_BLOCK) {
        int64_t need = (int64_t)g->nbins[last] * width;
        if (last > q && (cells + need) * 8 > FOLD_BUDGET)
            break;
        cells += need;
        last++;
    }
    return last;
}

static void fold_block(const FoldInput *in, const double *rows, int32_t width, const SearchGrid *g,
    int64_t q, int64_t last, double *memory, Fold *folds) {
    int64_t offset = 0;
    for (int64_t b = q; b < last; b++) {
        Fold *f = &folds[b - q];
        *f = (Fold){
            g->period[b], (double)g->nbins[b] / g->period[b], 0.0, g->nbins[b], memory + offset};
        offset += (int64_t)g->nbins[b] * width;
    }
    memset(memory, 0, sizeof(double) * (size_t)offset);
    for (int64_t first = 0; first < in->n; first += FOLD_CHUNK) {
        int64_t stop = first + FOLD_CHUNK < in->n ? first + FOLD_CHUNK : in->n;
        for (int64_t b = 0; b < last - q; b++)
            accumulate_width(in->t, rows, first, stop, width, &folds[b]);
    }
}

static int64_t group_end(const SearchGrid *g, int64_t p, int64_t last) {
    int64_t end = p;
    while (end < last && g->lo[end] == g->lo[p] && g->hi[end] == g->hi[p])
        end++;
    return end;
}

static void fold_group(const FoldInput *in, const SearchGrid *g, int64_t p, int64_t end,
    double n_trans, double threshold, FoldResult *out) {
    int32_t m = g->hi[p] - g->lo[p];
    bool plain = threshold >= 0.0 && fold_rows_plain(in, g->lo[p], m);
    if (m <= 0) {
        for (int64_t q = p; q < end; q++) {
            out->mes[q] = threshold;
            out->dur[q] = -1;
            out->bin[q] = -1;
        }
        return;
    }
    int32_t width = 2 * m + 1, largest = 0;
    for (int64_t q = p; q < end; q++)
        largest = g->nbins[q] > largest ? g->nbins[q] : largest;
    double *rows = interleave(in, g->lo[p], m);
    double *memory = kx_alloc(sizeof(double) * ((size_t)largest * (size_t)width + FOLD_BUDGET / 8));
    Fold folds[FOLD_BLOCK];
    for (int64_t q = p; q < end;) {
        int64_t last = block_end(g, q, end, width);
        fold_block(in, rows, width, g, q, last, memory, folds);
        for (int64_t b = q; b < last; b++)
            fold_evaluate(m, width, g->nbins[b], folds[b - q].sums, g->lo[p], n_trans, threshold,
                plain, out->mes + b, out->dur + b, out->bin + b);
        q = last;
    }
}

void fold_search_cpu(const FoldInput *in, const SearchGrid *g, int64_t first, int64_t last,
    double n_trans, double threshold, FoldResult *out) {
    for (int64_t p = first; p < last;) {
        int64_t end = group_end(g, p, last);
        fold_group(in, g, p, end, n_trans, threshold, out);
        p = end;
    }
}

FoldResult fold_search(const FoldInput *in, const SearchGrid *g, double n_trans, double threshold) {
    FoldResult out = {kx_alloc(sizeof(double) * (size_t)(g->count + 1)),
        kx_alloc(sizeof(int32_t) * (size_t)(g->count + 1)),
        kx_alloc(sizeof(int32_t) * (size_t)(g->count + 1))};
    if (backend && backend(in, g, n_trans, threshold, &out))
        return out;
    double start = profile_now();
    fold_search_cpu(in, g, 0, g->count, n_trans, threshold, &out);
    profile_add(PROFILE_FOLD, start);
    return out;
}
