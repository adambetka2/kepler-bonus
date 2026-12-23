#include "wavelet.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static const double DB2_LOW[4] = {
    -0x1.76cf5d0b09954p-4, 0x1.4498517a7b355p-3, 0x1.2ed9eba16132ap-1, 0x1.5db3d742c2655p-2};
static const double DB2_HIGH[4] = {
    -0x1.5db3d742c2655p-2, 0x1.2ed9eba16132ap-1, -0x1.4498517a7b355p-3, -0x1.76cf5d0b09954p-4};
enum { MAX_LEVEL = 14 };

Matrix matrix_new(int64_t rows, int64_t n) {
    return (Matrix){rows, n, kx_alloc(sizeof(double) * (size_t)(rows * n > 0 ? rows * n : 1))};
}

double *matrix_row(Matrix m, int64_t row) { return m.v + row * m.n; }

static void swt_interior(const double *restrict input, const double *restrict filter, int64_t step,
    int64_t begin, int64_t end, double *restrict output) {
    double f0 = filter[0], f1 = filter[1], f2 = filter[2], f3 = filter[3];
    const double *restrict a = input + 2 * step;
    const double *restrict b = input + step;
    const double *restrict c = input;
    const double *restrict d = input - step;
    for (int64_t o = begin; o < end; o++) {
        double sum = fma(f0, a[o], 0.0);
        sum = fma(f1, b[o], sum);
        sum = fma(f2, c[o], sum);
        output[o] = fma(f3, d[o], sum);
    }
}

static void swt_level(int64_t n, const double *restrict input, const double *restrict filter,
    int64_t step, double *restrict output) {
    int64_t span = 4 * step;
    kx_require(span <= n, "wavelet filter longer than signal");
    double f0 = filter[0], f1 = filter[1], f2 = filter[2], f3 = filter[3];
    for (int64_t o = 0; o < step; o++) {
        double sum = fma(f0, input[2 * step + o], 0.0);
        sum = fma(f1, input[step + o], sum);
        sum = fma(f2, input[o], sum);
        output[o] = fma(f3, input[n + o - step], sum);
    }
    int64_t mid_end = n - 2 * step;
    swt_interior(input, filter, step, step, mid_end, output);
    for (int64_t o = mid_end; o < n; o++) {
        int64_t i = 2 * step + o;
        double sum = 0.0;
        int64_t top = (i - n) / step;
        if (top > 3)
            top = 3;
        for (int64_t t = top; t >= 0; t--)
            sum = fma(filter[t], input[i - n - t * step], sum);
        for (int64_t t = top + 1; t < 4; t++)
            sum = fma(filter[t], input[i - t * step], sum);
        output[o] = sum;
    }
}

static int64_t wavelet_levels(int64_t n, int64_t most) {
    int64_t log2n = 0;
    while (((int64_t)1 << (log2n + 1)) <= n)
        log2n++;
    kx_require(
        ((int64_t)1 << log2n) == n && log2n >= 2, "wavelet length %lld is not 2^k", (long long)n);
    return log2n - 1 < most ? log2n - 1 : most;
}

Matrix ocwt(const double *x, int64_t n) { return ocwt_levels(x, n, MAX_LEVEL); }

Matrix ocwt_levels(const double *x, int64_t n, int64_t most) {
    int64_t levels = wavelet_levels(n, most);
    Matrix out = matrix_new(levels + 1, n);
    double *approximation = kx_alloc(sizeof(double) * (size_t)n);
    double *next = kx_alloc(sizeof(double) * (size_t)n);
    memcpy(approximation, x, sizeof(double) * (size_t)n);
    for (int64_t level = 1; level <= levels; level++) {
        int64_t step = (int64_t)1 << (level - 1);
        swt_level(n, approximation, DB2_HIGH, step, matrix_row(out, level - 1));
        swt_level(n, approximation, DB2_LOW, step, next);
        double *swap = approximation;
        approximation = next;
        next = swap;
    }
    memcpy(matrix_row(out, levels), approximation, sizeof(double) * (size_t)n);
    return out;
}

Matrix ocwt_sparse(const double *x, int64_t n, int64_t most) {
    int64_t lo = n, hi = 0;
    for (int64_t i = 0; i < n; i++) {
        if (x[i] == 0.0 && !signbit(x[i]))
            continue;
        if (i < lo)
            lo = i;
        hi = i + 1;
    }
    if (lo >= hi)
        return (Matrix){wavelet_levels(n, most) + 1, n,
            kx_zalloc(sizeof(double) * (size_t)((wavelet_levels(n, most) + 1) * n))};
    int64_t levels = wavelet_levels(n, most);
    Matrix out = {levels + 1, n, kx_zalloc(sizeof(double) * (size_t)((levels + 1) * n))};
    double *approximation = kx_zalloc(sizeof(double) * (size_t)n);
    double *next = kx_zalloc(sizeof(double) * (size_t)n);
    memcpy(approximation + lo, x + lo, sizeof(double) * (size_t)(hi - lo));
    bool sparse = true;
    for (int64_t level = 1; level <= levels; level++) {
        int64_t step = (int64_t)1 << (level - 1);
        double *detail = matrix_row(out, level - 1);
        if (sparse && lo >= 3 * step && hi + 3 * step <= n) {
            int64_t next_lo = lo - 2 * step, next_hi = hi + step;
            swt_interior(approximation, DB2_HIGH, step, next_lo, next_hi, detail);
            swt_interior(approximation, DB2_LOW, step, next_lo, next_hi, next);
            lo = next_lo;
            hi = next_hi;
        } else {
            sparse = false;
            swt_level(n, approximation, DB2_HIGH, step, detail);
            swt_level(n, approximation, DB2_LOW, step, next);
        }
        double *swap = approximation;
        approximation = next;
        next = swap;
    }
    memcpy(matrix_row(out, levels), approximation, sizeof(double) * (size_t)n);
    return out;
}

typedef struct {
    int64_t words;
    int64_t swords;
    int32_t *count;
    uint64_t *bits;
    uint64_t *summary;
} Multiset;

typedef struct {
    int64_t n_cap;
    int64_t w_cap;
    int64_t s_cap;
    int32_t *count;
    uint64_t *bits;
    uint64_t *summary;
} KthScratch;

static _Thread_local KthScratch kth_scratch;

static Multiset kth_multiset(int64_t n) {
    int64_t words = (n + 63) / 64;
    int64_t swords = (words + 63) / 64;
    if (kth_scratch.n_cap < n) {
        int64_t cap = kth_scratch.n_cap ? kth_scratch.n_cap : 1024;
        while (cap < n)
            cap *= 2;
        free(kth_scratch.count);
        kth_scratch.count = kx_heap(sizeof(int32_t) * (size_t)cap);
        kth_scratch.n_cap = cap;
    }
    if (kth_scratch.w_cap < words) {
        int64_t cap = kth_scratch.w_cap ? kth_scratch.w_cap : 64;
        while (cap < words)
            cap *= 2;
        free(kth_scratch.bits);
        kth_scratch.bits = kx_heap(sizeof(uint64_t) * (size_t)cap);
        kth_scratch.w_cap = cap;
    }
    if (kth_scratch.s_cap < swords) {
        int64_t cap = kth_scratch.s_cap ? kth_scratch.s_cap : 16;
        while (cap < swords)
            cap *= 2;
        free(kth_scratch.summary);
        kth_scratch.summary = kx_heap(sizeof(uint64_t) * (size_t)cap);
        kth_scratch.s_cap = cap;
    }
    if (n > 0)
        memset(kth_scratch.count, 0, sizeof(int32_t) * (size_t)n);
    if (words > 0)
        memset(kth_scratch.bits, 0, sizeof(uint64_t) * (size_t)words);
    if (swords > 0)
        memset(kth_scratch.summary, 0, sizeof(uint64_t) * (size_t)swords);
    return (Multiset){words, swords, kth_scratch.count, kth_scratch.bits, kth_scratch.summary};
}

static inline int64_t next_set(const Multiset *s, int64_t x) {
    int64_t w = (x + 1) >> 6;
    if (w >= s->words)
        return -1;
    uint64_t m = s->bits[w] & (~0ULL << ((x + 1) & 63));
    if (m)
        return (w << 6) + __builtin_ctzll(m);
    w++;
    if (w >= s->words)
        return -1;
    int64_t sw = w >> 6;
    uint64_t sm = s->summary[sw] & (~0ULL << (w & 63));
    while (!sm) {
        if (++sw >= s->swords)
            return -1;
        sm = s->summary[sw];
    }
    w = (sw << 6) + __builtin_ctzll(sm);
    return (w << 6) + __builtin_ctzll(s->bits[w]);
}

static inline int64_t previous_set(const Multiset *s, int64_t x) {
    if (x <= 0)
        return -1;
    int64_t w = (x - 1) >> 6;
    uint64_t m = s->bits[w] & (~0ULL >> (63 - ((x - 1) & 63)));
    if (m)
        return (w << 6) + 63 - __builtin_clzll(m);
    w--;
    if (w < 0)
        return -1;
    int64_t sw = w >> 6;
    uint64_t sm = s->summary[sw] & (~0ULL >> (63 - (w & 63)));
    while (!sm) {
        if (--sw < 0)
            return -1;
        sm = s->summary[sw];
    }
    w = (sw << 6) + 63 - __builtin_clzll(sm);
    return (w << 6) + 63 - __builtin_clzll(s->bits[w]);
}

static inline int32_t reflected_rank(const int32_t *rank, int64_t r, int64_t half, int64_t n) {
    if (r >= half)
        return rank[r - half];
    if (n == 1)
        return rank[0];
    int64_t period = 2 * n - 2, index = (half - r) % period;
    if (index >= n)
        index = period - index;
    return rank[index];
}

typedef struct {
    int64_t cur;
    int64_t below;
} Cursor;

static void prefill_cycles(Multiset *s, const int32_t *rank, int64_t n, int64_t half) {
    int64_t period = n == 1 ? 1 : 2 * n - 2;
    int64_t cycles = half / period, remain = half % period;
    for (int64_t j = 0; j < n; j++)
        s->count[rank[j]] = (int32_t)(cycles * (j == 0 || j == n - 1 ? 1 : 2));
    for (int64_t d = 1; d <= remain; d++) {
        int64_t j = d < n ? d : period - d;
        s->count[rank[j]]++;
    }
    memset(s->bits, 0xff, (size_t)s->words * sizeof(uint64_t));
    if (n & 63)
        s->bits[s->words - 1] >>= 64 - (n & 63);
    memset(s->summary, 0xff, (size_t)s->swords * sizeof(uint64_t));
    if (s->words & 63)
        s->summary[s->swords - 1] >>= 64 - (s->words & 63);
}

static inline void remove_rank(Multiset *s, Cursor *c, int64_t y) {
    if (--s->count[y] == 0) {
        int64_t w = y >> 6;
        uint64_t b = s->bits[w] & ~(1ULL << (y & 63));
        s->bits[w] = b;
        if (b == 0)
            s->summary[w >> 6] &= ~(1ULL << (w & 63));
    }
    if (y < c->cur) {
        c->below--;
        return;
    }
    if (y != c->cur || s->count[y] != 0)
        return;
    int64_t next = next_set(s, y);
    if (next >= 0) {
        c->cur = next;
        return;
    }
    c->cur = previous_set(s, y);
    if (c->cur >= 0)
        c->below -= s->count[c->cur];
}

static inline void add_rank(Multiset *s, Cursor *c, int64_t x) {
    if (s->count[x]++ == 0) {
        int64_t w = x >> 6;
        uint64_t prev = s->bits[w];
        s->bits[w] = prev | (1ULL << (x & 63));
        if (prev == 0)
            s->summary[w >> 6] |= 1ULL << (w & 63);
    }
    if (c->cur < 0) {
        c->cur = x;
        c->below = 0;
    } else if (x < c->cur) {
        c->below++;
    }
}

static inline void seek(const Multiset *s, Cursor *c, int64_t k) {
    while (k < c->below) {
        c->cur = previous_set(s, c->cur);
        c->below -= s->count[c->cur];
    }
    while (k >= c->below + s->count[c->cur]) {
        c->below += s->count[c->cur];
        c->cur = next_set(s, c->cur);
    }
}

static void running_kth_dense(
    const int32_t *rank, int64_t n, const double *sorted, int64_t window, double *out) {
    int64_t half = window / 2;
    Multiset s = kth_multiset(n);
    int32_t *cnt = s.count;
    int64_t period = n == 1 ? 1 : 2 * n - 2;
    int64_t cycles = half / period, remain = half % period;
    for (int64_t j = 0; j < n; j++)
        cnt[rank[j]] = (int32_t)(cycles * (j == 0 || j == n - 1 ? 1 : 2));
    for (int64_t d = 1; d <= remain; d++) {
        int64_t j = d < n ? d : period - d;
        cnt[rank[j]]++;
    }
    int64_t cur = 0, below = 0;
    for (int64_t j = 0; j < n; j++) {
        int32_t x = rank[j];
        cnt[x]++;
        if (x < cur)
            below++;
        int64_t k = (half + j + 1) / 2;
        while (k < below) {
            cur--;
            below -= cnt[cur];
        }
        while (k >= below + cnt[cur]) {
            below += cnt[cur];
            cur++;
        }
        out[j] = sorted[cur];
    }
}

static void running_kth(int64_t len, const int32_t *rank, int64_t n, const double *sorted,
    int64_t window, double *out) {
    int64_t half = window / 2;
    if (n > 0 && half >= (n == 1 ? 1 : 2 * n - 2) && len <= window) {
        running_kth_dense(rank, n, sorted, window, out);
        return;
    }
    Multiset s = kth_multiset(n > 0 ? n : 1);
    Cursor c = {-1, 0};
    int64_t first = 0;
    if (n > 0 && half >= (n == 1 ? 1 : 2 * n - 2)) {
        prefill_cycles(&s, rank, n, half);
        c.cur = 0;
        first = half;
    }
    int64_t fast_start = window + half;
    int64_t head_end = fast_start < len ? fast_start : len;
    for (int64_t r = first; r < head_end; r++) {
        if (r >= window)
            remove_rank(&s, &c, reflected_rank(rank, r - window, half, n));
        add_rank(&s, &c, reflected_rank(rank, r, half, n));
        if (r < half)
            continue;
        seek(&s, &c, r < window ? (r + 1) / 2 : half);
        out[r - half] = sorted[c.cur];
    }
    for (int64_t r = head_end; r < len; r++) {
        remove_rank(&s, &c, rank[r - window - half]);
        add_rank(&s, &c, rank[r - half]);
        seek(&s, &c, half);
        out[r - half] = sorted[c.cur];
    }
}

typedef struct {
    uint64_t key;
    int32_t idx;
} RankItem;

static inline uint64_t rank_key(double v) {
    if (isnan(v))
        return UINT64_MAX;
    double canonical = v == 0.0 ? 0.0 : v;
    uint64_t bits;
    memcpy(&bits, &canonical, sizeof(bits));
    return bits >> 63 ? ~bits : bits | (UINT64_C(1) << 63);
}

static void rank_insertion(RankItem *a, int64_t lo, int64_t hi) {
    for (int64_t i = lo + 1; i <= hi; i++) {
        RankItem v = a[i];
        int64_t j = i;
        while (j > lo && a[j - 1].key > v.key) {
            a[j] = a[j - 1];
            j--;
        }
        a[j] = v;
    }
}

static int64_t rank_partition(RankItem *a, int64_t lo, int64_t hi) {
    int64_t mid = lo + ((hi - lo) >> 1);
    if (a[mid].key < a[lo].key) {
        RankItem t = a[mid];
        a[mid] = a[lo];
        a[lo] = t;
    }
    if (a[hi].key < a[lo].key) {
        RankItem t = a[hi];
        a[hi] = a[lo];
        a[lo] = t;
    }
    if (a[hi].key < a[mid].key) {
        RankItem t = a[hi];
        a[hi] = a[mid];
        a[mid] = t;
    }
    uint64_t pivot = a[mid].key;
    int64_t i = lo, j = hi;
    for (;;) {
        while (a[i].key < pivot)
            i++;
        while (a[j].key > pivot)
            j--;
        if (i >= j)
            return j;
        RankItem t = a[i];
        a[i++] = a[j];
        a[j--] = t;
    }
}

static void rank_sort_small(RankItem *a, int64_t n) {
    int64_t stack_lo[64], stack_hi[64];
    int top = 0;
    stack_lo[top] = 0;
    stack_hi[top++] = n - 1;
    while (top > 0) {
        top--;
        int64_t lo = stack_lo[top], hi = stack_hi[top];
        while (hi - lo > 24) {
            int64_t j = rank_partition(a, lo, hi);
            if (j - lo < hi - j) {
                stack_lo[top] = j + 1;
                stack_hi[top++] = hi;
                hi = j;
            } else {
                stack_lo[top] = lo;
                stack_hi[top++] = j;
                lo = j + 1;
            }
        }
        if (hi > lo)
            rank_insertion(a, lo, hi);
    }
}

Ranking ranking_new(const double *x, int64_t n) {
    kx_require(n > 0, "running median of an empty sequence");
    Ranking r = {n, kx_alloc(sizeof(int32_t) * (size_t)n), kx_alloc(sizeof(double) * (size_t)n)};
    if (n <= 4096) {
        RankItem items[4096];
        for (int64_t i = 0; i < n; i++)
            items[i] = (RankItem){rank_key(x[i]), (int32_t)i};
        rank_sort_small(items, n);
        for (int64_t i = 0; i < n; i++) {
            r.rank[items[i].idx] = (int32_t)i;
            r.sorted[i] = x[items[i].idx];
        }
        return r;
    }
    int64_t *order = kx_alloc(sizeof(int64_t) * (size_t)n);
    argsort_stable(x, n, order);
    for (int64_t i = 0; i < n; i++) {
        r.rank[order[i]] = (int32_t)i;
        r.sorted[i] = x[order[i]];
    }
    return r;
}

void running_median_ranked(const Ranking *r, int64_t window, double *out) {
    running_kth(r->n + window / 2, r->rank, r->n, r->sorted, window, out);
}

void running_median(const double *x, int64_t n, int64_t window, double *out) {
    Ranking r = ranking_new(x, n);
    running_median_ranked(&r, window, out);
}

Ranking magnitude_ranking(const double *x, int64_t n) {
    double *magnitude = kx_alloc(sizeof(double) * (size_t)n);
    for (int64_t j = 0; j < n; j++)
        magnitude[j] = fabs(x[j]);
    return ranking_new(magnitude, n);
}

static void interp_grid(int64_t n, int64_t m, const double *xp, const double *fp, double *out) {
    double *slopes = kx_alloc(sizeof(double) * (size_t)m);
    for (int64_t j = 0; j + 1 < m; j++)
        slopes[j] = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
    int64_t j = 0;
    for (int64_t i = 0; i < n; i++) {
        double x = (double)i;
        while (j + 1 < m && xp[j + 1] <= x)
            j++;
        if (x < xp[0])
            out[i] = fp[0];
        else if (j == m - 1 || x == xp[j])
            out[i] = fp[j];
        else
            out[i] = slopes[j] * (x - xp[j]) + fp[j];
    }
}

static void decimated_median(const double *x, int64_t n, int64_t window, double *sig) {
    double dx = (double)window / (double)MAD_WINDOW;
    int64_t m = (int64_t)((double)n / dx);
    kx_require(m >= 2 && m <= n, "decimated whitening window out of range");
    double *xp = kx_alloc(sizeof(double) * (size_t)m);
    double *values = kx_alloc(sizeof(double) * (size_t)m);
    double *median = kx_alloc(sizeof(double) * (size_t)m);
    double step = (double)n / (double)(m - 1);
    for (int64_t j = 0; j < m; j++)
        xp[j] = (double)j * step;
    xp[m - 1] = (double)n;
    for (int64_t j = 0; j < m; j++) {
        double t = xp[j];
        int64_t k = (int64_t)t;
        double value = k >= n - 1 ? x[n - 1]
            : t == (double)k      ? x[k]
                                  : (x[k + 1] - x[k]) * (t - (double)k) + x[k];
        values[j] = fabs(value);
    }
    running_median(values, m, MAD_WINDOW, median);
    for (int64_t j = 0; j < m; j++)
        median[j] = 1.4826 * median[j];
    interp_grid(n, m, xp, median, sig);
}

int64_t mad_window_key(int64_t n, int64_t window) {
    if (window < MAD_WINDOW)
        return window;
    double dx = (double)window / (double)MAD_WINDOW;
    return -(int64_t)((double)n / dx);
}

void mad_weights(
    const double *x, int64_t n, int64_t window, const Ranking *magnitude, double *sig2) {
    if (window < MAD_WINDOW) {
        running_median_ranked(magnitude, window, sig2);
        for (int64_t j = 0; j < n; j++)
            sig2[j] = 1.4826 * sig2[j];
    } else {
        decimated_median(x, n, window, sig2);
    }
    bool zero = false;
    for (int64_t j = 0; j < n; j++)
        zero |= sig2[j] == 0.0;
    if (zero) {
        double fill = median_of(sig2, n);
        for (int64_t j = 0; j < n; j++)
            if (sig2[j] == 0.0)
                sig2[j] = fill;
    }
    for (int64_t j = 0; j < n; j++)
        sig2[j] = 1.0 / (sig2[j] * sig2[j]);
}
