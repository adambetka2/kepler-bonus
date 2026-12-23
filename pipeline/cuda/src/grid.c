#include "grid.h"

#include "kmath.h"

#include <math.h>
#include <string.h>

static const double D_LEASTSQ = 0.15;
static const double DURATION_LOW = 0.25;
static const double DURATION_HIGH = 1.5;
static const double MIN_TEMPLATE_CADENCES = 2.0;

double floor_divide(double a, double b) {
    double mod = fmod(a, b);
    double div = (a - mod) / b;
    if (mod != 0.0 && ((b < 0) != (mod < 0)))
        div -= 1.0;
    if (div == 0.0)
        return copysign(0.0, a / b);
    double floored = floor(div);
    if (div - floored > 0.5)
        floored += 1.0;
    return floored;
}

static double cube_root(double x) { return km_pow(x, 1.0 / 3.0); }

Vec template_bank(Vec time, double exposure, double density, double min_transits) {
    double baseline = vec_max(time) - vec_min(time);
    double max_period = baseline / min_transits;
    double max_dur =
        13.0 / 24.0 * cube_root(max_period / 365.0) * km_pow(density, -1.0 / 3.0) * DURATION_HIGH;
    if (max_dur > 1.5)
        max_dur = 1.5;
    Vec bank = vec_new(98);
    int64_t m = 0;
    for (int k = 2; k < 100; k++) {
        double value = floor_divide(exposure * km_pow(1.1, (double)k), exposure) * exposure;
        if (m == 0 || value != bank.v[m - 1])
            bank.v[m++] = value;
    }
    int64_t kept = 0;
    for (int64_t i = 0; i < m; i++)
        if (bank.v[i] < max_dur && bank.v[i] > (MIN_TEMPLATE_CADENCES - 0.5) * exposure)
            bank.v[kept++] = bank.v[i];
    bank.n = kept;
    return bank;
}

Vec period_sampling(Vec time, double density, double min_transits, double low, double high) {
    double p_min = 0.25 / sqrt(density);
    double baseline = vec_max(time) - vec_min(time);
    double n_tr = min_transits > 1 ? min_transits - 1 : min_transits;
    double limit = baseline / n_tr;
    double density_term = km_pow(density, -1.0 / 3.0);
    int64_t capacity = 1024, count = 0;
    double *out = kx_alloc(sizeof(double) * (size_t)capacity);
    double pt = p_min;
    for (;;) {
        if (pt < high && pt > low) {
            if (count == capacity) {
                out = kx_grow(
                    out, sizeof(double) * (size_t)capacity, sizeof(double) * (size_t)capacity * 2);
                capacity *= 2;
            }
            out[count++] = pt;
        }
        if (!(pt < limit))
            break;
        double d_dur = D_LEASTSQ * (13.0 / 24.0) * cube_root(pt / 365.0) * density_term;
        pt += 4.0 * d_dur * (pt / baseline);
    }
    return (Vec){out, count};
}

SearchGrid search_grid(Vec periods, Vec tdurs, double exposure, double density) {
    double buffer = (13.0 / 24.0) * cube_root(1.0 / 365.0) * km_pow(density, -1.0 / 3.0);
    double min_buff = buffer * DURATION_LOW, max_buff = buffer * DURATION_HIGH;
    SearchGrid g = {periods.n, kx_alloc(sizeof(double) * (size_t)(periods.n + 1)),
        kx_alloc(sizeof(int32_t) * (size_t)(periods.n + 1)),
        kx_alloc(sizeof(int32_t) * (size_t)(periods.n + 1)),
        kx_alloc(sizeof(int32_t) * (size_t)(periods.n + 1))};
    for (int64_t i = 0; i < periods.n; i++) {
        double p = periods.v[periods.n - 1 - i];
        double root = cube_root(p);
        int64_t lo = search_left(tdurs.v, tdurs.n, root * min_buff);
        int64_t hi = search_right(tdurs.v, tdurs.n, root * max_buff);
        int64_t third = search_left(tdurs.v, tdurs.n, p / 3.0);
        if (third < hi)
            hi = third;
        int64_t count = hi > lo ? hi - lo : 0;
        if (count == 0)
            lo = 0;
        double bins = floor_divide(p, exposure) + 1;
        kx_require(bins < 2147483647.0, "Phase-bin count exceeds the kernel range");
        g.period[i] = p;
        g.lo[i] = (int32_t)lo;
        g.hi[i] = (int32_t)(lo + count);
        g.nbins[i] = (int32_t)bins;
    }
    return g;
}

void active_rows(const SearchGrid *grid, int64_t durations, bool *active) {
    memset(active, 0, (size_t)durations);
    for (int64_t i = 0; i < grid->count; i++)
        for (int32_t d = grid->lo[i]; d < grid->hi[i]; d++)
            active[d] = true;
}
