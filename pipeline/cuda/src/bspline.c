#include "bspline.h"

#include <math.h>
#include <string.h>

Vec linspace(double start, double stop, int64_t count) {
    Vec y = vec_new(count);
    if (count == 1) {
        y.v[0] = start;
        return y;
    }
    double step = (stop - start) / (double)(count - 1);
    for (int64_t i = 0; i < count; i++)
        y.v[i] = (double)i * step + start;
    y.v[count - 1] = stop;
    return y;
}

int64_t bspline_interval(const double *knots, int64_t knot_count, double x) {
    int64_t low = 3, high = knot_count - 5;
    if (x >= knots[high + 1])
        return high;
    while (low < high) {
        int64_t mid = (low + high + 1) / 2;
        if (knots[mid] <= x)
            low = mid;
        else
            high = mid - 1;
    }
    return low;
}

void bspline_basis(const double *knots, int64_t interval, double x, double basis[4]) {
    double previous[4];
    basis[0] = 1.0;
    for (int j = 1; j <= 3; j++) {
        memcpy(previous, basis, sizeof(double) * (size_t)j);
        basis[0] = 0.0;
        for (int n = 1; n <= j; n++) {
            double right = knots[interval + n], left = knots[interval + n - j];
            if (right == left) {
                basis[n] = 0.0;
                continue;
            }
            double w = previous[n - 1] / (right - left);
            basis[n - 1] += w * (right - x);
            basis[n] = w * (x - left);
        }
    }
}

void solve_banded_spd(double *band, int64_t n, int width, double *rhs) {
    int stride = width + 1;
    for (int64_t i = 0; i < n; i++) {
        double diagonal = band[i * stride];
        for (int k = 1; k <= width && k <= i; k++) {
            double l = band[(i - k) * stride + k];
            diagonal -= l * l;
        }
        kx_require(diagonal > 0, "spline normal matrix is not positive definite");
        double root = sqrt(diagonal);
        band[i * stride] = root;
        for (int d = 1; d <= width && i + d < n; d++) {
            double value = band[i * stride + d];
            for (int k = 1; k <= width - d && k <= i; k++)
                value -= band[(i - k) * stride + k] * band[(i - k) * stride + k + d];
            band[i * stride + d] = value / root;
        }
    }
    for (int64_t i = 0; i < n; i++) {
        double value = rhs[i];
        for (int k = 1; k <= width && k <= i; k++)
            value -= band[(i - k) * stride + k] * rhs[i - k];
        rhs[i] = value / band[i * stride];
    }
    for (int64_t i = n - 1; i >= 0; i--) {
        double value = rhs[i];
        for (int d = 1; d <= width && i + d < n; d++)
            value -= band[i * stride + d] * rhs[i + d];
        rhs[i] = value / band[i * stride];
    }
}

Vec spline_fit_knots(Vec time, Vec flux, const bool *use, Vec knots, double ridge) {
    int64_t coefficients = knots.n - 4;
    double *band = kx_zalloc(sizeof(double) * (size_t)(coefficients * 4));
    double *rhs = kx_zalloc(sizeof(double) * (size_t)coefficients);
    int64_t *interval = kx_alloc(sizeof(int64_t) * (size_t)time.n);
    double *basis = kx_alloc(sizeof(double) * (size_t)(time.n * 4));
    for (int64_t i = 0; i < time.n; i++) {
        interval[i] = bspline_interval(knots.v, knots.n, time.v[i]);
        bspline_basis(knots.v, interval[i], time.v[i], basis + i * 4);
        if (use && !use[i])
            continue;
        int64_t first = interval[i] - 3;
        for (int a = 0; a < 4; a++) {
            rhs[first + a] += basis[i * 4 + a] * flux.v[i];
            for (int b = a; b < 4; b++)
                band[(first + a) * 4 + (b - a)] += basis[i * 4 + a] * basis[i * 4 + b];
        }
    }
    for (int64_t c = 0; c < coefficients; c++)
        band[c * 4] += ridge;
    solve_banded_spd(band, coefficients, 3, rhs);
    Vec fit = vec_new(time.n);
    for (int64_t i = 0; i < time.n; i++) {
        int64_t first = interval[i] - 3;
        double value = 0.0;
        for (int a = 0; a < 4; a++)
            value += basis[i * 4 + a] * rhs[first + a];
        fit.v[i] = value;
    }
    return fit;
}

Vec spline_trend(Vec time, Vec flux, double spacing) {
    int64_t n = time.n;
    double span = time.v[n - 1] - time.v[0];
    int64_t inner = (int64_t)(span / spacing) - 1;
    if (inner < 0)
        inner = 0;
    if (n < 20 || inner < 1)
        return vec_fill(n, vec_median(flux));
    Vec interior = linspace(time.v[0], time.v[n - 1], inner + 2);
    Vec knots = vec_new(inner + 8);
    for (int i = 0; i < 4; i++) {
        knots.v[i] = time.v[0];
        knots.v[inner + 4 + i] = time.v[n - 1];
    }
    for (int64_t i = 0; i < inner; i++)
        knots.v[4 + i] = interior.v[i + 1];
    return spline_fit_knots(time, flux, NULL, knots, 1e-10 * (double)n);
}
