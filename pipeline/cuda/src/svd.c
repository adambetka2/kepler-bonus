#include "svd.h"

#include <math.h>

#define SVD_EPS 2.220446049250313e-16
#define SVD_SWEEPS 64

static double magnitude(double x) { return x < 0.0 ? -x : x; }

static double dot_short(const double *a, const double *b, int n) {
    double sum = 0.0;
    for (int i = 0; i < n; i++)
        sum += a[i] * b[i];
    return sum;
}

static double dot_block(const double *a, const double *b, int64_t n) {
    double r[8];
    for (int k = 0; k < 8; k++)
        r[k] = a[k] * b[k];
    int64_t i = 8;
    for (; i + 8 <= n; i += 8)
        for (int k = 0; k < 8; k++)
            r[k] += a[i + k] * b[i + k];
    double sum = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; i++)
        sum += a[i] * b[i];
    return sum;
}

double lsq_dot(const double *a, const double *b, int64_t n) {
    if (n < 8)
        return dot_short(a, b, (int)n);
    if (n <= 128)
        return dot_block(a, b, n);
    int64_t half = n / 2;
    half -= half % 8;
    return lsq_dot(a, b, half) + lsq_dot(a + half, b + half, n - half);
}

static double householder(double *x, int64_t length) {
    double alpha = x[0];
    double tail = lsq_dot(x + 1, x + 1, length - 1);
    if (tail == 0.0)
        return 0.0;
    double beta = sqrt(alpha * alpha + tail);
    if (alpha >= 0.0)
        beta = -beta;
    double scale = 1.0 / (alpha - beta);
    for (int64_t i = 1; i < length; i++)
        x[i] *= scale;
    x[0] = beta;
    return (beta - alpha) / beta;
}

static void reflect(const double *v, int64_t length, double tau, double *y) {
    double t = -tau * lsq_dot(v, y, length);
    for (int64_t i = 0; i < length; i++)
        y[i] += v[i] * t;
}

static void triangularize(double *a, int64_t rows, int n, double *rhs) {
    for (int k = 0; k < n; k++) {
        double *column = a + (int64_t)k * rows + k;
        int64_t length = rows - k;
        double tau = householder(column, length);
        if (tau == 0.0)
            continue;
        double diagonal = column[0];
        column[0] = 1.0;
        for (int j = k + 1; j < n; j++)
            reflect(column, length, tau, a + (int64_t)j * rows + k);
        reflect(column, length, tau, rhs + k);
        column[0] = diagonal;
    }
}

static void rotate(double *a, double *b, int n, double c, double s) {
    for (int k = 0; k < n; k++) {
        double x = a[k], y = b[k];
        a[k] = c * x - s * y;
        b[k] = s * x + c * y;
    }
}

static double rotation_tangent(double zeta) {
    double size = magnitude(zeta);
    double t = size > 1e150 ? 0.5 / size : 1.0 / (size + sqrt(1.0 + size * size));
    return zeta < 0.0 ? -t : t;
}

static int orthogonalize(double *r, double *v, int n, int i, int j) {
    double *a = r + i * n, *b = r + j * n;
    double alpha = dot_short(a, a, n), beta = dot_short(b, b, n), gamma = dot_short(a, b, n);
    if (magnitude(gamma) <= SVD_EPS * n * sqrt(alpha) * sqrt(beta))
        return 0;
    double t = rotation_tangent((beta - alpha) / (2.0 * gamma));
    double c = 1.0 / sqrt(1.0 + t * t);
    rotate(a, b, n, c, c * t);
    rotate(v + i * n, v + j * n, n, c, c * t);
    return 1;
}

static int jacobi_sweep(double *r, double *v, int n) {
    int rotated = 0;
    for (int i = 0; i + 1 < n; i++)
        for (int j = i + 1; j < n; j++)
            rotated |= orthogonalize(r, v, n, i, j);
    return rotated;
}

static void load_triangle(const double *a, int64_t rows, int n, double *r, double *v) {
    for (int j = 0; j < n; j++)
        for (int i = 0; i < n; i++) {
            r[j * n + i] = i <= j ? a[(int64_t)j * rows + i] : 0.0;
            v[j * n + i] = i == j ? 1.0 : 0.0;
        }
}

static int largest_remaining(const double *s, const int *taken, int n) {
    int best = -1;
    for (int i = 0; i < n; i++)
        if (!taken[i] && (best < 0 || s[i] > s[best]))
            best = i;
    return best;
}

static void store_sorted(
    const double *s, const double *uf, const double *v, int n, SvdProjection *out) {
    int taken[SVD_MAX_COLUMNS] = {0};
    out->n = n;
    for (int k = 0; k < n; k++) {
        int i = largest_remaining(s, taken, n);
        taken[i] = 1;
        out->s[k] = s[i];
        out->uf[k] = uf[i];
        for (int row = 0; row < n; row++)
            out->v[k * n + row] = v[i * n + row];
    }
}

void svd_project(double *a, int64_t rows, int n, double *rhs, SvdProjection *out) {
    double r[SVD_MAX_COLUMNS * SVD_MAX_COLUMNS], v[SVD_MAX_COLUMNS * SVD_MAX_COLUMNS];
    double s[SVD_MAX_COLUMNS], uf[SVD_MAX_COLUMNS];
    triangularize(a, rows, n, rhs);
    load_triangle(a, rows, n, r, v);
    int sweep = 0;
    while (sweep < SVD_SWEEPS && jacobi_sweep(r, v, n))
        sweep++;
    for (int j = 0; j < n; j++) {
        s[j] = sqrt(dot_short(r + j * n, r + j * n, n));
        uf[j] = s[j] > 0.0 ? dot_short(r + j * n, rhs, n) / s[j] : 0.0;
    }
    store_sorted(s, uf, v, n, out);
}
