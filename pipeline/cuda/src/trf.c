#include "trf.h"

#include "svd.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define TRF_EPS 2.220446049250313e-16
#define TRF_RSTEP 1.4901161193847656e-08
#define TRF_TOL 1e-8
#define TRF_NONE (-1)
#define TRF_P CURVE_MAX_PARAMS

typedef struct {
    CurveModel model;
    void *context;
    int64_t m;
    int n;
    int bounded;
    const double *y;
    double *transform;
    double lb[TRF_P];
    double ub[TRF_P];
    double *block;
    double *f;
    double *f_new;
    double *jac;
    double *aug;
    double *rhs;
    double *u;
    double *w;
    int64_t nfev;
    int64_t njev;
    int64_t max_nfev;
    double x[TRF_P];
    double g[TRF_P];
    double v[TRF_P];
    double dv[TRF_P];
    double d[TRF_P];
    double diag_h[TRF_P];
    double g_h[TRF_P];
    double cost;
    double delta;
    double alpha;
    double g_norm;
    int termination;
    SvdProjection svd;
} Fit;

typedef struct {
    double x[TRF_P];
    double h[TRF_P];
    double value;
} Candidate;

typedef struct {
    double x[TRF_P];
    double cost;
    double reduction;
} Trial;

typedef struct {
    double a;
    double b;
    double c;
} Quadratic;

typedef struct {
    double phi;
    double prime;
} Secular;

static int is_nan(double x) { return x != x; }
static int is_finite(double x) { return x - x == 0.0; }
static double magnitude(double x) { return x < 0.0 ? -x : x; }
static double py_max(double a, double b) { return b > a ? b : a; }
static double py_min(double a, double b) { return b < a ? b : a; }
static double norm(const double *x, int64_t n) { return sqrt(lsq_dot(x, x, n)); }

static double np_maximum(double a, double b) {
    if (is_nan(a) || is_nan(b))
        return a + b;
    return a > b ? a : b;
}

static double np_minimum(double a, double b) {
    if (is_nan(a) || is_nan(b))
        return a + b;
    return a < b ? a : b;
}

static double np_min(const double *x, int n) {
    double smallest = x[0];
    for (int i = 0; i < n; i++) {
        if (is_nan(x[i]))
            return x[i];
        if (x[i] < smallest)
            smallest = x[i];
    }
    return smallest;
}

static double np_sum(const double *x, int n) {
    if (n == 8)
        return ((x[0] + x[1]) + (x[2] + x[3])) + ((x[4] + x[5]) + (x[6] + x[7]));
    double sum = 0.0;
    for (int i = 0; i < n; i++)
        sum += x[i];
    return sum;
}

static void split(double a, double *high, double *low) {
    double t = 134217729.0 * a;
    *high = t - (t - a);
    *low = a - *high;
}

static void two_product(double a, double b, double *product, double *error) {
    double a_high, a_low, b_high, b_low;
    *product = a * b;
    split(a, &a_high, &a_low);
    split(b, &b_high, &b_low);
    *error = ((a_high * b_high - *product) + a_high * b_low + a_low * b_high) + a_low * b_low;
}

static double cube(double x) {
    double square, square_error, product, product_error;
    two_product(x, x, &square, &square_error);
    two_product(square, x, &product, &product_error);
    if (!is_finite(product) || !is_finite(product_error))
        return product;
    return product + (product_error + square_error * x);
}

static double next_toward(double from, double to) {
    if (is_nan(from) || is_nan(to))
        return from + to;
    if (from == to)
        return to;
    uint64_t bits;
    if (from == 0.0) {
        bits = 1;
        memcpy(&from, &bits, sizeof(bits));
        return to > 0.0 ? from : -from;
    }
    memcpy(&bits, &from, sizeof(bits));
    if ((from < to) == (from > 0.0))
        bits++;
    else
        bits--;
    memcpy(&from, &bits, sizeof(bits));
    return from;
}

static double copy_sign(double value, double sign) {
    uint64_t bits;
    memcpy(&bits, &sign, sizeof(bits));
    double size = magnitude(value);
    return bits >> 63 ? -size : size;
}

static int all_finite(const double *x, int64_t n) {
    for (int64_t i = 0; i < n; i++)
        if (!is_finite(x[i]))
            return 0;
    return 1;
}

static int in_bounds(const Fit *fit, const double *x) {
    for (int i = 0; i < fit->n; i++)
        if (!(x[i] >= fit->lb[i] && x[i] <= fit->ub[i]))
            return 0;
    return 1;
}

static int active_constraint(double x, double lb, double ub, double rstep) {
    if (rstep == 0.0)
        return x >= ub ? 1 : (x <= lb ? -1 : 0);
    double lower_dist = x - lb, upper_dist = ub - x;
    double lower_threshold = rstep * np_maximum(1.0, magnitude(lb));
    double upper_threshold = rstep * np_maximum(1.0, magnitude(ub));
    int active = 0;
    if (is_finite(lb) && lower_dist <= np_minimum(upper_dist, lower_threshold))
        active = -1;
    if (is_finite(ub) && upper_dist <= np_minimum(lower_dist, upper_threshold))
        active = 1;
    return active;
}

static double feasible_value(double x, double lb, double ub, double rstep) {
    int active = active_constraint(x, lb, ub, rstep);
    double value = x;
    if (active == -1)
        value = rstep == 0.0 ? next_toward(lb, ub) : lb + rstep * np_maximum(1.0, magnitude(lb));
    if (active == 1)
        value = rstep == 0.0 ? next_toward(ub, lb) : ub - rstep * np_maximum(1.0, magnitude(ub));
    if (value < lb || value > ub)
        value = 0.5 * (lb + ub);
    return value;
}

static void make_strictly_feasible(const Fit *fit, const double *x, double rstep, double *out) {
    for (int i = 0; i < fit->n; i++)
        out[i] = feasible_value(x[i], fit->lb[i], fit->ub[i], rstep);
}

static int residual(const Fit *fit, const double *x, double *out) {
    if (fit->model(fit->context, x, out) != 0)
        return -1;
    for (int64_t i = 0; i < fit->m; i++) {
        double difference = out[i] - fit->y[i];
        out[i] = fit->transform ? fit->transform[i] * difference : difference;
    }
    return 0;
}

static double bounded_difference_step(double x, double h, double lb, double ub) {
    double lower_dist = x - lb, upper_dist = ub - x;
    double moved = x + h;
    int violated = moved < lb || moved > ub;
    int fitting = magnitude(h) <= np_maximum(lower_dist, upper_dist);
    if (violated && fitting)
        h = -h;
    if (!fitting && upper_dist >= lower_dist)
        h = upper_dist;
    if (!fitting && upper_dist < lower_dist)
        h = -lower_dist;
    return h;
}

static void difference_steps(const Fit *fit, const double *x, double *h) {
    for (int i = 0; i < fit->n; i++) {
        double sign = x[i] >= 0.0 ? 1.0 : -1.0;
        h[i] = TRF_RSTEP * sign * np_maximum(1.0, magnitude(x[i]));
        if (fit->bounded)
            h[i] = bounded_difference_step(x[i], h[i], fit->lb[i], fit->ub[i]);
    }
}

static int jacobian(Fit *fit, const double *x, const double *f0) {
    double h[TRF_P] = {0.0};
    difference_steps(fit, x, h);
    for (int i = 0; i < fit->n; i++) {
        double shifted[TRF_P];
        for (int j = 0; j < fit->n; j++)
            shifted[j] = x[j] + (j == i ? h[i] : 0.0);
        double dx = shifted[i] - x[i];
        double *column = fit->jac + (int64_t)i * fit->m;
        if (residual(fit, shifted, column) != 0)
            return -1;
        for (int64_t r = 0; r < fit->m; r++)
            column[r] = (column[r] - f0[r]) / dx;
    }
    fit->njev++;
    return 0;
}

static void gradient(Fit *fit) {
    for (int j = 0; j < fit->n; j++)
        fit->g[j] = lsq_dot(fit->jac + (int64_t)j * fit->m, fit->f, fit->m);
}

static void scaling_vector(Fit *fit) {
    for (int i = 0; i < fit->n; i++) {
        fit->v[i] = 1.0;
        fit->dv[i] = 0.0;
        if (fit->g[i] < 0.0 && is_finite(fit->ub[i])) {
            fit->v[i] = fit->ub[i] - fit->x[i];
            fit->dv[i] = -1.0;
        }
        if (fit->g[i] > 0.0 && is_finite(fit->lb[i])) {
            fit->v[i] = fit->x[i] - fit->lb[i];
            fit->dv[i] = 1.0;
        }
    }
}

static double scaled_gradient_norm(const Fit *fit) {
    double largest = 0.0;
    for (int i = 0; i < fit->n; i++) {
        double value = magnitude(fit->g[i] * fit->v[i]);
        if (is_nan(value))
            return value;
        if (i == 0 || value > largest)
            largest = value;
    }
    return largest;
}

static void scale_space(Fit *fit) {
    for (int i = 0; i < fit->n; i++) {
        fit->d[i] = sqrt(fit->v[i]);
        fit->diag_h[i] = fit->g[i] * fit->dv[i];
        fit->g_h[i] = fit->d[i] * fit->g[i];
    }
}

static CurveStatus factorize(Fit *fit) {
    int n = fit->n;
    int64_t m = fit->m, rows = m + n;
    for (int j = 0; j < n; j++) {
        double *column = fit->aug + (int64_t)j * rows;
        const double *source = fit->jac + (int64_t)j * m;
        for (int64_t r = 0; r < m; r++)
            column[r] = source[r] * fit->d[j];
        for (int k = 0; k < n; k++)
            column[m + k] = k == j ? sqrt(fit->diag_h[j]) : 0.0;
    }
    memcpy(fit->rhs, fit->f, sizeof(double) * (size_t)m);
    for (int k = 0; k < n; k++)
        fit->rhs[m + k] = 0.0;
    if (!all_finite(fit->aug, rows * n))
        return CURVE_INVALID;
    svd_project(fit->aug, rows, n, fit->rhs, &fit->svd);
    return CURVE_OK;
}

static void v_times(const SvdProjection *svd, const double *w, double *p) {
    int n = svd->n;
    for (int row = 0; row < n; row++) {
        double sum = 0.0;
        for (int col = 0; col < n; col++)
            sum += svd->v[col * n + row] * w[col];
        p[row] = -sum;
    }
}

static Secular secular(const double *suf, const double *s, int n, double alpha, double delta) {
    double w[TRF_P], terms[TRF_P];
    for (int i = 0; i < n; i++) {
        double denom = s[i] * s[i] + alpha;
        w[i] = suf[i] / denom;
        terms[i] = suf[i] * suf[i] / cube(denom);
    }
    double p_norm = norm(w, n);
    Secular out = {p_norm - delta, -np_sum(terms, n) / p_norm};
    return out;
}

static double default_alpha(double lower, double upper) {
    return py_max(0.001 * upper, sqrt(lower * upper));
}

static double refine_alpha(const double *suf, const double *s, int n, double delta, double alpha,
    double lower, double upper) {
    for (int it = 0; it < 10; it++) {
        if (alpha < lower || alpha > upper)
            alpha = default_alpha(lower, upper);
        Secular value = secular(suf, s, n, alpha, delta);
        if (value.phi < 0.0)
            upper = alpha;
        double ratio = value.phi / value.prime;
        lower = py_max(lower, alpha - ratio);
        alpha -= (value.phi + delta) * ratio / delta;
        if (magnitude(value.phi) < 0.01 * delta)
            break;
    }
    return alpha;
}

static void solve_trust_region(Fit *fit, double *p_h) {
    const SvdProjection *svd = &fit->svd;
    int n = fit->n;
    double suf[TRF_P] = {0.0}, w[TRF_P] = {0.0};
    for (int i = 0; i < n; i++)
        suf[i] = svd->s[i] * svd->uf[i];
    int full_rank = fit->m >= n && svd->s[n - 1] > TRF_EPS * (double)fit->m * svd->s[0];
    if (full_rank) {
        for (int i = 0; i < n; i++)
            w[i] = svd->uf[i] / svd->s[i];
        v_times(svd, w, p_h);
        if (norm(p_h, n) <= fit->delta) {
            fit->alpha = 0.0;
            return;
        }
    }
    double upper = norm(suf, n) / fit->delta;
    double lower = 0.0;
    if (full_rank) {
        Secular at_zero = secular(suf, svd->s, n, 0.0, fit->delta);
        lower = -at_zero.phi / at_zero.prime;
    }
    double alpha = fit->alpha;
    if (!full_rank && alpha == 0.0)
        alpha = default_alpha(lower, upper);
    alpha = refine_alpha(suf, svd->s, n, fit->delta, alpha, lower, upper);
    for (int i = 0; i < n; i++)
        w[i] = suf[i] / (svd->s[i] * svd->s[i] + alpha);
    v_times(svd, w, p_h);
    double scale = fit->delta / norm(p_h, n);
    for (int i = 0; i < n; i++)
        p_h[i] *= scale;
    fit->alpha = alpha;
}

static void scaled_jacobian_times(const Fit *fit, const double *s, double *out) {
    int64_t m = fit->m;
    for (int64_t r = 0; r < m; r++)
        out[r] = 0.0;
    for (int j = 0; j < fit->n; j++) {
        const double *column = fit->jac + (int64_t)j * m;
        double scale = fit->d[j], component = s[j];
        for (int64_t r = 0; r < m; r++)
            out[r] += column[r] * scale * component;
    }
}

static double weighted_dot(const double *a, const double *weight, const double *b, int n) {
    double sum = 0.0;
    for (int i = 0; i < n; i++)
        sum += a[i] * weight[i] * b[i];
    return sum;
}

static double evaluate_quadratic(const Fit *fit, const double *s) {
    scaled_jacobian_times(fit, s, fit->u);
    double q = lsq_dot(fit->u, fit->u, fit->m);
    q += weighted_dot(s, fit->diag_h, s, fit->n);
    double l = lsq_dot(s, fit->g_h, fit->n);
    return 0.5 * q + l;
}

static Quadratic line_quadratic(const Fit *fit, const double *s, const double *s0) {
    int n = fit->n;
    int64_t m = fit->m;
    Quadratic q;
    scaled_jacobian_times(fit, s, fit->w);
    q.a = lsq_dot(fit->w, fit->w, m);
    q.a += weighted_dot(s, fit->diag_h, s, n);
    q.a *= 0.5;
    q.b = lsq_dot(fit->g_h, s, n);
    q.c = 0.0;
    if (!s0)
        return q;
    scaled_jacobian_times(fit, s0, fit->u);
    q.b += lsq_dot(fit->u, fit->w, m);
    q.c = 0.5 * lsq_dot(fit->u, fit->u, m) + lsq_dot(fit->g_h, s0, n);
    q.b += weighted_dot(s0, fit->diag_h, s, n);
    q.c += 0.5 * weighted_dot(s0, fit->diag_h, s0, n);
    return q;
}

static double minimize_line(Quadratic q, double lower, double upper, double *value) {
    double t[3] = {lower, upper, 0.0}, y[3];
    int count = 2;
    if (q.a != 0.0) {
        double extremum = -0.5 * q.b / q.a;
        if (lower < extremum && extremum < upper)
            t[count++] = extremum;
    }
    int best = 0;
    for (int k = 0; k < count; k++) {
        y[k] = t[k] * (q.a * t[k] + q.b) + q.c;
        if (is_nan(y[k])) {
            best = k;
            break;
        }
        if (y[k] < y[best])
            best = k;
    }
    *value = y[best];
    return t[best];
}

static double step_to_bound(const Fit *fit, const double *x, const double *s, int *hits) {
    double steps[TRF_P] = {0};
    for (int i = 0; i < fit->n; i++) {
        steps[i] = INFINITY;
        if (s[i] != 0.0)
            steps[i] = np_maximum((fit->lb[i] - x[i]) / s[i], (fit->ub[i] - x[i]) / s[i]);
    }
    double smallest = np_min(steps, fit->n);
    for (int i = 0; hits && i < fit->n; i++)
        hits[i] = steps[i] == smallest ? (s[i] > 0.0) - (s[i] < 0.0) : 0;
    return smallest;
}

static int intersect_trust_region(
    const double *x, const double *s, int n, double delta, double *far) {
    double a = lsq_dot(s, s, n);
    if (a == 0.0)
        return -1;
    double b = lsq_dot(x, s, n);
    double c = lsq_dot(x, x, n) - delta * delta;
    if (c > 0.0)
        return -1;
    double d = sqrt(b * b - a * c);
    double q = -(b + copy_sign(d, b));
    double t1 = q / a, t2 = c / q;
    *far = t1 < t2 ? t2 : t1;
    return 0;
}

static CurveStatus reflected_candidate(const Fit *fit, const double *p, const double *p_h,
    double p_stride, double theta, Candidate *r) {
    int n = fit->n;
    double on_bound[TRF_P], to_tr = 0.0;
    for (int i = 0; i < n; i++)
        on_bound[i] = fit->x[i] + p[i];
    if (intersect_trust_region(p_h, r->h, n, fit->delta, &to_tr) != 0)
        return CURVE_INVALID;
    double to_bound = step_to_bound(fit, on_bound, r->x, NULL);
    double stride = py_min(to_bound, to_tr);
    double lower = 0.0, upper = -1.0;
    if (stride > 0.0) {
        lower = (1.0 - theta) * p_stride / stride;
        upper = stride == to_bound ? theta * to_bound : to_tr;
    }
    r->value = INFINITY;
    if (!(lower <= upper))
        return CURVE_OK;
    Quadratic q = line_quadratic(fit, r->h, p_h);
    stride = minimize_line(q, lower, upper, &r->value);
    for (int i = 0; i < n; i++) {
        r->h[i] *= stride;
        r->h[i] += p_h[i];
        r->x[i] = r->h[i] * fit->d[i];
    }
    return CURVE_OK;
}

static void gradient_candidate(const Fit *fit, double theta, Candidate *ag) {
    int n = fit->n;
    for (int i = 0; i < n; i++) {
        ag->h[i] = -fit->g_h[i];
        ag->x[i] = fit->d[i] * ag->h[i];
    }
    double to_tr = fit->delta / norm(ag->h, n);
    double to_bound = step_to_bound(fit, fit->x, ag->x, NULL);
    double stride = to_bound < to_tr ? theta * to_bound : to_tr;
    Quadratic q = line_quadratic(fit, ag->h, NULL);
    stride = minimize_line(q, 0.0, stride, &ag->value);
    for (int i = 0; i < n; i++) {
        ag->h[i] *= stride;
        ag->x[i] *= stride;
    }
}

static CurveStatus select_step(const Fit *fit, Candidate *p, double theta, Candidate *out) {
    int n = fit->n;
    double moved[TRF_P];
    for (int i = 0; i < n; i++)
        moved[i] = fit->x[i] + p->x[i];
    if (in_bounds(fit, moved)) {
        p->value = evaluate_quadratic(fit, p->h);
        *out = *p;
        return CURVE_OK;
    }
    int hits[TRF_P];
    double p_stride = step_to_bound(fit, fit->x, p->x, hits);
    Candidate r, ag;
    for (int i = 0; i < n; i++) {
        r.h[i] = hits[i] != 0 ? -p->h[i] : p->h[i];
        r.x[i] = fit->d[i] * r.h[i];
        p->x[i] *= p_stride;
        p->h[i] *= p_stride;
    }
    if (reflected_candidate(fit, p->x, p->h, p_stride, theta, &r) != CURVE_OK)
        return CURVE_INVALID;
    for (int i = 0; i < n; i++) {
        p->x[i] *= theta;
        p->h[i] *= theta;
    }
    p->value = evaluate_quadratic(fit, p->h);
    gradient_candidate(fit, theta, &ag);
    if (p->value < r.value && p->value < ag.value)
        *out = *p;
    else if (r.value < p->value && r.value < ag.value)
        *out = r;
    else
        *out = ag;
    return CURVE_OK;
}

static double update_radius(
    double delta, double actual, double predicted, double step_norm, int bound_hit, double *ratio) {
    if (predicted > 0.0)
        *ratio = actual / predicted;
    else if (predicted == actual && actual == 0.0)
        *ratio = 1.0;
    else
        *ratio = 0.0;
    if (*ratio < 0.25)
        return 0.25 * step_norm;
    if (*ratio > 0.75 && bound_hit)
        return delta * 2.0;
    return delta;
}

static int check_termination(double dF, double F, double dx_norm, double x_norm, double ratio) {
    int ftol_satisfied = dF < TRF_TOL * F && ratio > 0.25;
    int xtol_satisfied = dx_norm < TRF_TOL * (TRF_TOL + x_norm);
    if (ftol_satisfied && xtol_satisfied)
        return 4;
    if (ftol_satisfied)
        return 2;
    if (xtol_satisfied)
        return 3;
    return TRF_NONE;
}

static CurveStatus evaluate_trial(Fit *fit, const Candidate *step, Trial *trial) {
    int n = fit->n;
    double moved[TRF_P];
    for (int i = 0; i < n; i++)
        moved[i] = fit->x[i] + step->x[i];
    make_strictly_feasible(fit, moved, 0.0, trial->x);
    if (residual(fit, trial->x, fit->f_new) != 0)
        return CURVE_MODEL_FAILED;
    fit->nfev++;
    double step_h_norm = norm(step->h, n);
    if (!all_finite(fit->f_new, fit->m)) {
        fit->delta = 0.25 * step_h_norm;
        return CURVE_OK;
    }
    trial->cost = 0.5 * lsq_dot(fit->f_new, fit->f_new, fit->m);
    trial->reduction = fit->cost - trial->cost;
    double ratio = 0.0;
    double delta_new = update_radius(fit->delta, trial->reduction, -step->value, step_h_norm,
        step_h_norm > 0.95 * fit->delta, &ratio);
    fit->termination =
        check_termination(trial->reduction, fit->cost, norm(step->x, n), norm(fit->x, n), ratio);
    if (fit->termination != TRF_NONE)
        return CURVE_OK;
    fit->alpha *= fit->delta / delta_new;
    fit->delta = delta_new;
    return CURVE_OK;
}

static CurveStatus search(Fit *fit, double theta, Trial *trial) {
    trial->reduction = -1.0;
    while (trial->reduction <= 0.0 && fit->nfev < fit->max_nfev) {
        Candidate p = {{0.0}, {0.0}, 0.0}, step;
        solve_trust_region(fit, p.h);
        for (int i = 0; i < fit->n; i++)
            p.x[i] = fit->d[i] * p.h[i];
        CurveStatus status = select_step(fit, &p, theta, &step);
        if (status == CURVE_OK)
            status = evaluate_trial(fit, &step, trial);
        if (status != CURVE_OK)
            return status;
        if (fit->termination != TRF_NONE)
            break;
    }
    return CURVE_OK;
}

static CurveStatus accept(Fit *fit, const Trial *trial) {
    double *previous = fit->f;
    memcpy(fit->x, trial->x, sizeof(double) * (size_t)fit->n);
    fit->f = fit->f_new;
    fit->f_new = previous;
    fit->cost = trial->cost;
    if (jacobian(fit, fit->x, fit->f) != 0)
        return CURVE_MODEL_FAILED;
    gradient(fit);
    return CURVE_OK;
}

static CurveStatus iterate(Fit *fit) {
    for (;;) {
        scaling_vector(fit);
        fit->g_norm = scaled_gradient_norm(fit);
        if (fit->g_norm < TRF_TOL)
            fit->termination = 1;
        if (fit->termination != TRF_NONE || fit->nfev == fit->max_nfev)
            return CURVE_OK;
        scale_space(fit);
        CurveStatus status = factorize(fit);
        Trial trial = {{0.0}, 0.0, -1.0};
        if (status == CURVE_OK)
            status = search(fit, py_max(0.995, 1.0 - fit->g_norm), &trial);
        if (status == CURVE_OK && trial.reduction > 0.0)
            status = accept(fit, &trial);
        if (status != CURVE_OK)
            return status;
    }
}

static CurveStatus start(Fit *fit, const double *p0) {
    int n = fit->n;
    double scaled[TRF_P];
    make_strictly_feasible(fit, p0, 1e-10, fit->x);
    if (residual(fit, fit->x, fit->f) != 0)
        return CURVE_MODEL_FAILED;
    if (!all_finite(fit->f, fit->m))
        return CURVE_INVALID;
    fit->nfev = 1;
    if (jacobian(fit, fit->x, fit->f) != 0)
        return CURVE_MODEL_FAILED;
    fit->cost = 0.5 * lsq_dot(fit->f, fit->f, fit->m);
    gradient(fit);
    scaling_vector(fit);
    for (int i = 0; i < n; i++)
        scaled[i] = fit->x[i] / sqrt(fit->v[i]);
    fit->delta = norm(scaled, n);
    if (fit->delta == 0.0)
        fit->delta = 1.0;
    fit->alpha = 0.0;
    fit->termination = TRF_NONE;
    return CURVE_OK;
}

static CurveStatus conclude(Fit *fit) {
    if (fit->termination == TRF_NONE)
        fit->termination = 0;
    if (fit->termination == 0)
        return CURVE_NOT_FOUND;
    if (!all_finite(fit->jac, (int64_t)fit->n * fit->m))
        return CURVE_INVALID;
    return CURVE_OK;
}

static CurveStatus allocate(Fit *fit, const double *sigma) {
    int64_t m = fit->m, n = fit->n;
    if (m > INT64_MAX / 64)
        return CURVE_NO_MEMORY;
    int64_t count = m * (6 + 2 * n) + n * n + n;
    fit->block = malloc(sizeof(double) * (size_t)count);
    if (!fit->block)
        return CURVE_NO_MEMORY;
    fit->f = fit->block;
    fit->f_new = fit->f + m;
    fit->u = fit->f_new + m;
    fit->w = fit->u + m;
    fit->jac = fit->w + m;
    fit->aug = fit->jac + n * m;
    fit->rhs = fit->aug + (m + n) * n;
    fit->transform = NULL;
    if (sigma) {
        fit->transform = fit->rhs + m + n;
        for (int64_t i = 0; i < m; i++)
            fit->transform[i] = 1.0 / sigma[i];
    }
    return CURVE_OK;
}

static CurveStatus prepare(Fit *fit, int64_t m, const double *ydata, CurveOptions options) {
    int n = options.n;
    if (n < 1 || n > TRF_P || m < 1 || options.max_nfev < 0 || !options.p0 || !ydata)
        return CURVE_INVALID;
    if (!all_finite(ydata, m))
        return CURVE_INVALID;
    fit->m = m;
    fit->n = n;
    fit->y = ydata;
    fit->max_nfev = options.max_nfev > 0 ? options.max_nfev : 100 * (int64_t)n;
    fit->bounded = 0;
    for (int i = 0; i < n; i++) {
        fit->lb[i] = options.lower ? options.lower[i] : -INFINITY;
        fit->ub[i] = options.upper ? options.upper[i] : INFINITY;
        fit->x[i] = options.p0[i];
        if (fit->lb[i] != -INFINITY || fit->ub[i] != INFINITY)
            fit->bounded = 1;
    }
    for (int i = 0; i < n; i++)
        if (fit->lb[i] >= fit->ub[i])
            return CURVE_INVALID;
    return in_bounds(fit, options.p0) ? CURVE_OK : CURVE_INVALID;
}

static void report_fit(const Fit *fit, CurveReport *report) {
    report->nfev = fit->nfev;
    report->njev = fit->njev;
    report->termination = fit->termination;
    report->cost = fit->cost;
    report->optimality = fit->g_norm;
}

CurveStatus curve_fit_trf(CurveModel model, void *context, int64_t m, const double *ydata,
    const double *sigma, CurveOptions options, double *popt, CurveReport *report) {
    Fit fit;
    memset(&fit, 0, sizeof(fit));
    fit.model = model;
    fit.context = context;
    fit.termination = TRF_NONE;
    CurveStatus status = model ? prepare(&fit, m, ydata, options) : CURVE_INVALID;
    if (status == CURVE_OK)
        status = allocate(&fit, sigma);
    if (status == CURVE_OK)
        status = start(&fit, options.p0);
    if (status == CURVE_OK)
        status = iterate(&fit);
    if (status == CURVE_OK)
        status = conclude(&fit);
    for (int i = 0; i < options.n && i < TRF_P; i++)
        popt[i] = fit.x[i];
    if (report)
        report_fit(&fit, report);
    free(fit.block);
    return status;
}
