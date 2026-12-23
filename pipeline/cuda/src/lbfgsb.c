#include "lbfgsb.h"

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

#define MEMORY 10
#define FTOL 2.2204460492503131e-09
#define PGTOL 1e-5
#define DIFF_STEP 1e-8
#define SQRT_EPS 1.4901161193847656e-08
#define MAX_LINE_STEPS 20
#define STEP_BIG 1.0e10
#define SEARCH_FTOL 1.0e-3
#define SEARCH_GTOL 0.9
#define SEARCH_XTOL 0.1
#define AT(a, ld, i, j) ((a)[(size_t)(i) + (size_t)(ld) * (size_t)(j)])

typedef enum {
    SEARCH_START,
    SEARCH_FG,
    SEARCH_ERROR,
    SEARCH_WARNING,
    SEARCH_CONVERGENCE
} SearchTask;

typedef struct {
    SearchTask task;
    bool brackt;
    int stage;
    double ginit, gtest, gx, gy, finit, fx, fy, stx, sty, stmin, stmax, width, width1;
} Search;

typedef struct {
    double stx, fx, dx, sty, fy, dy, stp;
    bool brackt;
} Bracket;

typedef struct {
    int n, m;
    double *ws, *wy, *sy, *ss, *wt, *wn, *snd;
    double *z, *r, *d, *t, *wv;
    int col, head, itail, iupdat, iter, ifun, iback;
    bool updatd;
    double theta, fold, tol, epsmch, dnorm, dtd, gd, gdold, stp, stpmx, sbgnrm;
    Search search;
} Solver;

typedef struct {
    LbfgsbObjective objective;
    void *context;
    int n;
    int nfev;
    double f;
    double *x, *g, *trial;
} Scalar;

typedef struct {
    Solver solver;
    Scalar scalar;
    double *block;
    double *x, *g;
    double f;
    double reported_f;
    int nit;
} Run;

typedef enum { LINE_FAILED, LINE_TRIAL, LINE_ACCEPTED } LineStatus;

typedef enum { LINE_END_ACCEPTED, LINE_END_RESTART, LINE_END_ABNORMAL, LINE_END_ABORTED } LineEnd;

typedef enum { END_CONVERGED, END_LIMIT, END_ABNORMAL, END_ERROR, END_ABORTED } Ending;

static double max_num(double a, double b) {
    if (isnan(a))
        return b;
    if (isnan(b))
        return a;
    if (a == b)
        return signbit(a) ? b : a;
    return a > b ? a : b;
}

static double min_num(double a, double b) {
    if (isnan(a))
        return b;
    if (isnan(b))
        return a;
    if (a == b)
        return signbit(a) ? a : b;
    return a < b ? a : b;
}

static double dot(int n, const double *x, const double *y) {
    double sum = 0.0;
    for (int i = 0; i < n; i++)
        sum = sum + x[i] * y[i];
    return sum;
}

static void axpy(int n, double a, const double *x, double *y) {
    if (n <= 0 || a == 0.0)
        return;
    for (int i = 0; i < n; i++)
        y[i] = y[i] + a * x[i];
}

static void scal(int n, double a, double *x) {
    for (int i = 0; i < n; i++)
        x[i] = a * x[i];
}

static void copy(int n, const double *from, double *to) {
    if (n > 0)
        memmove(to, from, (size_t)n * sizeof(double));
}

static int cholesky_upper(double *a, int lda, int n) {
    for (int j = 0; j < n; j++) {
        double s = 0.0;
        for (int k = 0; k < j; k++) {
            double t = AT(a, lda, k, j) - dot(k, &AT(a, lda, 0, k), &AT(a, lda, 0, j));
            t = t / AT(a, lda, k, k);
            AT(a, lda, k, j) = t;
            s = s + t * t;
        }
        s = AT(a, lda, j, j) - s;
        if (s <= 0.0)
            return j + 1;
        AT(a, lda, j, j) = sqrt(s);
    }
    return 0;
}

static int zero_diagonal(const double *t, int ldt, int n) {
    for (int i = 0; i < n; i++)
        if (AT(t, ldt, i, i) == 0.0)
            return i + 1;
    return 0;
}

static int solve_transposed_upper(const double *t, int ldt, int n, double *b) {
    int info = zero_diagonal(t, ldt, n);
    if (info != 0)
        return info;
    b[0] = b[0] / AT(t, ldt, 0, 0);
    for (int j = 1; j < n; j++) {
        b[j] = b[j] - dot(j, &AT(t, ldt, 0, j), b);
        b[j] = b[j] / AT(t, ldt, j, j);
    }
    return 0;
}

static int solve_upper(const double *t, int ldt, int n, double *b) {
    int info = zero_diagonal(t, ldt, n);
    if (info != 0)
        return info;
    b[n - 1] = b[n - 1] / AT(t, ldt, n - 1, n - 1);
    for (int j = n - 2; j >= 0; j--) {
        double temp = -b[j + 1];
        axpy(j + 1, temp, &AT(t, ldt, 0, j + 1), b);
        b[j] = b[j] / AT(t, ldt, j, j);
    }
    return 0;
}

static double projected_gradient_norm(int n, const double *g) {
    double norm = 0.0;
    for (int i = 0; i < n; i++) {
        double gi = g[i];
        if (isnan(gi))
            return gi;
        norm = max_num(norm, fabs(gi));
    }
    return norm;
}

static void reset_memory(Solver *s) {
    s->col = 0;
    s->head = 0;
    s->theta = 1.0;
    s->iupdat = 0;
    s->updatd = false;
}

static void cauchy_point(Solver *s, const double *x, const double *g) {
    if (s->sbgnrm <= 0.0) {
        copy(s->n, x, s->z);
        return;
    }
    double f1 = 0.0;
    for (int i = 0; i < s->n; i++) {
        double neggi = -g[i];
        s->d[i] = neggi;
        f1 = f1 - neggi * neggi;
    }
    copy(s->n, x, s->z);
    double f2 = -s->theta * f1;
    double dtm = -f1 / f2;
    if (dtm <= 0.0)
        dtm = 0.0;
    double tsum = 0.0 + dtm;
    axpy(s->n, tsum, s->d, s->z);
}

static void shift_k_blocks(Solver *s) {
    int m = s->m, m2 = 2 * s->m;
    double *wn1 = s->snd;
    for (int jy = 0; jy < m - 1; jy++) {
        int js = m + jy;
        copy(m - 1 - jy, &AT(wn1, m2, jy + 1, jy + 1), &AT(wn1, m2, jy, jy));
        copy(m - 1 - jy, &AT(wn1, m2, js + 1, js + 1), &AT(wn1, m2, js, js));
        copy(m - 1, &AT(wn1, m2, m + 1, jy + 1), &AT(wn1, m2, m, jy));
    }
}

static void update_k_products(Solver *s) {
    int n = s->n, m = s->m, m2 = 2 * s->m, col = s->col;
    double *wn1 = s->snd;
    int newest = s->head + col - 1;
    if (newest >= m)
        newest -= m;
    int iy = col - 1, is = m + col - 1;
    int jpntr = s->head;
    for (int jy = 0; jy < col; jy++) {
        AT(wn1, m2, iy, jy) = dot(n, &AT(s->wy, n, 0, newest), &AT(s->wy, n, 0, jpntr));
        AT(wn1, m2, is, m + jy) = 0.0;
        AT(wn1, m2, is, jy) = 0.0;
        jpntr = (jpntr + 1) % m;
    }
    int ipntr = s->head;
    for (int i = 0; i < col; i++) {
        AT(wn1, m2, m + i, col - 1) = dot(n, &AT(s->ws, n, 0, ipntr), &AT(s->wy, n, 0, newest));
        ipntr = (ipntr + 1) % m;
    }
}

static void assemble_k(Solver *s) {
    int m = s->m, m2 = 2 * s->m, col = s->col;
    const double *wn1 = s->snd;
    double *wn = s->wn;
    for (int iy = 0; iy < col; iy++) {
        int is = col + iy, is1 = m + iy;
        for (int jy = 0; jy <= iy; jy++) {
            AT(wn, m2, jy, iy) = AT(wn1, m2, iy, jy) / s->theta;
            AT(wn, m2, col + jy, is) = AT(wn1, m2, is1, m + jy) * s->theta;
        }
        for (int jy = 0; jy < iy; jy++)
            AT(wn, m2, jy, is) = -AT(wn1, m2, is1, jy);
        for (int jy = iy; jy < col; jy++)
            AT(wn, m2, jy, is) = AT(wn1, m2, is1, jy);
        AT(wn, m2, iy, iy) = AT(wn, m2, iy, iy) + AT(s->sy, m, iy, iy);
    }
}

static int factor_k(Solver *s) {
    int m2 = 2 * s->m, col = s->col;
    double *wn = s->wn;
    if (cholesky_upper(wn, m2, col) != 0)
        return -1;
    for (int js = col; js < 2 * col; js++)
        (void)solve_transposed_upper(wn, m2, col, &AT(wn, m2, 0, js));
    for (int is = col; is < 2 * col; is++)
        for (int js = is; js < 2 * col; js++)
            AT(wn, m2, is, js) =
                AT(wn, m2, is, js) + dot(col, &AT(wn, m2, 0, is), &AT(wn, m2, 0, js));
    if (cholesky_upper(&AT(wn, m2, col, col), m2, col) != 0)
        return -2;
    return 0;
}

static int form_k(Solver *s) {
    if (s->iupdat > s->m)
        shift_k_blocks(s);
    update_k_products(s);
    assemble_k(s);
    return factor_k(s);
}

static void project_on_memory(Solver *s, const double *d) {
    int n = s->n, col = s->col, pointr = s->head;
    for (int i = 0; i < col; i++) {
        const double *wy = &AT(s->wy, n, 0, pointr), *ws = &AT(s->ws, n, 0, pointr);
        double temp1 = 0.0, temp2 = 0.0;
        for (int j = 0; j < n; j++) {
            temp1 = temp1 + wy[j] * d[j];
            temp2 = temp2 + ws[j] * d[j];
        }
        s->wv[i] = temp1;
        s->wv[col + i] = s->theta * temp2;
        pointr = (pointr + 1) % s->m;
    }
}

static void expand_from_memory(Solver *s, double *d) {
    int n = s->n, col = s->col, pointr = s->head;
    for (int jy = 0; jy < col; jy++) {
        const double *wy = &AT(s->wy, n, 0, pointr), *ws = &AT(s->ws, n, 0, pointr);
        for (int i = 0; i < n; i++)
            d[i] = d[i] + wy[i] * s->wv[jy] / s->theta + ws[i] * s->wv[col + jy];
        pointr = (pointr + 1) % s->m;
    }
}

static int subspace_minimization(Solver *s) {
    int m2 = 2 * s->m, col2 = 2 * s->col;
    double *d = s->r;
    project_on_memory(s, d);
    if (solve_transposed_upper(s->wn, m2, col2, s->wv) != 0)
        return -1;
    for (int i = 0; i < s->col; i++)
        s->wv[i] = -s->wv[i];
    if (solve_upper(s->wn, m2, col2, s->wv) != 0)
        return -1;
    expand_from_memory(s, d);
    scal(s->n, 1.0 / s->theta, d);
    for (int i = 0; i < s->n; i++)
        s->z[i] = s->z[i] + d[i];
    return 0;
}

static bool direction_attempt(Solver *s, const double *x, const double *g) {
    if (s->col == 0) {
        cauchy_point(s, x, g);
    } else {
        copy(s->n, x, s->z);
        if (s->updatd && form_k(s) != 0)
            return false;
        for (int i = 0; i < s->n; i++)
            s->r[i] = -g[i];
        if (subspace_minimization(s) != 0)
            return false;
    }
    for (int i = 0; i < s->n; i++)
        s->d[i] = s->z[i] - x[i];
    return true;
}

static void search_direction(Solver *s, const double *x, const double *g) {
    while (!direction_attempt(s, x, g))
        reset_memory(s);
}

static double abs_max3(double a, double b, double c) {
    return max_num(max_num(fabs(a), fabs(b)), fabs(c));
}

static double step_higher_value(const Bracket *b, double fp, double dp) {
    double theta = 3.0 * (b->fx - fp) / (b->stp - b->stx) + b->dx + dp;
    double s = abs_max3(theta, b->dx, dp);
    double gamma = s * sqrt((theta / s) * (theta / s) - (b->dx / s) * (dp / s));
    if (b->stp < b->stx)
        gamma = -gamma;
    double p = (gamma - b->dx) + theta;
    double q = ((gamma - b->dx) + gamma) + dp;
    double r = p / q;
    double stpc = b->stx + r * (b->stp - b->stx);
    double secant = (b->fx - fp) / (b->stp - b->stx) + b->dx;
    double stpq = b->stx + ((b->dx / secant) / 2.0) * (b->stp - b->stx);
    if (fabs(stpc - b->stx) < fabs(stpq - b->stx))
        return stpc;
    return stpc + (stpq - stpc) / 2.0;
}

static double step_sign_change(const Bracket *b, double fp, double dp) {
    double theta = 3.0 * (b->fx - fp) / (b->stp - b->stx) + b->dx + dp;
    double s = abs_max3(theta, b->dx, dp);
    double gamma = s * sqrt((theta / s) * (theta / s) - (b->dx / s) * (dp / s));
    if (b->stp > b->stx)
        gamma = -gamma;
    double p = (gamma - dp) + theta;
    double q = ((gamma - dp) + gamma) + b->dx;
    double r = p / q;
    double stpc = b->stp + r * (b->stx - b->stp);
    double stpq = b->stp + (dp / (dp - b->dx)) * (b->stx - b->stp);
    if (fabs(stpc - b->stp) > fabs(stpq - b->stp))
        return stpc;
    return stpq;
}

static double bracketed_slope_step(const Bracket *b, double stpc, double stpq) {
    double stpf = stpq;
    if (fabs(stpc - b->stp) < fabs(stpq - b->stp))
        stpf = stpc;
    if (b->stp > b->stx)
        return min_num(b->stp + 0.66 * (b->sty - b->stp), stpf);
    return max_num(b->stp + 0.66 * (b->sty - b->stp), stpf);
}

static double step_smaller_slope(
    const Bracket *b, double fp, double dp, double stpmin, double stpmax) {
    double theta = 3.0 * (b->fx - fp) / (b->stp - b->stx) + b->dx + dp;
    double s = abs_max3(theta, b->dx, dp);
    double gamma = s * sqrt(max_num(0.0, (theta / s) * (theta / s) - (b->dx / s) * (dp / s)));
    if (b->stp > b->stx)
        gamma = -gamma;
    double p = (gamma - dp) + theta;
    double q = (gamma + (b->dx - dp)) + gamma;
    double r = p / q;
    double stpc = stpmin;
    if (r < 0.0 && gamma != 0.0)
        stpc = b->stp + r * (b->stx - b->stp);
    else if (b->stp > b->stx)
        stpc = stpmax;
    double stpq = b->stp + (dp / (dp - b->dx)) * (b->stx - b->stp);
    if (b->brackt)
        return bracketed_slope_step(b, stpc, stpq);
    double stpf = stpq;
    if (fabs(stpc - b->stp) > fabs(stpq - b->stp))
        stpf = stpc;
    stpf = min_num(stpmax, stpf);
    return max_num(stpmin, stpf);
}

static double step_flat(const Bracket *b, double fp, double dp, double stpmin, double stpmax) {
    if (!b->brackt)
        return b->stp > b->stx ? stpmax : stpmin;
    double theta = 3.0 * (fp - b->fy) / (b->sty - b->stp) + b->dy + dp;
    double s = abs_max3(theta, b->dy, dp);
    double gamma = s * sqrt((theta / s) * (theta / s) - (b->dy / s) * (dp / s));
    if (b->stp > b->sty)
        gamma = -gamma;
    double p = (gamma - dp) + theta;
    double q = ((gamma - dp) + gamma) + b->dy;
    double r = p / q;
    return b->stp + r * (b->sty - b->stp);
}

static void safeguarded_step(Bracket *b, double fp, double dp, double stpmin, double stpmax) {
    double sgnd = dp * (b->dx / fabs(b->dx));
    double stpf = 0.0;
    if (fp > b->fx) {
        stpf = step_higher_value(b, fp, dp);
        b->brackt = true;
    } else if (sgnd < 0.0) {
        stpf = step_sign_change(b, fp, dp);
        b->brackt = true;
    } else if (fabs(dp) < fabs(b->dx)) {
        stpf = step_smaller_slope(b, fp, dp, stpmin, stpmax);
    } else {
        stpf = step_flat(b, fp, dp, stpmin, stpmax);
    }
    if (fp > b->fx) {
        b->sty = b->stp;
        b->fy = fp;
        b->dy = dp;
    } else {
        if (sgnd < 0.0) {
            b->sty = b->stx;
            b->fy = b->fx;
            b->dy = b->dx;
        }
        b->stx = b->stp;
        b->fx = fp;
        b->dx = dp;
    }
    b->stp = stpf;
}

static void search_begin(Search *s, double f, double g, double stp, double stpmax) {
    if (stp < 0.0 || stp > stpmax || g >= 0.0 || stpmax < 0.0) {
        s->task = SEARCH_ERROR;
        return;
    }
    s->brackt = false;
    s->stage = 1;
    s->finit = f;
    s->ginit = g;
    s->gtest = SEARCH_FTOL * s->ginit;
    s->width = stpmax - 0.0;
    s->width1 = s->width / 0.5;
    s->stx = 0.0;
    s->fx = s->finit;
    s->gx = s->ginit;
    s->sty = 0.0;
    s->fy = s->finit;
    s->gy = s->ginit;
    s->stmin = 0.0;
    s->stmax = stp + 4.0 * stp;
    s->task = SEARCH_FG;
}

static SearchTask search_test(
    const Search *s, double f, double g, double stp, double stpmax, double ftest) {
    SearchTask task = SEARCH_FG;
    if (s->brackt && (stp <= s->stmin || stp >= s->stmax))
        task = SEARCH_WARNING;
    if (s->brackt && s->stmax - s->stmin <= SEARCH_XTOL * s->stmax)
        task = SEARCH_WARNING;
    if (stp == stpmax && f <= ftest && g <= s->gtest)
        task = SEARCH_WARNING;
    if (stp == 0.0 && (f > ftest || g >= s->gtest))
        task = SEARCH_WARNING;
    if (f <= ftest && fabs(g) <= SEARCH_GTOL * (-s->ginit))
        task = SEARCH_CONVERGENCE;
    return task;
}

static void search_modified_step(Search *s, double f, double g, double *stp) {
    double gtest = s->gtest;
    double fm = f - *stp * gtest;
    double gm = g - gtest;
    Bracket b = {s->stx, s->fx - s->stx * gtest, s->gx - gtest, s->sty, s->fy - s->sty * gtest,
        s->gy - gtest, *stp, s->brackt};
    safeguarded_step(&b, fm, gm, s->stmin, s->stmax);
    s->stx = b.stx;
    s->sty = b.sty;
    s->brackt = b.brackt;
    s->fx = b.fx + b.stx * gtest;
    s->fy = b.fy + b.sty * gtest;
    s->gx = b.dx + gtest;
    s->gy = b.dy + gtest;
    *stp = b.stp;
}

static void search_plain_step(Search *s, double f, double g, double *stp) {
    Bracket b = {s->stx, s->fx, s->gx, s->sty, s->fy, s->gy, *stp, s->brackt};
    safeguarded_step(&b, f, g, s->stmin, s->stmax);
    s->stx = b.stx;
    s->fx = b.fx;
    s->gx = b.dx;
    s->sty = b.sty;
    s->fy = b.fy;
    s->gy = b.dy;
    s->brackt = b.brackt;
    *stp = b.stp;
}

static void search_interval(Search *s, double *stp, double stpmax) {
    if (s->brackt) {
        if (fabs(s->sty - s->stx) >= 0.66 * s->width1)
            *stp = s->stx + 0.5 * (s->sty - s->stx);
        s->width1 = s->width;
        s->width = fabs(s->sty - s->stx);
        s->stmin = min_num(s->stx, s->sty);
        s->stmax = max_num(s->stx, s->sty);
    } else {
        s->stmin = *stp + 1.1 * (*stp - s->stx);
        s->stmax = *stp + 4.0 * (*stp - s->stx);
    }
    *stp = max_num(*stp, 0.0);
    *stp = min_num(*stp, stpmax);
    bool outside = s->brackt && (*stp <= s->stmin || *stp >= s->stmax);
    bool narrow = s->brackt && s->stmax - s->stmin <= SEARCH_XTOL * s->stmax;
    if (outside || narrow)
        *stp = s->stx;
}

static void search_iterate(Search *s, double f, double g, double *stp, double stpmax) {
    double ftest = s->finit + *stp * s->gtest;
    if (s->stage == 1 && f <= ftest && g >= 0.0)
        s->stage = 2;
    s->task = search_test(s, f, g, *stp, stpmax, ftest);
    if (s->task != SEARCH_FG)
        return;
    if (s->stage == 1 && f <= s->fx && f > ftest)
        search_modified_step(s, f, g, stp);
    else
        search_plain_step(s, f, g, stp);
    search_interval(s, stp, stpmax);
}

static void line_search_begin(Solver *s, const double *x, const double *g, double f) {
    s->dtd = dot(s->n, s->d, s->d);
    s->dnorm = sqrt(s->dtd);
    s->stpmx = STEP_BIG;
    if (s->iter == 0)
        s->stp = min_num(1.0 / s->dnorm, s->stpmx);
    else
        s->stp = 1.0;
    copy(s->n, x, s->t);
    copy(s->n, g, s->r);
    s->fold = f;
    s->ifun = 0;
    s->iback = 0;
    s->search.task = SEARCH_START;
}

static LineStatus line_search_next(Solver *s, double *x, const double *g, double f) {
    s->gd = dot(s->n, g, s->d);
    if (s->ifun == 0) {
        s->gdold = s->gd;
        if (s->gd >= 0.0)
            return LINE_FAILED;
    }
    if (s->search.task == SEARCH_START)
        search_begin(&s->search, f, s->gd, s->stp, s->stpmx);
    else
        search_iterate(&s->search, f, s->gd, &s->stp, s->stpmx);
    if (s->search.task == SEARCH_CONVERGENCE || s->search.task == SEARCH_WARNING)
        return LINE_ACCEPTED;
    s->ifun++;
    s->iback = s->ifun - 1;
    if (s->stp == 1.0) {
        copy(s->n, s->z, x);
    } else {
        for (int i = 0; i < s->n; i++)
            x[i] = s->stp * s->d[i] + s->t[i];
    }
    return LINE_TRIAL;
}

static void update_matrices(Solver *s, double rr, double dr) {
    int n = s->n, m = s->m;
    if (s->iupdat <= m) {
        s->col = s->iupdat;
        s->itail = (s->head + s->iupdat - 1) % m;
    } else {
        s->itail = (s->itail + 1) % m;
        s->head = (s->head + 1) % m;
    }
    copy(n, s->d, &AT(s->ws, n, 0, s->itail));
    copy(n, s->r, &AT(s->wy, n, 0, s->itail));
    s->theta = rr / dr;
    int col = s->col;
    if (s->iupdat > m) {
        for (int j = 0; j < col - 1; j++) {
            copy(j + 1, &AT(s->ss, m, 1, j + 1), &AT(s->ss, m, 0, j));
            copy(col - 1 - j, &AT(s->sy, m, j + 1, j + 1), &AT(s->sy, m, j, j));
        }
    }
    int pointr = s->head;
    for (int j = 0; j < col - 1; j++) {
        AT(s->sy, m, col - 1, j) = dot(n, s->d, &AT(s->wy, n, 0, pointr));
        AT(s->ss, m, j, col - 1) = dot(n, &AT(s->ws, n, 0, pointr), s->d);
        pointr = (pointr + 1) % m;
    }
    if (s->stp == 1.0)
        AT(s->ss, m, col - 1, col - 1) = s->dtd;
    else
        AT(s->ss, m, col - 1, col - 1) = s->stp * s->stp * s->dtd;
    AT(s->sy, m, col - 1, col - 1) = dr;
}

static int form_t(Solver *s) {
    int m = s->m, col = s->col;
    for (int j = 0; j < col; j++)
        AT(s->wt, m, 0, j) = s->theta * AT(s->ss, m, 0, j);
    for (int i = 1; i < col; i++) {
        for (int j = i; j < col; j++) {
            double ddum = 0.0;
            for (int k = 0; k < i; k++)
                ddum = ddum + AT(s->sy, m, i, k) * AT(s->sy, m, j, k) / AT(s->sy, m, k, k);
            AT(s->wt, m, i, j) = ddum + s->theta * AT(s->ss, m, i, j);
        }
    }
    return cholesky_upper(s->wt, m, col) != 0 ? -3 : 0;
}

static void bfgs_update(Solver *s, const double *g) {
    for (int i = 0; i < s->n; i++)
        s->r[i] = g[i] - s->r[i];
    double rr = dot(s->n, s->r, s->r);
    double dr = 0.0, ddum = 0.0;
    if (s->stp == 1.0) {
        dr = s->gd - s->gdold;
        ddum = -s->gdold;
    } else {
        dr = (s->gd - s->gdold) * s->stp;
        scal(s->n, s->stp, s->d);
        ddum = -s->gdold * s->stp;
    }
    if (dr <= s->epsmch * ddum) {
        s->updatd = false;
        return;
    }
    s->updatd = true;
    s->iupdat++;
    update_matrices(s, rr, dr);
    if (form_t(s) != 0)
        reset_memory(s);
}

static bool converged(const Solver *s, double f) {
    if (s->sbgnrm <= PGTOL)
        return true;
    double ddum = max_num(max_num(fabs(s->fold), fabs(f)), 1.0);
    return s->fold - f <= s->tol * ddum;
}

static int scalar_value(Scalar *s, const double *x, double *f) {
    s->nfev++;
    return s->objective(s->context, x, f);
}

static double difference_step(double xi) {
    double sign = xi >= 0.0 ? 1.0 : -1.0;
    double h = DIFF_STEP;
    if ((xi + h) - xi == 0.0)
        h = SQRT_EPS * sign * (fabs(xi) > 1.0 ? fabs(xi) : 1.0);
    return h;
}

static int scalar_gradient(Scalar *s, const double *x, double f0, double *g) {
    for (int i = 0; i < s->n; i++) {
        double h = difference_step(x[i]);
        for (int j = 0; j < s->n; j++)
            s->trial[j] = x[j] + 0.0;
        s->trial[i] = x[i] + h;
        double fi = 0.0;
        int code = scalar_value(s, s->trial, &fi);
        if (code != 0)
            return code;
        g[i] = (fi - f0) / (s->trial[i] - x[i]);
    }
    return 0;
}

static int scalar_calculate(Scalar *s, const double *x) {
    copy(s->n, x, s->x);
    double f = 0.0;
    int code = scalar_value(s, s->x, &f);
    if (code != 0)
        return code;
    s->f = f;
    return scalar_gradient(s, s->x, s->f, s->g);
}

static bool same_point(int n, const double *a, const double *b) {
    for (int i = 0; i < n; i++)
        if (!(a[i] == b[i]))
            return false;
    return true;
}

static int scalar_fun_and_grad(Scalar *s, const double *x) {
    if (same_point(s->n, x, s->x))
        return 0;
    return scalar_calculate(s, x);
}

static int evaluate(Run *run) {
    int code = scalar_fun_and_grad(&run->scalar, run->x);
    if (code != 0)
        return code;
    run->f = run->scalar.f;
    run->reported_f = run->f;
    copy(run->solver.n, run->scalar.g, run->g);
    return 0;
}

static LineEnd recover_line_search(Run *run) {
    Solver *s = &run->solver;
    copy(s->n, s->t, run->x);
    copy(s->n, s->r, run->g);
    run->f = s->fold;
    if (s->col == 0) {
        s->iter++;
        return LINE_END_ABNORMAL;
    }
    reset_memory(s);
    return LINE_END_RESTART;
}

static LineEnd run_line_search(Run *run, int *code) {
    Solver *s = &run->solver;
    line_search_begin(s, run->x, run->g, run->f);
    for (;;) {
        LineStatus status = line_search_next(s, run->x, run->g, run->f);
        if (status == LINE_FAILED || s->iback >= MAX_LINE_STEPS)
            return recover_line_search(run);
        if (status == LINE_ACCEPTED)
            return LINE_END_ACCEPTED;
        *code = evaluate(run);
        if (*code != 0)
            return LINE_END_ABORTED;
    }
}

static Ending iterate(Run *run, LbfgsbOptions options, int *code) {
    Solver *s = &run->solver;
    s->sbgnrm = projected_gradient_norm(s->n, run->g);
    if (s->sbgnrm <= PGTOL)
        return END_CONVERGED;
    for (;;) {
        search_direction(s, run->x, run->g);
        LineEnd line = run_line_search(run, code);
        if (line == LINE_END_RESTART)
            continue;
        if (line == LINE_END_ABNORMAL)
            return END_ABNORMAL;
        if (line == LINE_END_ABORTED)
            return END_ABORTED;
        s->iter++;
        s->sbgnrm = projected_gradient_norm(s->n, run->g);
        run->nit++;
        if (run->nit >= options.maxiter || run->scalar.nfev > options.maxfun)
            return END_LIMIT;
        if (converged(s, run->f))
            return END_CONVERGED;
        bfgs_update(s, run->g);
    }
}

static bool run_allocate(Run *run, int n) {
    size_t nn = n > 0 ? (size_t)n : 0, mm = MEMORY;
    size_t total = 2 * nn * mm + 3 * mm * mm + 8 * mm * mm + 2 * mm + 8 * nn + 1;
    memset(run, 0, sizeof(*run));
    run->block = calloc(total, sizeof(double));
    if (run->block == NULL)
        return false;
    double *p = run->block;
    Solver *s = &run->solver;
    s->ws = p;
    s->wy = s->ws + nn * mm;
    s->sy = s->wy + nn * mm;
    s->ss = s->sy + mm * mm;
    s->wt = s->ss + mm * mm;
    s->wn = s->wt + mm * mm;
    s->snd = s->wn + 4 * mm * mm;
    s->z = s->snd + 4 * mm * mm;
    s->r = s->z + nn;
    s->d = s->r + nn;
    s->t = s->d + nn;
    s->wv = s->t + nn;
    run->g = s->wv + 2 * mm;
    run->scalar.x = run->g + nn;
    run->scalar.g = run->scalar.x + nn;
    run->scalar.trial = run->scalar.g + nn;
    return true;
}

static void solver_init(Solver *s, int n) {
    s->n = n;
    s->m = MEMORY;
    reset_memory(s);
    s->epsmch = DBL_EPSILON;
    s->tol = (FTOL / DBL_EPSILON) * s->epsmch;
}

static Ending run_minimize(Run *run, LbfgsbOptions options, int *code) {
    *code = scalar_calculate(&run->scalar, run->x);
    if (*code != 0)
        return END_ABORTED;
    if (run->solver.n <= 0)
        return END_ERROR;
    *code = evaluate(run);
    if (*code != 0)
        return END_ABORTED;
    return iterate(run, options, code);
}

LbfgsbResult lbfgsb_minimize(
    LbfgsbObjective objective, void *context, int n, double *x, LbfgsbOptions options) {
    LbfgsbResult result = {0.0, 0, 0, 2, 0};
    Run run;
    if (!run_allocate(&run, n)) {
        result.stopped = -1;
        return result;
    }
    solver_init(&run.solver, n);
    run.scalar.objective = objective;
    run.scalar.context = context;
    run.scalar.n = n;
    run.x = x;
    int code = 0;
    Ending ending = run_minimize(&run, options, &code);
    result.f = run.reported_f;
    result.nit = run.nit;
    result.nfev = run.scalar.nfev;
    result.stopped = code;
    if (ending == END_CONVERGED)
        result.status = 0;
    else if (ending != END_ABORTED &&
        (run.scalar.nfev > options.maxfun || run.nit >= options.maxiter))
        result.status = 1;
    free(run.block);
    return result;
}
