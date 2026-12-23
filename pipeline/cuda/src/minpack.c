#include "minpack.h"

#include <math.h>
#include <stdlib.h>

static const double EPSMCH = 2.22044604926e-16;
static const double DWARF = 2.22507385852e-308;
static const double RDWARF = 3.834e-20;
static const double RGIANT = 1.304e19;

static double max_num(double a, double b) {
    if (isnan(a)) {
        return b;
    }
    if (isnan(b)) {
        return a;
    }
    return a > b ? a : b;
}

static double min_num(double a, double b) {
    if (isnan(a)) {
        return b;
    }
    if (isnan(b)) {
        return a;
    }
    return a < b ? a : b;
}

typedef struct {
    double s1;
    double s2;
    double s3;
    double x1max;
    double x3max;
} Norm;

static void norm_large(Norm *norm, double xabs) {
    if (xabs <= norm->x1max) {
        double ratio = xabs / norm->x1max;
        norm->s1 = norm->s1 + ratio * ratio;
        return;
    }
    double ratio = norm->x1max / xabs;
    norm->s1 = 1.0 + norm->s1 * (ratio * ratio);
    norm->x1max = xabs;
}

static void norm_small(Norm *norm, double xabs) {
    if (xabs <= norm->x3max) {
        if (xabs != 0.0) {
            double ratio = xabs / norm->x3max;
            norm->s3 = norm->s3 + ratio * ratio;
        }
        return;
    }
    double ratio = norm->x3max / xabs;
    norm->s3 = 1.0 + norm->s3 * (ratio * ratio);
    norm->x3max = xabs;
}

static double norm_value(const Norm *norm) {
    if (norm->s1 != 0.0) {
        return norm->x1max * sqrt(norm->s1 + (norm->s2 / norm->x1max) / norm->x1max);
    }
    if (norm->s2 == 0.0) {
        return norm->x3max * sqrt(norm->s3);
    }
    if (norm->s2 >= norm->x3max) {
        return sqrt(norm->s2 * (1.0 + (norm->x3max / norm->s2) * (norm->x3max * norm->s3)));
    }
    return sqrt(norm->x3max * ((norm->s2 / norm->x3max) + (norm->x3max * norm->s3)));
}

static double enorm(int64_t n, const double *x) {
    Norm norm = {0.0, 0.0, 0.0, 0.0, 0.0};
    double agiant = RGIANT / (double)n;
    for (int64_t i = 0; i < n; i++) {
        double xabs = fabs(x[i]);
        if (xabs == 0.0) {
            continue;
        }
        if (xabs > RDWARF && xabs < agiant) {
            norm.s2 = norm.s2 + xabs * xabs;
        } else if (xabs <= RDWARF) {
            norm_small(&norm, xabs);
        } else {
            norm_large(&norm, xabs);
        }
    }
    return norm_value(&norm);
}

typedef struct {
    int64_t m;
    int n;
    double *a;
    int *ipvt;
    double *rdiag;
    double *acnorm;
    double *wa;
} Qr;

static void qrfac_pivot(const Qr *qr, int j) {
    int kmax = j;
    for (int k = j; k < qr->n; k++) {
        if (qr->rdiag[k] > qr->rdiag[kmax]) {
            kmax = k;
        }
    }
    if (kmax == j) {
        return;
    }
    double *aj = qr->a + (int64_t)j * qr->m;
    double *ak = qr->a + (int64_t)kmax * qr->m;
    for (int64_t i = 0; i < qr->m; i++) {
        double temp = aj[i];
        aj[i] = ak[i];
        ak[i] = temp;
    }
    qr->rdiag[kmax] = qr->rdiag[j];
    qr->wa[kmax] = qr->wa[j];
    int k = qr->ipvt[j];
    qr->ipvt[j] = qr->ipvt[kmax];
    qr->ipvt[kmax] = k;
}

static void qrfac_update(const Qr *qr, int j, int k) {
    const double *restrict aj = qr->a + (int64_t)j * qr->m;
    double *restrict ak = qr->a + (int64_t)k * qr->m;
    double sum = 0.0;
    for (int64_t i = j; i < qr->m; i++) {
        sum = sum + aj[i] * ak[i];
    }
    double temp = sum / aj[j];
    for (int64_t i = j; i < qr->m; i++) {
        ak[i] = ak[i] - temp * aj[i];
    }
    if (qr->rdiag[k] == 0.0) {
        return;
    }
    temp = ak[j] / qr->rdiag[k];
    qr->rdiag[k] = qr->rdiag[k] * sqrt(max_num(0.0, 1.0 - temp * temp));
    double ratio = qr->rdiag[k] / qr->wa[k];
    if (0.05 * (ratio * ratio) > EPSMCH) {
        return;
    }
    qr->rdiag[k] = enorm(qr->m - j - 1, ak + j + 1);
    qr->wa[k] = qr->rdiag[k];
}

static void qrfac(const Qr *qr) {
    for (int j = 0; j < qr->n; j++) {
        qr->acnorm[j] = enorm(qr->m, qr->a + (int64_t)j * qr->m);
        qr->rdiag[j] = qr->acnorm[j];
        qr->wa[j] = qr->rdiag[j];
        qr->ipvt[j] = j;
    }
    int64_t minmn = qr->m < qr->n ? qr->m : qr->n;
    for (int j = 0; j < minmn; j++) {
        qrfac_pivot(qr, j);
        double *aj = qr->a + (int64_t)j * qr->m;
        double ajnorm = enorm(qr->m - j, aj + j);
        if (ajnorm != 0.0) {
            if (aj[j] < 0.0) {
                ajnorm = -ajnorm;
            }
            for (int64_t i = j; i < qr->m; i++) {
                aj[i] = aj[i] / ajnorm;
            }
            aj[j] = aj[j] + 1.0;
            for (int k = j + 1; k < qr->n; k++) {
                qrfac_update(qr, j, k);
            }
        }
        qr->rdiag[j] = -ajnorm;
    }
}

typedef struct {
    double cos;
    double sin;
} Givens;

static Givens givens(double rkk, double sdiagk) {
    Givens g;
    if (fabs(rkk) >= fabs(sdiagk)) {
        double tangent = sdiagk / rkk;
        g.cos = 0.5 / sqrt(0.25 + 0.25 * (tangent * tangent));
        g.sin = g.cos * tangent;
    } else {
        double cotangent = rkk / sdiagk;
        g.sin = 0.5 / sqrt(0.25 + 0.25 * (cotangent * cotangent));
        g.cos = g.sin * cotangent;
    }
    return g;
}

typedef struct {
    int n;
    int64_t ldr;
    double *r;
    const int *ipvt;
    const double *diag;
    const double *qtb;
    double *x;
    double *sdiag;
    double *wa;
} Qrsolv;

static void qrsolv_rotate(const Qrsolv *q, int j, double dl) {
    for (int k = j; k < q->n; k++) {
        q->sdiag[k] = 0.0;
    }
    q->sdiag[j] = dl;
    double qtbpj = 0.0;
    for (int k = j; k < q->n; k++) {
        if (q->sdiag[k] == 0.0) {
            continue;
        }
        double *rk = q->r + (int64_t)k * q->ldr;
        Givens g = givens(rk[k], q->sdiag[k]);
        rk[k] = g.cos * rk[k] + g.sin * q->sdiag[k];
        double temp = g.cos * q->wa[k] + g.sin * qtbpj;
        qtbpj = -g.sin * q->wa[k] + g.cos * qtbpj;
        q->wa[k] = temp;
        for (int i = k + 1; i < q->n; i++) {
            temp = g.cos * rk[i] + g.sin * q->sdiag[i];
            q->sdiag[i] = -g.sin * rk[i] + g.cos * q->sdiag[i];
            rk[i] = temp;
        }
    }
}

static void qrsolv_back(const Qrsolv *q) {
    int n = q->n;
    int nsing = n;
    for (int j = 0; j < n; j++) {
        if (q->sdiag[j] == 0.0 && nsing == n) {
            nsing = j;
        }
        if (nsing < n) {
            q->wa[j] = 0.0;
        }
    }
    for (int k = 0; k < nsing; k++) {
        int j = nsing - k - 1;
        const double *rj = q->r + (int64_t)j * q->ldr;
        double sum = 0.0;
        for (int i = j + 1; i < nsing; i++) {
            sum = sum + rj[i] * q->wa[i];
        }
        q->wa[j] = (q->wa[j] - sum) / q->sdiag[j];
    }
    for (int j = 0; j < n; j++) {
        q->x[q->ipvt[j]] = q->wa[j];
    }
}

static void qrsolv(const Qrsolv *q) {
    for (int j = 0; j < q->n; j++) {
        double *rj = q->r + (int64_t)j * q->ldr;
        for (int i = j; i < q->n; i++) {
            rj[i] = q->r[j + (int64_t)i * q->ldr];
        }
        q->x[j] = rj[j];
        q->wa[j] = q->qtb[j];
    }
    for (int j = 0; j < q->n; j++) {
        double *rj = q->r + (int64_t)j * q->ldr;
        int l = q->ipvt[j];
        if (q->diag[l] != 0.0) {
            qrsolv_rotate(q, j, q->diag[l]);
        }
        q->sdiag[j] = rj[j];
        rj[j] = q->x[j];
    }
    qrsolv_back(q);
}

typedef struct {
    int n;
    int64_t ldr;
    double *r;
    const int *ipvt;
    const double *diag;
    const double *qtb;
    double delta;
    double *x;
    double *sdiag;
    double *wa1;
    double *wa2;
} Lmpar;

static int lmpar_gauss_newton(const Lmpar *p) {
    int n = p->n;
    int nsing = n;
    for (int j = 0; j < n; j++) {
        p->wa1[j] = p->qtb[j];
        if (p->r[j + (int64_t)j * p->ldr] == 0.0 && nsing == n) {
            nsing = j;
        }
        if (nsing < n) {
            p->wa1[j] = 0.0;
        }
    }
    for (int k = 0; k < nsing; k++) {
        int j = nsing - k - 1;
        const double *rj = p->r + (int64_t)j * p->ldr;
        p->wa1[j] = p->wa1[j] / rj[j];
        double temp = p->wa1[j];
        for (int i = 0; i < j; i++) {
            p->wa1[i] = p->wa1[i] - rj[i] * temp;
        }
    }
    for (int j = 0; j < n; j++) {
        p->x[p->ipvt[j]] = p->wa1[j];
    }
    return nsing;
}

static double lmpar_scaled_norm(const Lmpar *p) {
    for (int j = 0; j < p->n; j++) {
        p->wa2[j] = p->diag[j] * p->x[j];
    }
    return enorm(p->n, p->wa2);
}

static double lmpar_lower(const Lmpar *p, double dxnorm, double fp) {
    for (int j = 0; j < p->n; j++) {
        int l = p->ipvt[j];
        p->wa1[j] = p->diag[l] * (p->wa2[l] / dxnorm);
    }
    for (int j = 0; j < p->n; j++) {
        const double *rj = p->r + (int64_t)j * p->ldr;
        double sum = 0.0;
        for (int i = 0; i < j; i++) {
            sum = sum + rj[i] * p->wa1[i];
        }
        p->wa1[j] = (p->wa1[j] - sum) / rj[j];
    }
    double temp = enorm(p->n, p->wa1);
    return ((fp / p->delta) / temp) / temp;
}

static double lmpar_gradient_norm(const Lmpar *p) {
    for (int j = 0; j < p->n; j++) {
        const double *rj = p->r + (int64_t)j * p->ldr;
        double sum = 0.0;
        for (int i = 0; i <= j; i++) {
            sum = sum + rj[i] * p->qtb[i];
        }
        int l = p->ipvt[j];
        p->wa1[j] = sum / p->diag[l];
    }
    return enorm(p->n, p->wa1);
}

static double lmpar_correction(const Lmpar *p, double dxnorm, double fp) {
    for (int j = 0; j < p->n; j++) {
        int l = p->ipvt[j];
        p->wa1[j] = p->diag[l] * (p->wa2[l] / dxnorm);
    }
    for (int j = 0; j < p->n; j++) {
        const double *rj = p->r + (int64_t)j * p->ldr;
        p->wa1[j] = p->wa1[j] / p->sdiag[j];
        double temp = p->wa1[j];
        for (int i = j + 1; i < p->n; i++) {
            p->wa1[i] = p->wa1[i] - rj[i] * temp;
        }
    }
    double temp = enorm(p->n, p->wa1);
    return ((fp / p->delta) / temp) / temp;
}

static double lmpar(const Lmpar *p, double par) {
    int nsing = lmpar_gauss_newton(p);
    double dxnorm = lmpar_scaled_norm(p);
    double fp = dxnorm - p->delta;
    if (fp <= 0.1 * p->delta) {
        return 0.0;
    }
    double parl = nsing < p->n ? 0.0 : lmpar_lower(p, dxnorm, fp);
    double gnorm = lmpar_gradient_norm(p);
    double paru = gnorm / p->delta;
    if (paru == 0.0) {
        paru = DWARF / min_num(p->delta, 0.1);
    }
    par = max_num(par, parl);
    par = min_num(par, paru);
    if (par == 0.0) {
        par = gnorm / dxnorm;
    }
    Qrsolv q = {p->n, p->ldr, p->r, p->ipvt, p->wa1, p->qtb, p->x, p->sdiag, p->wa2};
    for (int iter = 1;; iter++) {
        if (par == 0.0) {
            par = max_num(DWARF, 0.001 * paru);
        }
        double temp = sqrt(par);
        for (int j = 0; j < p->n; j++) {
            p->wa1[j] = temp * p->diag[j];
        }
        qrsolv(&q);
        dxnorm = lmpar_scaled_norm(p);
        temp = fp;
        fp = dxnorm - p->delta;
        if (fabs(fp) <= 0.1 * p->delta || (parl == 0.0 && fp <= temp && temp < 0.0) || iter == 10) {
            return par;
        }
        double parc = lmpar_correction(p, dxnorm, fp);
        if (fp > 0.0) {
            parl = max_num(parl, par);
        }
        if (fp < 0.0) {
            paru = min_num(paru, par);
        }
        par = max_num(parl, par + parc);
    }
}

typedef struct {
    MinpackFunction function;
    void *context;
    int64_t m;
    int n;
    double *x;
    double *fvec;
    double *fjac;
    int *ipvt;
    double *diag;
    double *qtf;
    double *wa1;
    double *wa2;
    double *wa3;
    double *wa4;
    MinpackOptions options;
    int nfev;
    int iter;
    double fnorm;
    double xnorm;
    double gnorm;
    double delta;
    double par;
} Lm;

typedef struct {
    double actred;
    double prered;
    double ratio;
} Trial;

static int lm_jacobian(Lm *lm) {
    double eps = sqrt(max_num(lm->options.epsfcn, EPSMCH));
    for (int j = 0; j < lm->n; j++) {
        double temp = lm->x[j];
        double h = eps * fabs(temp);
        if (h == 0.0) {
            h = eps;
        }
        lm->x[j] = temp + h;
        int code = lm->function(lm->context, lm->x, lm->wa4);
        if (code != 0) {
            return code;
        }
        lm->x[j] = temp;
        double *column = lm->fjac + (int64_t)j * lm->m;
        for (int64_t i = 0; i < lm->m; i++) {
            column[i] = (lm->wa4[i] - lm->fvec[i]) / h;
        }
    }
    return 0;
}

static void lm_scale(Lm *lm) {
    for (int j = 0; j < lm->n; j++) {
        lm->diag[j] = lm->wa2[j];
        if (lm->wa2[j] == 0.0) {
            lm->diag[j] = 1.0;
        }
    }
    for (int j = 0; j < lm->n; j++) {
        lm->wa3[j] = lm->diag[j] * lm->x[j];
    }
    lm->xnorm = enorm(lm->n, lm->wa3);
    lm->delta = lm->options.factor * lm->xnorm;
    if (lm->delta == 0.0) {
        lm->delta = lm->options.factor;
    }
}

static void lm_qtf(Lm *lm) {
    for (int64_t i = 0; i < lm->m; i++) {
        lm->wa4[i] = lm->fvec[i];
    }
    for (int j = 0; j < lm->n; j++) {
        double *column = lm->fjac + (int64_t)j * lm->m;
        if (column[j] != 0.0) {
            double sum = 0.0;
            for (int64_t i = j; i < lm->m; i++) {
                sum = sum + column[i] * lm->wa4[i];
            }
            double temp = -sum / column[j];
            for (int64_t i = j; i < lm->m; i++) {
                lm->wa4[i] = lm->wa4[i] + column[i] * temp;
            }
        }
        column[j] = lm->wa1[j];
        lm->qtf[j] = lm->wa4[j];
    }
}

static double lm_gradient_norm(const Lm *lm) {
    double gnorm = 0.0;
    if (lm->fnorm == 0.0) {
        return gnorm;
    }
    for (int j = 0; j < lm->n; j++) {
        int l = lm->ipvt[j];
        if (lm->wa2[l] == 0.0) {
            continue;
        }
        const double *column = lm->fjac + (int64_t)j * lm->m;
        double sum = 0.0;
        for (int i = 0; i <= j; i++) {
            sum = sum + column[i] * (lm->qtf[i] / lm->fnorm);
        }
        gnorm = max_num(gnorm, fabs(sum / lm->wa2[l]));
    }
    return gnorm;
}

static void lm_factor(Lm *lm) {
    Qr qr = {lm->m, lm->n, lm->fjac, lm->ipvt, lm->wa1, lm->wa2, lm->wa3};
    qrfac(&qr);
    if (lm->iter == 1) {
        lm_scale(lm);
    }
    lm_qtf(lm);
    lm->gnorm = lm_gradient_norm(lm);
}

static double lm_predicted(const Lm *lm, double pnorm, double *dirder) {
    for (int j = 0; j < lm->n; j++) {
        lm->wa3[j] = 0.0;
        int l = lm->ipvt[j];
        double temp = lm->wa1[l];
        const double *column = lm->fjac + (int64_t)j * lm->m;
        for (int i = 0; i <= j; i++) {
            lm->wa3[i] = lm->wa3[i] + column[i] * temp;
        }
    }
    double temp1 = enorm(lm->n, lm->wa3) / lm->fnorm;
    double temp2 = (sqrt(lm->par) * pnorm) / lm->fnorm;
    *dirder = -(temp1 * temp1 + temp2 * temp2);
    return temp1 * temp1 + (temp2 * temp2) / 0.5;
}

static void lm_update(Lm *lm, const Trial *trial, double dirder, double pnorm, double fnorm1) {
    if (!(trial->ratio > 0.25)) {
        double temp = 0.5;
        if (trial->actred < 0.0) {
            temp = 0.5 * dirder / (dirder + 0.5 * trial->actred);
        }
        if (0.1 * fnorm1 >= lm->fnorm || temp < 0.1) {
            temp = 0.1;
        }
        lm->delta = temp * min_num(lm->delta, pnorm / 0.1);
        lm->par = lm->par / temp;
    } else if (!(lm->par != 0.0 && trial->ratio < 0.75)) {
        lm->delta = pnorm / 0.5;
        lm->par = 0.5 * lm->par;
    }
}

static void lm_accept(Lm *lm, double fnorm1) {
    for (int j = 0; j < lm->n; j++) {
        lm->x[j] = lm->wa2[j];
        lm->wa2[j] = lm->diag[j] * lm->x[j];
    }
    for (int64_t i = 0; i < lm->m; i++) {
        lm->fvec[i] = lm->wa4[i];
    }
    lm->xnorm = enorm(lm->n, lm->wa2);
    lm->fnorm = fnorm1;
    lm->iter = lm->iter + 1;
}

static int lm_trial(Lm *lm, Trial *trial) {
    Lmpar p = {lm->n, lm->m, lm->fjac, lm->ipvt, lm->diag, lm->qtf, lm->delta, lm->wa1, lm->wa2,
        lm->wa3, lm->wa4};
    lm->par = lmpar(&p, lm->par);
    for (int j = 0; j < lm->n; j++) {
        lm->wa1[j] = -lm->wa1[j];
        lm->wa2[j] = lm->x[j] + lm->wa1[j];
        lm->wa3[j] = lm->diag[j] * lm->wa1[j];
    }
    double pnorm = enorm(lm->n, lm->wa3);
    if (lm->iter == 1) {
        lm->delta = min_num(lm->delta, pnorm);
    }
    int code = lm->function(lm->context, lm->wa2, lm->wa4);
    lm->nfev = lm->nfev + 1;
    if (code != 0) {
        return code;
    }
    double fnorm1 = enorm(lm->m, lm->wa4);
    trial->actred = -1.0;
    if (0.1 * fnorm1 < lm->fnorm) {
        double ratio = fnorm1 / lm->fnorm;
        trial->actred = 1.0 - ratio * ratio;
    }
    double dirder = 0.0;
    trial->prered = lm_predicted(lm, pnorm, &dirder);
    trial->ratio = 0.0;
    if (trial->prered != 0.0) {
        trial->ratio = trial->actred / trial->prered;
    }
    lm_update(lm, trial, dirder, pnorm, fnorm1);
    if (!(trial->ratio < 1.0e-4)) {
        lm_accept(lm, fnorm1);
    }
    return 0;
}

static int lm_test(const Lm *lm, const Trial *trial) {
    const MinpackOptions *o = &lm->options;
    bool reduced =
        fabs(trial->actred) <= o->ftol && trial->prered <= o->ftol && 0.5 * trial->ratio <= 1.0;
    int info = 0;
    if (reduced) {
        info = 1;
    }
    if (lm->delta <= o->xtol * lm->xnorm) {
        info = reduced ? 3 : 2;
    }
    if (info != 0) {
        return info;
    }
    if (lm->nfev >= o->maxfev) {
        info = 5;
    }
    if (fabs(trial->actred) <= EPSMCH && trial->prered <= EPSMCH && 0.5 * trial->ratio <= 1.0) {
        info = 6;
    }
    if (lm->delta <= EPSMCH * lm->xnorm) {
        info = 7;
    }
    if (lm->gnorm <= EPSMCH) {
        info = 8;
    }
    return info;
}

static MinpackResult lm_stop(const Lm *lm, int info, int code) {
    MinpackResult result = {info, lm->nfev, code};
    return result;
}

static MinpackResult lm_run(Lm *lm) {
    int code = lm->function(lm->context, lm->x, lm->fvec);
    lm->nfev = 1;
    if (code != 0) {
        return lm_stop(lm, MINPACK_STOPPED, code);
    }
    lm->fnorm = enorm(lm->m, lm->fvec);
    lm->par = 0.0;
    lm->iter = 1;
    for (;;) {
        code = lm_jacobian(lm);
        if (code != 0) {
            return lm_stop(lm, MINPACK_STOPPED, code);
        }
        lm->nfev = lm->nfev + lm->n;
        lm_factor(lm);
        if (lm->gnorm <= lm->options.gtol) {
            return lm_stop(lm, 4, 0);
        }
        for (int j = 0; j < lm->n; j++) {
            lm->diag[j] = max_num(lm->diag[j], lm->wa2[j]);
        }
        Trial trial = {0.0, 0.0, 0.0};
        do {
            code = lm_trial(lm, &trial);
            if (code != 0) {
                return lm_stop(lm, MINPACK_STOPPED, code);
            }
            int info = lm_test(lm, &trial);
            if (info != 0) {
                return lm_stop(lm, info, 0);
            }
        } while (trial.ratio < 1.0e-4);
    }
}

static bool lm_valid(int64_t m, int n, const MinpackOptions *o) {
    return n > 0 && m >= n && o->ftol >= 0.0 && o->xtol >= 0.0 && o->gtol >= 0.0 && o->maxfev > 0 &&
        o->factor > 0.0;
}

MinpackResult minpack_lmdif(MinpackFunction function, void *context, int64_t m, int n, double *x,
    double *fvec, double *fjac, int *ipvt, MinpackOptions options) {
    MinpackResult result = {0, 0, 0};
    if (!lm_valid(m, n, &options)) {
        return result;
    }
    double *work = malloc(sizeof(double) * (size_t)(5 * (int64_t)n + m));
    if (work == NULL) {
        result.info = MINPACK_NO_MEMORY;
        return result;
    }
    Lm lm = {function, context, m, n, x, fvec, fjac, ipvt, work, work + n, work + 2 * n,
        work + 3 * n, work + 4 * n, work + 5 * n, options, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0};
    result = lm_run(&lm);
    free(work);
    return result;
}

static void upper_inverse_column(int n, double *a, int j) {
    double *column = a + (int64_t)j * n;
    column[j] = 1.0 / column[j];
    double ajj = -column[j];
    for (int k = 0; k < j; k++) {
        const double *ak = a + (int64_t)k * n;
        double temp = column[k];
        for (int i = 0; i < k; i++) {
            column[i] = column[i] + temp * ak[i];
        }
        column[k] = column[k] * ak[k];
    }
    for (int i = 0; i < j; i++) {
        column[i] = ajj * column[i];
    }
}

bool minpack_covariance(
    int64_t m, int n, const double *fjac, const int *ipvt, double *covariance, double *work) {
    for (int j = 0; j < n; j++) {
        for (int i = 0; i < n; i++) {
            work[i + (int64_t)j * n] = i <= j ? fjac[i + (int64_t)j * m] : 0.0;
        }
    }
    for (int j = 0; j < n; j++) {
        if (work[j + (int64_t)j * n] == 0.0) {
            return false;
        }
    }
    for (int j = 0; j < n; j++) {
        upper_inverse_column(n, work, j);
    }
    for (int a = 0; a < n; a++) {
        for (int b = 0; b < n; b++) {
            double sum = 0.0;
            for (int k = 0; k < n; k++) {
                sum = sum + work[a + (int64_t)k * n] * work[b + (int64_t)k * n];
            }
            covariance[(int64_t)ipvt[a] * n + ipvt[b]] = sum;
        }
    }
    return true;
}
