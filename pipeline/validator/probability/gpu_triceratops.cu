/* CUDA FP64 statistical validation kernels for KBonus modified TRICERATOPS V3.
 *
 * Implements PyTransit 2.2.0's Taylor-series orbital sky-plane separation
 * (vajs_from_paiew / z_taylor_st) and Mandel-Agol quadratic limb-darkening
 * occultation (eval_quad_z_s), fused with KBonus SourceLikelihood and
 * validator/probability/kernels.py (cheap_bounds, finite_rows, secondary_depth,
 * exact costs) in strict IEEE-754 float64 (-fmad=false -prec-div=true
 * -prec-sqrt=true -ftz=false).
 */
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

constexpr double PI = 3.14159265358979323846264338327950288;
constexpr double HALF_PI = 0.5 * PI;
constexpr double TWO_PI = 2.0 * PI;
constexpr double INV_PI = 1.0 / PI;
constexpr double EDGE = 1e-7;
constexpr double ETA = 2e-7;
constexpr double ETA_BAND = 5e-4;
constexpr int GROUPS = 2;
constexpr int MAX_GRID_PTS = 512;
constexpr int THREADS = 128;

__device__ __forceinline__ double py_mod(double x, double y) {
    double r = fmod(x, y);
    if (r != 0.0 && ((r < 0.0) != (y < 0.0)))
        r += y;
    return r;
}

__device__ __forceinline__ double mean_anomaly_offset_d(double e, double w) {
    double s = sqrt(1.0 - e * e) * sin(HALF_PI - w);
    double c = e + cos(HALF_PI - w);
    double off = atan2(s, c);
    return off - e * sin(off);
}

__device__ __forceinline__ double ta_newton_s_d(
    double t, double t0, double p, double e, double w, double ma_off) {
    double Ma = py_mod(TWO_PI * (t - (t0 - ma_off * p / TWO_PI)) / p, TWO_PI);
    double Ea = Ma;
    double err = 0.05;
    int k = 0;
    while (fabs(err) > 1e-8 && k < 1000) {
        err = Ea - e * sin(Ea) - Ma;
        Ea = Ea - err / (1.0 - e * cos(Ea));
        k++;
    }
    double sta = sqrt(1.0 - e * e) * sin(Ea);
    double cta = cos(Ea) - e;
    return atan2(sta, cta);
}

struct TaylorOrbit {
    double y0, vx, vy, ax, ay, jx, jy, sx, sy;
    double c1, c2, c3, c4, c5, c6, c7, c8; /* Horner coefficients */
};

__device__ __forceinline__ TaylorOrbit vajs_from_paiew_d(
    double t0, double p, double a, double inc, double e, double w) {
    constexpr double dt = 2e-2;
    double ae = a * (1.0 - e * e);
    double ci = cos(inc);
    double ma_off = mean_anomaly_offset_d(e, w);

    double x[7], y[7];
#pragma unroll
    for (int m = 0; m < 7; m++) {
        double fm = ta_newton_s_d(t0 + (double)(m - 3) * dt, t0, p, e, w, ma_off);
        double rm = ae / (1.0 + e * cos(fm));
        double ang = w + fm;
        x[m] = -rm * cos(ang);
        y[m] = -rm * sin(ang) * ci;
    }

    TaylorOrbit o;
    o.y0 = y[3];
    o.vx = ((1.0 / 60.0) * (x[6] - x[0]) + (9.0 / 60.0) * (x[1] - x[5]) +
               (45.0 / 60.0) * (x[4] - x[2])) /
        dt;
    o.vy = ((1.0 / 60.0) * (y[6] - y[0]) + (9.0 / 60.0) * (y[1] - y[5]) +
               (45.0 / 60.0) * (y[4] - y[2])) /
        dt;

    double dt2 = dt * dt;
    o.ax = ((1.0 / 90.0) * (x[0] + x[6]) - (3.0 / 20.0) * (x[1] + x[5]) +
               (3.0 / 2.0) * (x[2] + x[4]) - (49.0 / 18.0) * x[3]) /
        dt2;
    o.ay = ((1.0 / 90.0) * (y[0] + y[6]) - (3.0 / 20.0) * (y[1] + y[5]) +
               (3.0 / 2.0) * (y[2] + y[4]) - (49.0 / 18.0) * y[3]) /
        dt2;

    double dt3 = dt2 * dt;
    o.jx = ((1.0 / 8.0) * (x[0] - x[6]) + (x[5] - x[1]) + (13.0 / 8.0) * (x[2] - x[4])) / dt3;
    o.jy = ((1.0 / 8.0) * (y[0] - y[6]) + (y[5] - y[1]) + (13.0 / 8.0) * (y[2] - y[4])) / dt3;

    double dt4 = dt3 * dt;
    o.sx = (-(1.0 / 6.0) * (x[0] + x[6]) + 2.0 * (x[1] + x[5]) - (13.0 / 2.0) * (x[2] + x[4]) +
               (28.0 / 3.0) * x[3]) /
        dt4;
    o.sy = (-(1.0 / 6.0) * (y[0] + y[6]) + 2.0 * (y[1] + y[5]) - (13.0 / 2.0) * (y[2] + y[4]) +
               (28.0 / 3.0) * y[3]) /
        dt4;

    o.c1 = o.vx;
    o.c2 = 0.5 * o.ax;
    o.c3 = o.jx / 6.0;
    o.c4 = o.sx / 24.0;
    o.c5 = o.vy;
    o.c6 = 0.5 * o.ay;
    o.c7 = o.jy / 6.0;
    o.c8 = o.sy / 24.0;
    return o;
}

__device__ __forceinline__ bool orbit_finite(const TaylorOrbit &o) {
    return isfinite(o.y0) && isfinite(o.vx) && isfinite(o.vy) && isfinite(o.ax) && isfinite(o.ay) &&
        isfinite(o.jx) && isfinite(o.jy) && isfinite(o.sx) && isfinite(o.sy);
}

__device__ __forceinline__ double taylor_z_horner(double t, const TaylorOrbit &o) {
    double px = t * (o.c1 + t * (o.c2 + t * (o.c3 + t * o.c4)));
    double py = o.y0 + t * (o.c5 + t * (o.c6 + t * (o.c7 + t * o.c8)));
    return sqrt(px * px + py * py);
}

__device__ __forceinline__ double taylor_z_st_d(double t, const TaylorOrbit &o) {
    double t2 = t * t;
    double t3 = t2 * t;
    double t4 = t3 * t;
    double px = o.vx * t + 0.5 * o.ax * t2 + o.jx * t3 / 6.0 + o.sx * t4 / 24.0;
    double py = o.y0 + o.vy * t + 0.5 * o.ay * t2 + o.jy * t3 / 6.0 + o.sy * t4 / 24.0;
    return sqrt(px * px + py * py);
}

__device__ __forceinline__ bool provable_d(double k, double p, double a, double inc, double e,
    double w, double u1, double u2, double eb, double dilute, double tmax) {
    if (!(isfinite(k) && isfinite(p) && isfinite(a) && isfinite(inc) && isfinite(e) &&
            isfinite(w) && isfinite(u1) && isfinite(u2) && isfinite(eb) && isfinite(dilute)))
        return false;
    return k >= 1e-6 && k <= 1.0 - 1e-6 && fabs(k - 0.5) >= 2e-4 && e >= 0.0 && e < 0.95 &&
        (1.0 - u1 / 3.0 - u2 / 6.0) >= 0.05 && eb >= 0.0 && dilute >= 0.0 && a > 1.0 &&
        tmax < 0.5 * p * (1.0 - 1e-9);
}

__device__ __forceinline__ double orbit_slope(const TaylorOrbit &o, double t) {
    double t2 = t * t;
    double t3 = t2 * t;
    double s = fabs(o.vx) + fabs(o.ax) * t + fabs(o.jx) * t2 / 2.0 + fabs(o.sx) * t3 / 6.0 +
        fabs(o.vy) + fabs(o.ay) * t + fabs(o.jy) * t2 / 2.0 + fabs(o.sy) * t3 / 6.0;
    return s * (1.0 + 1e-9) + 1e-12;
}

__device__ __forceinline__ double clearance_d(double z, double k) {
    double a = fabs(z - (1.0 + k));
    double b = fabs(z - (1.0 - k));
    double c = z - 1e-6;
    return fmin(fmin(a, b), c) - EDGE;
}

__device__ __forceinline__ bool unsafe_d(double lo, double hi, double k) {
    return (lo <= 1.0 + k + EDGE && hi >= 1.0 + k - EDGE) ||
        (lo <= 1.0 - k + EDGE && hi >= 1.0 - k - EDGE) || (lo <= 1e-6);
}

__device__ __forceinline__ bool band_free_d(
    const TaylorOrbit &o, double k, double base, double dt, int start, int stop) {
    bool bad = false;
    for (int s = start; s < stop; s++)
        bad |= (clearance_d(taylor_z_horner(base + dt * ((double)s + 0.5), o), k) <= 0.0);
    return !bad;
}

__device__ __forceinline__ bool samples_clear_d(
    double tc, double z, const TaylorOrbit &o, double k, double exptime, int nsamples, double slope) {
    double dt = exptime / (double)nsamples;
    double skip = fmax(0.0, clearance_d(z, k)) / slope;
    int first = (int)floor((0.5 * exptime - skip) / dt - 0.5) + 2;
    if (first < 0)
        first = 0;
    if (first > nsamples)
        first = nsamples;
    int last = (int)ceil((0.5 * exptime + skip) / dt - 0.5) - 1;
    if (last > nsamples)
        last = nsamples;
    if (last < first)
        last = first;
    double base = tc - 0.5 * exptime;
    return band_free_d(o, k, base, dt, 0, first) && band_free_d(o, k, base, dt, last, nsamples);
}

__device__ __forceinline__ double overlap_d(double z, double k) {
    if (z >= 1.0 + k)
        return 0.0;
    if (z <= 1.0 - k)
        return k * k;
    double c0 = (k * k + z * z - 1.0) / (2.0 * k * z);
    c0 = fmin(1.0, fmax(-1.0, c0));
    double c1 = (1.0 - k * k + z * z) / (2.0 * z);
    c1 = fmin(1.0, fmax(-1.0, c1));
    double k0 = acos(c0);
    double k1 = acos(c1);
    double w = 1.0 + z * z - k * k;
    return (k * k * k0 + k1 - 0.5 * sqrt(fmax(0.0, 4.0 * z * z - w * w))) * INV_PI;
}

__device__ __forceinline__ double intensity_d(double r, double u1, double u2) {
    double mu = sqrt(fmax(0.0, 1.0 - r * r));
    double om = 1.0 - mu;
    return 1.0 - u1 * om - u2 * om * om;
}

__device__ __forceinline__ bool banded_d(double lo, double hi, double k) {
    double w = 1.2e-4 * (hi + k) + 1e-9;
    return (lo <= k + w && hi >= k - w) || (lo <= 1.0 - k + 1.2e-4 && hi >= 1.0 - k - 1.2e-4);
}

__device__ __forceinline__ void deficit_d(double tc, const TaylorOrbit &o, double k, double u1,
    double u2, double omega, double slope, double exptime, int nsamples, double &lo_out,
    double &hi_out) {
    double dt = exptime / (double)nsamples;
    double lo = 0.0, hi = 0.0;
#pragma unroll
    for (int g = 0; g < GROUPS; g++) {
        int s0 = g * nsamples / GROUPS;
        int s1 = (g + 1) * nsamples / GROUPS;
        if (s1 <= s0)
            continue;
        double t0 = tc - 0.5 * exptime + dt * ((double)s0 + 0.5);
        double t1 = tc - 0.5 * exptime + dt * ((double)s1 - 0.5);
        double reach = slope * 0.5 * (t1 - t0) + 1e-12;
        double z = taylor_z_horner(0.5 * (t0 + t1), o);
        double zlo = fmax(0.0, z - reach);
        double zhi = z + reach;
        if (zlo > 1.0 + k + EDGE)
            continue;
        double eta = banded_d(zlo, zhi, k) ? ETA_BAND : ETA;
        double cnt = (double)(s1 - s0);
        lo += cnt * fmax(0.0, overlap_d(zhi, k) * intensity_d(fmin(1.0, zhi + k), u1, u2) / omega - eta);
        hi += cnt * (overlap_d(zlo, k) * intensity_d(fmax(0.0, zlo - k), u1, u2) / omega + eta);
    }
    lo_out = lo / (double)nsamples;
    hi_out = hi / (double)nsamples;
}

/* Exact PyTransit 2.2.0 Hastings K/E + Bulirsch Pi + eval_quad_z_s. */
__device__ __forceinline__ double ellk_d(double k) {
    double m1 = 1.0 - k * k;
    double ek1 = 1.38629436112 +
        m1 * (0.09666344259 + m1 * (0.03590092383 + m1 * (0.03742563713 + m1 * 0.01451196212)));
    double ek2 = (0.5 +
                     m1 * (0.12498593597 +
                              m1 * (0.06880248576 + m1 * (0.03328355346 + m1 * 0.00441787012)))) *
        log(m1);
    return ek1 - ek2;
}

__device__ __forceinline__ double ellec_d(double k) {
    double m1 = 1.0 - k * k;
    double ee1 = 1.0 +
        m1 * (0.44325141463 + m1 * (0.06260601220 + m1 * (0.04757383546 + m1 * 0.01736506451)));
    double ee2 = m1 *
        (0.24998368310 + m1 * (0.09200180037 + m1 * (0.04069697526 + m1 * 0.00526449639))) *
        log(1.0 / m1);
    return ee1 + ee2;
}

__device__ __forceinline__ double ellpicb_d(double n, double k) {
    double kc = sqrt(1.0 - k * k);
    double p = sqrt(n + 1.0);
    double m0 = 1.0;
    double c = 1.0;
    double d = 1.0 / p;
    double e = kc;
    for (int nit = 0; nit < 10000; nit++) {
        double ip = 1.0 / p;
        double f = c;
        c = d * ip + c;
        double g = e * ip;
        d = 2.0 * (f * g + d);
        p = g + p;
        g = m0;
        m0 = kc + m0;
        if (fabs(1.0 - kc / g) > 1.0e-8) {
            kc = 2.0 * sqrt(e);
            e = kc * m0;
        } else {
            return 0.5 * PI * (c * m0 + d) / (m0 * (m0 + p));
        }
    }
    return 0.0;
}

__device__ double eval_quad_z_s_d(double z, double k, double u1, double u2) {
    if (fabs(k - 0.5) < 1.0e-4)
        k = 0.5;
    double omega = 1.0 - u1 / 3.0 - u2 / 6.0;
    if (fabs(z - k) < 1e-6)
        z += 1e-6;
    if (z > 1.0 + k || z < 0.0)
        return 1.0;
    if (k >= 1.0 && z <= k - 1.0)
        return 0.0;

    double k2 = k * k;
    double z2 = z * z;
    double x1 = (k - z) * (k - z);
    double x2 = (k + z) * (k + z);
    double x3 = k2 - z2;
    double le = 0.0, ld = 0.0, ed = 0.0;
    double kap0 = 0.0, kap1 = 0.0;

    if (z >= fabs(1.0 - k) && z <= 1.0 + k) {
        kap1 = acos(fmin((1.0 - k2 + z2) / (2.0 * z), 1.0));
        kap0 = acos(fmin((k2 + z2 - 1.0) / (2.0 * k * z), 1.0));
        double w = 1.0 + z2 - k2;
        le = (k2 * kap0 + kap1 - 0.5 * sqrt(fmax(4.0 * z2 - w * w, 0.0))) * INV_PI;
    }
    if (z <= 1.0 - k)
        le = k2;

    if (fabs(z - k) < 1.0e-4 * (z + k)) {
        if (k == 0.5) {
            ld = 1.0 / 3.0 - 4.0 * INV_PI / 9.0;
            ed = 3.0 / 32.0;
        } else if (z > 0.5) {
            double q = 0.5 / k;
            double Kk = ellk_d(q);
            double Ek = ellec_d(q);
            ld = 1.0 / 3.0 + 16.0 * k / 9.0 * INV_PI * (2.0 * k2 - 1.0) * Ek -
                (32.0 * k2 * k2 - 20.0 * k2 + 3.0) / 9.0 * INV_PI / k * Kk;
            ed = 0.5 * INV_PI *
                (kap1 + k2 * (k2 + 2.0 * z2) * kap0 -
                    (1.0 + 5.0 * k2 + z2) / 4.0 * sqrt((1.0 - x1) * (x2 - 1.0)));
        } else if (z < 0.5) {
            double q = 2.0 * k;
            double Kk = ellk_d(q);
            double Ek = ellec_d(q);
            ld = 1.0 / 3.0 +
                2.0 / 9.0 * INV_PI * (4.0 * (2.0 * k2 - 1.0) * Ek + (1.0 - 4.0 * k2) * Kk);
            ed = 0.5 * k2 * (k2 + 2.0 * z2);
        }
        return 1.0 - ((1.0 - u1 - 2.0 * u2) * le + (u1 + 2.0 * u2) * ld + u2 * ed) / omega;
    }

    if ((z > 0.5 + fabs(k - 0.5) && z < 1.0 + k) ||
        (k > 0.5 && z > fabs(1.0 - k) && z < k)) {
        double q = sqrt((1.0 - x1) / 4.0 / z / k);
        double Kk = ellk_d(q);
        double Ek = ellec_d(q);
        double n = 1.0 / x1 - 1.0;
        double Pk = ellpicb_d(n, q);
        ld = (1.0 / 9.0) * INV_PI / sqrt(k * z) *
            (((1.0 - x2) * (2.0 * x2 + x1 - 3.0) - 3.0 * x3 * (x2 - 2.0)) * Kk +
                4.0 * k * z * (z2 + 7.0 * k2 - 4.0) * Ek - 3.0 * x3 / x1 * Pk);
        if (z < k)
            ld += 2.0 / 3.0;
        ed = 0.5 * INV_PI *
            (kap1 + k2 * (k2 + 2.0 * z2) * kap0 -
                (1.0 + 5.0 * k2 + z2) / 4.0 * sqrt((1.0 - x1) * (x2 - 1.0)));
        return 1.0 - ((1.0 - u1 - 2.0 * u2) * le + (u1 + 2.0 * u2) * ld + u2 * ed) / omega;
    }

    if (k <= 1.0 && z < (1.0 - k)) {
        double q = sqrt((x2 - x1) / (1.0 - x1));
        double Kk = ellk_d(q);
        double Ek = ellec_d(q);
        double n = x2 / x1 - 1.0;
        double Pk = ellpicb_d(n, q);
        ld = (2.0 / 9.0) * INV_PI / sqrt(1.0 - x1) *
            ((1.0 - 5.0 * z2 + k2 + x3 * x3) * Kk + (1.0 - x1) * (z2 + 7.0 * k2 - 4.0) * Ek -
                3.0 * x3 / x1 * Pk);
        if (z < k)
            ld += 2.0 / 3.0;
        if (fabs(k + z - 1.0) < 1.0e-4)
            ld = (2.0 / 3.0) * INV_PI * acos(1.0 - 2.0 * k) -
                (4.0 / 9.0) * INV_PI * sqrt(k * (1.0 - k)) * (3.0 + 2.0 * k - 8.0 * k2);
        ed = 0.5 * k2 * (k2 + 2.0 * z2);
    }
    return 1.0 - ((1.0 - u1 - 2.0 * u2) * le + (u1 + 2.0 * u2) * ld + u2 * ed) / omega;
}

/* Exact NumPy 1.26 DOUBLE_pairwise_sum without recursion or local array storage. */
template <typename EvalTerm>
__device__ double pairwise_sum_eval(int n, EvalTerm eval_term) {
    int lo_stk[16], n_stk[16];
    int8_t phase[16];
    double left_val[16];
    int sp = 0;
    lo_stk[0] = 0;
    n_stk[0] = n;
    phase[0] = 0;
    double ret = 0.0;

    while (sp >= 0) {
        int lo = lo_stk[sp];
        int len = n_stk[sp];
        if (phase[sp] == 0) {
            if (len < 8) {
                double res = 0.0;
                for (int i = 0; i < len; i++)
                    res += eval_term(lo + i);
                ret = res;
                sp--;
            } else if (len <= 128) {
                double r0 = eval_term(lo), r1 = eval_term(lo + 1);
                double r2 = eval_term(lo + 2), r3 = eval_term(lo + 3);
                double r4 = eval_term(lo + 4), r5 = eval_term(lo + 5);
                double r6 = eval_term(lo + 6), r7 = eval_term(lo + 7);
                int i = 8;
                int lim = len - (len % 8);
                while (i < lim) {
                    r0 += eval_term(lo + i);
                    r1 += eval_term(lo + i + 1);
                    r2 += eval_term(lo + i + 2);
                    r3 += eval_term(lo + i + 3);
                    r4 += eval_term(lo + i + 4);
                    r5 += eval_term(lo + i + 5);
                    r6 += eval_term(lo + i + 6);
                    r7 += eval_term(lo + i + 7);
                    i += 8;
                }
                double res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7));
                while (i < len)
                    res += eval_term(lo + i++);
                ret = res;
                sp--;
            } else {
                int n2 = (len / 2) & ~7;
                phase[sp] = 1;
                sp++;
                lo_stk[sp] = lo;
                n_stk[sp] = n2;
                phase[sp] = 0;
            }
        } else if (phase[sp] == 1) {
            left_val[sp] = ret;
            int n2 = (len / 2) & ~7;
            phase[sp] = 2;
            sp++;
            lo_stk[sp] = lo + n2;
            n_stk[sp] = len - n2;
            phase[sp] = 0;
        } else {
            ret = left_val[sp] + ret;
            sp--;
        }
    }
    return ret;
}

__global__ void cheap_bounds_kernel(int64_t nrows, int npt, int binary, double tmax,
    double residual, double exptime, int nsamples, const double *time_g, const double *centre_g,
    const double *prec_g, const double *k_a, const double *p_a, const double *a_a,
    const double *inc_a, const double *ecc_a, const double *w_a, const double *u1_a,
    const double *u2_a, const double *eb_a, const double *dil_a, double *cheap_out,
    double *guess_out) {
    __shared__ double s_t[MAX_GRID_PTS];
    __shared__ double s_c[MAX_GRID_PTS];
    __shared__ double s_p[MAX_GRID_PTS];
    for (int j = (int)threadIdx.x; j < npt; j += THREADS) {
        s_t[j] = time_g[j];
        s_c[j] = centre_g[j];
        s_p[j] = prec_g[j];
    }
    __syncthreads();

    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nrows)
        return;

    double k = k_a[idx], p = p_a[idx], a = a_a[idx], inc = inc_a[idx];
    double e = ecc_a[idx], w = w_a[idx], u1 = u1_a[idx], u2 = u2_a[idx];
    double eb = binary ? eb_a[idx] : 0.0, dil = dil_a[idx];
    double omega = 1.0 - u1 / 3.0 - u2 / 6.0;

    if (!provable_d(k, p, a, inc, e, w, u1, u2, eb, dil, tmax) || u1 < 0.0 ||
        u1 + 2.0 * u2 < 0.0 || 1.0 - u1 - u2 < 0.0) {
        cheap_out[idx] = NAN;
        guess_out[idx] = NAN;
        return;
    }

    TaylorOrbit o = vajs_from_paiew_d(0.0, p, a, inc, e, w);
    if (!orbit_finite(o) || o.vx == 0.0) {
        cheap_out[idx] = NAN;
        guess_out[idx] = NAN;
        return;
    }

    double win = fmax(0.125, (2.0 + k) / o.vx);
    double win_hi = win * (1.0 + 1e-9) + 1e-12;
    double win_band = 1e-9 * win + 1e-12;
    double slope = orbit_slope(o, tmax + 0.5 * exptime);
    double half_exp_slope = 0.5 * exptime * slope;
    double inv_eb = binary ? 1.0 / (1.0 + eb) : 1.0;
    double inv_dil = 1.0 / (1.0 + dil);

    double total = 0.0, middle = 0.0;
    for (int j = 0; j < npt; j++) {
        double tj = s_t[j];
        double atj = fabs(tj);
        double lo = 0.0, hi = 0.0;
        if (atj <= win_hi && taylor_z_horner(tj, o) - half_exp_slope <= 1.0 + k + EDGE) {
            deficit_d(tj, o, k, u1, u2, omega, slope, exptime, nsamples, lo, hi);
            if (fabs(atj - win) <= win_band)
                lo = 0.0;
        }
        double mlo = 1.0 - hi - 1e-15;
        double mhi = 1.0 - lo + 1e-15;
        if (binary) {
            mlo = (mlo + eb) * inv_eb;
            mhi = (mhi + eb) * inv_eb;
        }
        double flo = (mlo + dil) * inv_dil;
        double fhi = (mhi + dil) * inv_dil;
        double target = 1.0 + s_c[j];
        double gap = fmax(0.0, fmax(flo - target, target - fhi));
        double pj = s_p[j];
        total += pj * gap * gap;
        double d = 0.5 * (flo + fhi) - target;
        middle += pj * d * d;
    }
    cheap_out[idx] = 0.5 * (residual + total) * (1.0 - 1e-12);
    guess_out[idx] = 0.5 * (residual + middle);
}

__global__ void finite_rows_kernel(int64_t nrows, int npt, double tmax, double exptime,
    int nsamples, const double *time_g, const double *k_a, const double *p_a, const double *a_a,
    const double *inc_a, const double *ecc_a, const double *w_a, const double *u1_a,
    const double *u2_a, const double *eb_a, const double *dil_a, uint8_t *out) {
    __shared__ double s_t[MAX_GRID_PTS];
    for (int j = (int)threadIdx.x; j < npt; j += THREADS)
        s_t[j] = time_g[j];
    __syncthreads();

    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nrows)
        return;

    double k = k_a[idx], p = p_a[idx], a = a_a[idx], inc = inc_a[idx];
    double e = ecc_a[idx], w = w_a[idx], u1 = u1_a[idx], u2 = u2_a[idx];
    double eb = eb_a[idx], dil = dil_a[idx];

    if (!provable_d(k, p, a, inc, e, w, u1, u2, eb, dil, tmax)) {
        out[idx] = 0;
        return;
    }
    TaylorOrbit o = vajs_from_paiew_d(0.0, p, a, inc, e, w);
    if (!orbit_finite(o) || o.vx == 0.0) {
        out[idx] = 0;
        return;
    }
    double win = fmax(0.125, (2.0 + k) / o.vx) * (1.0 + 1e-9) + 1e-12;
    double slope = orbit_slope(o, tmax + 0.5 * exptime);
    double reach = 0.5 * exptime * slope;
    for (int j = 0; j < npt; j++) {
        double tc = s_t[j];
        if (fabs(tc) > win)
            continue;
        double z = taylor_z_horner(tc, o);
        if (z - reach > 1.0 + k + EDGE || !unsafe_d(z - reach, z + reach, k))
            continue;
        if (!samples_clear_d(tc, z, o, k, exptime, nsamples, slope)) {
            out[idx] = 0;
            return;
        }
    }
    out[idx] = 1;
}

__global__ void secondary_depth_kernel(int64_t nrows, int npt, const double *sec_time,
    const double *ks_a, const double *p_a, const double *a_a, const double *inc_a,
    const double *ecc_a, const double *ws_a, const double *u1_a, const double *u2_a,
    const double *eb_sec_a, const double *dil_a, double *sec_depth_out) {
    __shared__ double s_t[64];
    for (int j = (int)threadIdx.x; j < npt; j += THREADS)
        s_t[j] = sec_time[j];
    __syncthreads();

    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nrows)
        return;

    double k = ks_a[idx], p = p_a[idx], a = a_a[idx], inc = inc_a[idx];
    double e = ecc_a[idx], w = ws_a[idx], u1 = u1_a[idx], u2 = u2_a[idx];
    double eb_sec = eb_sec_a[idx], dil = dil_a[idx];

    if (isnan(k) || isnan(a) || isnan(u1) || isnan(u2)) {
        sec_depth_out[idx] = -INFINITY;
        return;
    }
    TaylorOrbit o = vajs_from_paiew_d(0.0, p, a, inc, e, w);
    double half_win = fmax(0.125, (2.0 + k) / o.vx);
    double min_f = INFINITY;
    for (int j = 0; j < npt; j++) {
        double tj = s_t[j];
        double ep = floor((tj + 0.5 * p) / p);
        double tc = tj - ep * p;
        double f = 1.0;
        if (fabs(tc) <= half_win) {
            double z = taylor_z_st_d(tc, o);
            if (z <= 1.0 + k)
                f = eval_quad_z_s_d(z, k, u1, u2);
        }
        if (f < min_f || isnan(f))
            min_f = f;
    }
    min_f = (min_f + eb_sec) / (1.0 + eb_sec);
    sec_depth_out[idx] = 1.0 - (min_f + dil) / (1.0 + dil);
}

__global__ void exact_costs_kernel(int64_t nrows, int npt, int binary, int joint, double sigma2,
    double residual, double exptime, int nsamples, const double *time_g, const double *flux_g,
    const double *centre_g, const double *prec_g, const double *k_a, const double *p_a,
    const double *a_a, const double *inc_a, const double *ecc_a, const double *w_a,
    const double *u1_a, const double *u2_a, const double *eb_a, const double *dil_a,
    double *cost_out) {
    __shared__ double s_t[MAX_GRID_PTS];
    __shared__ double s_f[MAX_GRID_PTS];
    __shared__ double s_c[MAX_GRID_PTS];
    __shared__ double s_p[MAX_GRID_PTS];
    for (int j = (int)threadIdx.x; j < npt; j += THREADS) {
        s_t[j] = time_g[j];
        s_f[j] = joint ? 0.0 : flux_g[j];
        s_c[j] = joint ? centre_g[j] : 0.0;
        s_p[j] = joint ? prec_g[j] : 0.0;
    }
    __syncthreads();

    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nrows)
        return;

    double k = k_a[idx], p = p_a[idx], a = a_a[idx], inc = inc_a[idx];
    double e = ecc_a[idx], w = w_a[idx], u1 = u1_a[idx], u2 = u2_a[idx];
    double eb = binary ? eb_a[idx] : 0.0, dil = dil_a[idx];

    if (isnan(k) || isnan(a) || isnan(u1) || isnan(u2)) {
        cost_out[idx] = INFINITY;
        return;
    }

    TaylorOrbit o = vajs_from_paiew_d(0.0, p, a, inc, e, w);
    double half_win = fmax(0.125, (2.0 + k) / o.vx);
    double inv_ns = 1.0 / (double)nsamples;

    auto eval_term = [&](int j) -> double {
        double tj = s_t[j];
        double ep = floor((tj + 0.5 * p) / p);
        double tc = tj - ep * p;
        double f = 0.0;
        if (fabs(tc) > half_win) {
            f = 1.0;
        } else {
            for (int s = 1; s <= nsamples; s++) {
                double off = exptime * (((double)s - 0.5) * inv_ns - 0.5);
                double z = taylor_z_st_d(tc + off, o);
                f += (z > 1.0 + k) ? 1.0 : eval_quad_z_s_d(z, k, u1, u2);
            }
            f *= inv_ns;
        }
        if (binary)
            f = (f + eb) / (1.0 + eb);
        f = (f + dil) / (1.0 + dil);
        if (joint) {
            double d = f - 1.0 - s_c[j];
            return s_p[j] * (d * d);
        }
        double d = s_f[j] - f;
        return (d * d) / sigma2;
    };
    double sum = pairwise_sum_eval(npt, eval_term);
    cost_out[idx] = joint ? 0.5 * (residual + sum) : 0.5 * sum;
}

struct GpuBuf {
    cudaStream_t stream = nullptr;
    char *d_buf = nullptr;
    size_t d_cap = 0;
    char *h_buf = nullptr;
    size_t h_cap = 0;

    ~GpuBuf() {
        if (d_buf)
            cudaFree(d_buf);
        if (h_buf)
            cudaFreeHost(h_buf);
        if (stream)
            cudaStreamDestroy(stream);
    }

    bool ready(size_t d_need, size_t h_need) {
        cudaError_t err;
        if (!stream) {
            err = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
            if (err != cudaSuccess) {
                fprintf(stderr, "triceratops_gpu stream: %s\n", cudaGetErrorString(err));
                return false;
            }
        }
        if (d_cap < d_need) {
            if (d_buf)
                cudaFree(d_buf);
            d_buf = nullptr;
            d_cap = 0;
            size_t alloc = d_need + (d_need >> 3) + 4096;
            err = cudaMalloc(&d_buf, alloc);
            if (err != cudaSuccess) {
                (void)cudaGetLastError();
                fprintf(stderr, "triceratops_gpu malloc(%zu): %s\n", alloc, cudaGetErrorString(err));
                return false;
            }
            d_cap = alloc;
        }
        if (h_cap < h_need) {
            if (h_buf)
                cudaFreeHost(h_buf);
            h_buf = nullptr;
            h_cap = 0;
            size_t alloc = h_need + (h_need >> 3) + 4096;
            err = cudaMallocHost(&h_buf, alloc);
            if (err != cudaSuccess) {
                (void)cudaGetLastError();
                fprintf(stderr, "triceratops_gpu mallocHost(%zu): %s\n", alloc, cudaGetErrorString(err));
                return false;
            }
            h_cap = alloc;
        }
        return true;
    }
};

thread_local GpuBuf g_buf;

size_t align256(size_t x) { return (x + 255) & ~(size_t)255; }

struct Cursor {
    char *base;
    size_t off;
    template <typename T> T *take(size_t n) {
        off = align256(off);
        T *p = reinterpret_cast<T *>(base + off);
        off += sizeof(T) * (n ? n : 1);
        return p;
    }
};

} // namespace

extern "C" {

int triceratops_gpu_available(void) {
    int count = 0;
    return (cudaGetDeviceCount(&count) == cudaSuccess && count > 0) ? count : 0;
}

int triceratops_gpu_cheap_bounds(int64_t nrows, int32_t npt, int32_t binary, double residual,
    double exptime, int32_t nsamples, const double *time_h, const double *centre_h,
    const double *prec_h, const double *k_h, const double *p_h, const double *a_h,
    const double *inc_h, const double *ecc_h, const double *w_h, const double *u1_h,
    const double *u2_h, const double *eb_h, const double *dil_h, double *cheap_out,
    double *guess_out) {
    if (nrows <= 0 || npt <= 0 || npt > MAX_GRID_PTS)
        return 0;
    double tmax = 0.0;
    for (int j = 0; j < npt; j++) {
        double a = fabs(time_h[j]);
        if (a > tmax)
            tmax = a;
    }
    size_t nr = (size_t)nrows, np = (size_t)npt;
    size_t d_need = 3 * align256(sizeof(double) * np) + 12 * align256(sizeof(double) * nr) + 4096;
    size_t h_need = 3 * align256(sizeof(double) * np) + 12 * align256(sizeof(double) * nr) + 4096;
    if (!g_buf.ready(d_need, h_need))
        return 0;

    Cursor hc{g_buf.h_buf, 0};
    double *ht = hc.take<double>(np);
    double *hc_c = hc.take<double>(np);
    double *hp_c = hc.take<double>(np);
    double *hk = hc.take<double>(nr), *hp = hc.take<double>(nr), *ha = hc.take<double>(nr);
    double *hi = hc.take<double>(nr), *he = hc.take<double>(nr), *hw = hc.take<double>(nr);
    double *hu1 = hc.take<double>(nr), *hu2 = hc.take<double>(nr);
    double *heb = hc.take<double>(nr), *hdil = hc.take<double>(nr);
    size_t up_bytes = align256(hc.off);
    double *h_cheap = hc.take<double>(nr), *h_guess = hc.take<double>(nr);

    memcpy(ht, time_h, sizeof(double) * np);
    memcpy(hc_c, centre_h, sizeof(double) * np);
    memcpy(hp_c, prec_h, sizeof(double) * np);
    memcpy(hk, k_h, sizeof(double) * nr);
    memcpy(hp, p_h, sizeof(double) * nr);
    memcpy(ha, a_h, sizeof(double) * nr);
    memcpy(hi, inc_h, sizeof(double) * nr);
    memcpy(he, ecc_h, sizeof(double) * nr);
    memcpy(hw, w_h, sizeof(double) * nr);
    memcpy(hu1, u1_h, sizeof(double) * nr);
    memcpy(hu2, u2_h, sizeof(double) * nr);
    if (binary)
        memcpy(heb, eb_h, sizeof(double) * nr);
    else
        memset(heb, 0, sizeof(double) * nr);
    memcpy(hdil, dil_h, sizeof(double) * nr);

    Cursor dc{g_buf.d_buf, 0};
    double *dt = dc.take<double>(np), *dc_c = dc.take<double>(np), *dp_c = dc.take<double>(np);
    double *dk = dc.take<double>(nr), *dp = dc.take<double>(nr), *da = dc.take<double>(nr);
    double *di = dc.take<double>(nr), *de = dc.take<double>(nr), *dw = dc.take<double>(nr);
    double *du1 = dc.take<double>(nr), *du2 = dc.take<double>(nr);
    double *deb = dc.take<double>(nr), *ddil = dc.take<double>(nr);
    double *d_cheap = dc.take<double>(nr), *d_guess = dc.take<double>(nr);

    cudaStream_t st = g_buf.stream;
    cudaMemcpyAsync(g_buf.d_buf, g_buf.h_buf, up_bytes, cudaMemcpyHostToDevice, st);
    unsigned blocks = (unsigned)((nrows + THREADS - 1) / THREADS);
    cheap_bounds_kernel<<<blocks, THREADS, 0, st>>>(nrows, npt, binary, tmax, residual, exptime,
        nsamples, dt, dc_c, dp_c, dk, dp, da, di, de, dw, du1, du2, deb, ddil, d_cheap, d_guess);
    cudaMemcpyAsync(h_cheap, d_cheap, sizeof(double) * nr, cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(h_guess, d_guess, sizeof(double) * nr, cudaMemcpyDeviceToHost, st);
    cudaError_t err1 = cudaGetLastError();
    cudaError_t err2 = cudaStreamSynchronize(st);
    if (err1 != cudaSuccess || err2 != cudaSuccess) {
        fprintf(stderr, "triceratops_gpu cheap: launch=%s sync=%s\n", cudaGetErrorString(err1),
            cudaGetErrorString(err2));
        return 0;
    }
    memcpy(cheap_out, h_cheap, sizeof(double) * nr);
    memcpy(guess_out, h_guess, sizeof(double) * nr);
    return 1;
}

int triceratops_gpu_finite_rows(int64_t nrows, int32_t npt, double exptime, int32_t nsamples,
    const double *time_h, const double *k_h, const double *p_h, const double *a_h,
    const double *inc_h, const double *ecc_h, const double *w_h, const double *u1_h,
    const double *u2_h, const double *eb_h, const double *dil_h, uint8_t *out) {
    if (nrows <= 0 || npt <= 0 || npt > MAX_GRID_PTS)
        return 0;
    double tmax = 0.0;
    for (int j = 0; j < npt; j++) {
        double a = fabs(time_h[j]);
        if (a > tmax)
            tmax = a;
    }
    size_t nr = (size_t)nrows, np = (size_t)npt;
    size_t need = align256(sizeof(double) * np) + 10 * align256(sizeof(double) * nr) +
        align256(nr) + 4096;
    if (!g_buf.ready(need, need))
        return 0;

    Cursor hc{g_buf.h_buf, 0};
    double *ht = hc.take<double>(np);
    double *hk = hc.take<double>(nr), *hp = hc.take<double>(nr), *ha = hc.take<double>(nr);
    double *hi = hc.take<double>(nr), *he = hc.take<double>(nr), *hw = hc.take<double>(nr);
    double *hu1 = hc.take<double>(nr), *hu2 = hc.take<double>(nr);
    double *heb = hc.take<double>(nr), *hdil = hc.take<double>(nr);
    size_t up_bytes = align256(hc.off);
    uint8_t *h_out = hc.take<uint8_t>(nr);

    memcpy(ht, time_h, sizeof(double) * np);
    memcpy(hk, k_h, sizeof(double) * nr);
    memcpy(hp, p_h, sizeof(double) * nr);
    memcpy(ha, a_h, sizeof(double) * nr);
    memcpy(hi, inc_h, sizeof(double) * nr);
    memcpy(he, ecc_h, sizeof(double) * nr);
    memcpy(hw, w_h, sizeof(double) * nr);
    memcpy(hu1, u1_h, sizeof(double) * nr);
    memcpy(hu2, u2_h, sizeof(double) * nr);
    memcpy(heb, eb_h, sizeof(double) * nr);
    memcpy(hdil, dil_h, sizeof(double) * nr);

    Cursor dc{g_buf.d_buf, 0};
    double *dt = dc.take<double>(np);
    double *dk = dc.take<double>(nr), *dp = dc.take<double>(nr), *da = dc.take<double>(nr);
    double *di = dc.take<double>(nr), *de = dc.take<double>(nr), *dw = dc.take<double>(nr);
    double *du1 = dc.take<double>(nr), *du2 = dc.take<double>(nr);
    double *deb = dc.take<double>(nr), *ddil = dc.take<double>(nr);
    uint8_t *d_out = dc.take<uint8_t>(nr);

    cudaStream_t st = g_buf.stream;
    cudaMemcpyAsync(g_buf.d_buf, g_buf.h_buf, up_bytes, cudaMemcpyHostToDevice, st);
    unsigned blocks = (unsigned)((nrows + THREADS - 1) / THREADS);
    finite_rows_kernel<<<blocks, THREADS, 0, st>>>(nrows, npt, tmax, exptime, nsamples, dt, dk, dp,
        da, di, de, dw, du1, du2, deb, ddil, d_out);
    cudaMemcpyAsync(h_out, d_out, nr, cudaMemcpyDeviceToHost, st);
    cudaError_t err1 = cudaGetLastError();
    cudaError_t err2 = cudaStreamSynchronize(st);
    if (err1 != cudaSuccess || err2 != cudaSuccess) {
        fprintf(stderr, "triceratops_gpu cheap: launch=%s sync=%s\n", cudaGetErrorString(err1),
            cudaGetErrorString(err2));
        return 0;
    }
    memcpy(out, h_out, nr);
    return 1;
}

int triceratops_gpu_secondary_depth(int64_t nrows, int32_t npt, const double *sec_time_h,
    const double *ks_h, const double *p_h, const double *a_h, const double *inc_h,
    const double *ecc_h, const double *ws_h, const double *u1_h, const double *u2_h,
    const double *eb_sec_h, const double *dil_h, double *out) {
    if (nrows <= 0 || npt <= 0 || npt > 64)
        return 0;
    size_t nr = (size_t)nrows, np = (size_t)npt;
    size_t need = align256(sizeof(double) * np) + 11 * align256(sizeof(double) * nr) + 4096;
    if (!g_buf.ready(need, need))
        return 0;

    Cursor hc{g_buf.h_buf, 0};
    double *ht = hc.take<double>(np);
    double *hk = hc.take<double>(nr), *hp = hc.take<double>(nr), *ha = hc.take<double>(nr);
    double *hi = hc.take<double>(nr), *he = hc.take<double>(nr), *hw = hc.take<double>(nr);
    double *hu1 = hc.take<double>(nr), *hu2 = hc.take<double>(nr);
    double *heb = hc.take<double>(nr), *hdil = hc.take<double>(nr);
    size_t up_bytes = align256(hc.off);
    double *h_out = hc.take<double>(nr);

    memcpy(ht, sec_time_h, sizeof(double) * np);
    memcpy(hk, ks_h, sizeof(double) * nr);
    memcpy(hp, p_h, sizeof(double) * nr);
    memcpy(ha, a_h, sizeof(double) * nr);
    memcpy(hi, inc_h, sizeof(double) * nr);
    memcpy(he, ecc_h, sizeof(double) * nr);
    memcpy(hw, ws_h, sizeof(double) * nr);
    memcpy(hu1, u1_h, sizeof(double) * nr);
    memcpy(hu2, u2_h, sizeof(double) * nr);
    memcpy(heb, eb_sec_h, sizeof(double) * nr);
    memcpy(hdil, dil_h, sizeof(double) * nr);

    Cursor dc{g_buf.d_buf, 0};
    double *dt = dc.take<double>(np);
    double *dk = dc.take<double>(nr), *dp = dc.take<double>(nr), *da = dc.take<double>(nr);
    double *di = dc.take<double>(nr), *de = dc.take<double>(nr), *dw = dc.take<double>(nr);
    double *du1 = dc.take<double>(nr), *du2 = dc.take<double>(nr);
    double *deb = dc.take<double>(nr), *ddil = dc.take<double>(nr);
    double *d_out = dc.take<double>(nr);

    cudaStream_t st = g_buf.stream;
    cudaMemcpyAsync(g_buf.d_buf, g_buf.h_buf, up_bytes, cudaMemcpyHostToDevice, st);
    unsigned blocks = (unsigned)((nrows + THREADS - 1) / THREADS);
    secondary_depth_kernel<<<blocks, THREADS, 0, st>>>(
        nrows, npt, dt, dk, dp, da, di, de, dw, du1, du2, deb, ddil, d_out);
    cudaMemcpyAsync(h_out, d_out, sizeof(double) * nr, cudaMemcpyDeviceToHost, st);
    cudaError_t err1 = cudaGetLastError();
    cudaError_t err2 = cudaStreamSynchronize(st);
    if (err1 != cudaSuccess || err2 != cudaSuccess) {
        fprintf(stderr, "triceratops_gpu cheap: launch=%s sync=%s\n", cudaGetErrorString(err1),
            cudaGetErrorString(err2));
        return 0;
    }
    memcpy(out, h_out, sizeof(double) * nr);
    return 1;
}

int triceratops_gpu_costs(int64_t nrows, int32_t npt, int32_t binary, int32_t joint, double sigma2,
    double residual, double exptime, int32_t nsamples, const double *time_h, const double *flux_h,
    const double *centre_h, const double *prec_h, const double *k_h, const double *p_h,
    const double *a_h, const double *inc_h, const double *ecc_h, const double *w_h,
    const double *u1_h, const double *u2_h, const double *eb_h, const double *dil_h,
    double *cost_out) {
    if (nrows <= 0 || npt <= 0 || npt > MAX_GRID_PTS)
        return 0;
    size_t nr = (size_t)nrows, np = (size_t)npt;
    size_t need = 4 * align256(sizeof(double) * np) + 11 * align256(sizeof(double) * nr) + 4096;
    if (!g_buf.ready(need, need))
        return 0;

    Cursor hc{g_buf.h_buf, 0};
    double *ht = hc.take<double>(np);
    double *hf = hc.take<double>(np);
    double *hc_c = hc.take<double>(np);
    double *hp_c = hc.take<double>(np);
    double *hk = hc.take<double>(nr), *hp = hc.take<double>(nr), *ha = hc.take<double>(nr);
    double *hi = hc.take<double>(nr), *he = hc.take<double>(nr), *hw = hc.take<double>(nr);
    double *hu1 = hc.take<double>(nr), *hu2 = hc.take<double>(nr);
    double *heb = hc.take<double>(nr), *hdil = hc.take<double>(nr);
    size_t up_bytes = align256(hc.off);
    double *h_out = hc.take<double>(nr);

    memcpy(ht, time_h, sizeof(double) * np);
    if (joint) {
        memset(hf, 0, sizeof(double) * np);
        memcpy(hc_c, centre_h, sizeof(double) * np);
        memcpy(hp_c, prec_h, sizeof(double) * np);
    } else {
        memcpy(hf, flux_h, sizeof(double) * np);
        memset(hc_c, 0, sizeof(double) * np);
        memset(hp_c, 0, sizeof(double) * np);
    }
    memcpy(hk, k_h, sizeof(double) * nr);
    memcpy(hp, p_h, sizeof(double) * nr);
    memcpy(ha, a_h, sizeof(double) * nr);
    memcpy(hi, inc_h, sizeof(double) * nr);
    memcpy(he, ecc_h, sizeof(double) * nr);
    memcpy(hw, w_h, sizeof(double) * nr);
    memcpy(hu1, u1_h, sizeof(double) * nr);
    memcpy(hu2, u2_h, sizeof(double) * nr);
    if (binary)
        memcpy(heb, eb_h, sizeof(double) * nr);
    else
        memset(heb, 0, sizeof(double) * nr);
    memcpy(hdil, dil_h, sizeof(double) * nr);

    Cursor dc{g_buf.d_buf, 0};
    double *dt = dc.take<double>(np), *df = dc.take<double>(np);
    double *dc_c = dc.take<double>(np), *dp_c = dc.take<double>(np);
    double *dk = dc.take<double>(nr), *dp = dc.take<double>(nr), *da = dc.take<double>(nr);
    double *di = dc.take<double>(nr), *de = dc.take<double>(nr), *dw = dc.take<double>(nr);
    double *du1 = dc.take<double>(nr), *du2 = dc.take<double>(nr);
    double *deb = dc.take<double>(nr), *ddil = dc.take<double>(nr);
    double *d_out = dc.take<double>(nr);

    cudaStream_t st = g_buf.stream;
    cudaMemcpyAsync(g_buf.d_buf, g_buf.h_buf, up_bytes, cudaMemcpyHostToDevice, st);
    unsigned blocks = (unsigned)((nrows + THREADS - 1) / THREADS);
    exact_costs_kernel<<<blocks, THREADS, 0, st>>>(nrows, npt, binary, joint, sigma2, residual,
        exptime, nsamples, dt, df, dc_c, dp_c, dk, dp, da, di, de, dw, du1, du2, deb, ddil, d_out);
    cudaMemcpyAsync(h_out, d_out, sizeof(double) * nr, cudaMemcpyDeviceToHost, st);
    cudaError_t err1 = cudaGetLastError();
    cudaError_t err2 = cudaStreamSynchronize(st);
    if (err1 != cudaSuccess || err2 != cudaSuccess) {
        fprintf(stderr, "triceratops_gpu cheap: launch=%s sync=%s\n", cudaGetErrorString(err1),
            cudaGetErrorString(err2));
        return 0;
    }
    memcpy(cost_out, h_out, sizeof(double) * nr);
    return 1;
}

} // extern "C"
