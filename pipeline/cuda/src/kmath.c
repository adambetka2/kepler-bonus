#include "kmath.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

static uint32_t high_word(double x) {
    uint64_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return (uint32_t)(bits >> 32);
}

static double with_low_cleared(double x) {
    uint64_t bits;
    memcpy(&bits, &x, sizeof(bits));
    bits &= 0xffffffff00000000ULL;
    memcpy(&x, &bits, sizeof(bits));
    return x;
}

static double from_high_word(uint32_t high) {
    uint64_t bits = (uint64_t)high << 32;
    double x;
    memcpy(&x, &bits, sizeof(bits));
    return x;
}

static int exponent_of(double x) { return (int)((high_word(x) >> 20) & 0x7ff); }

static const double LN2_HI = 6.93147180369123816490e-01;
static const double LN2_LO = 1.90821492927058770002e-10;
static const double INV_LN2 = 1.44269504088896338700e+00;

static double exp_core(double x, double tail) {
    double ax = fabs(x);
    int k = 0;
    double hi = x, lo = -tail;
    if (ax > 0.5 * LN2_HI) {
        double fk = x < 0 ? ceil(INV_LN2 * x - 0.5) : floor(INV_LN2 * x + 0.5);
        if (ax < 1.5 * LN2_HI)
            fk = x > 0 ? 1.0 : -1.0;
        k = (int)fk;
        hi = x - fk * LN2_HI;
        lo = fk * LN2_LO - tail;
    }
    double r = hi - lo;
    double t = r * r;
    double c = r -
        t *
            (1.66666666666666019037e-01 +
                t *
                    (-2.77777777770155933842e-03 +
                        t *
                            (6.61375632143793436117e-05 +
                                t *
                                    (-1.65339022054652515390e-06 +
                                        t * 4.13813679705723846039e-08))));
    double y = 1.0 - ((lo - (r * c) / (2.0 - c)) - hi);
    return ldexp(y, k);
}

double km_exp(double x) {
    if (isnan(x))
        return x;
    if (x > 709.782712893383973096)
        return INFINITY;
    if (x < -745.13321910194110842)
        return 0.0;
    if (fabs(x) < 0x1p-28)
        return 1.0 + x;
    return exp_core(x, 0.0);
}

typedef struct {
    double hi, lo;
} Pair;

static Pair two_sum(double a, double b) {
    double s = a + b;
    double bb = s - a;
    double err = (a - (s - bb)) + (b - bb);
    return (Pair){s, err};
}

static Pair log_pair(double x) {
    int k;
    double m = frexp(x, &k);
    if (m < 0.70710678118654752440) {
        m *= 2.0;
        k--;
    }
    double f = m - 1.0;
    double a = 2.0 + f;
    double a_err = f - (a - 2.0);
    double s = f / a;
    double s_lo = (fma(-s, a, f) - s * a_err) / a;
    double z = s * s, w = z * z;
    double t1 = w *
        (3.999999999940941908e-01 + w * (2.222219843214978396e-01 + w * 1.531383769920937332e-01));
    double t2 = z *
        (6.666666666666735130e-01 +
            w *
                (2.857142874366239149e-01 +
                    w * (1.818357216161805012e-01 + w * 1.479819860511658591e-01)));
    double r = t2 + t1;
    Pair main = two_sum(2.0 * s, s * r);
    main.lo += 2.0 * s_lo + s_lo * r;
    double dk = (double)k;
    Pair scaled = two_sum(dk * LN2_HI, main.hi);
    scaled.lo += main.lo + dk * LN2_LO;
    return two_sum(scaled.hi, scaled.lo);
}

double km_log(double x) {
    if (isnan(x) || x < 0.0)
        return NAN;
    if (x == 0.0)
        return -INFINITY;
    if (isinf(x))
        return x;
    Pair p = log_pair(x);
    return p.hi + p.lo;
}

double km_log10(double x) {
    if (isnan(x) || x < 0.0)
        return NAN;
    if (x == 0.0)
        return -INFINITY;
    if (isinf(x))
        return x;
    Pair p = log_pair(x);
    const double inv_hi = 4.34294481903251816668e-01;
    const double inv_lo = 1.09831965021676510e-17;
    double hi = p.hi * inv_hi;
    double lo = fma(p.hi, inv_hi, -hi) + p.hi * inv_lo + p.lo * inv_hi;
    return hi + lo;
}

static Pair fast_two_sum(double a, double b) {
    double s = a + b;
    return (Pair){s, b - (s - a)};
}

static Pair dd_mul(Pair a, Pair b) {
    double p = a.hi * b.hi;
    return fast_two_sum(p, fma(a.hi, b.hi, -p) + (a.hi * b.lo + a.lo * b.hi));
}

static Pair dd_div_small(Pair a, double n) {
    double q = a.hi / n;
    return fast_two_sum(q, (fma(-q, n, a.hi) + a.lo) / n);
}

static Pair dd_plus_one(Pair a) {
    Pair s = two_sum(1.0, a.hi);
    return fast_two_sum(s.hi, s.lo + a.lo);
}

/* 10^y held to about 2^-100 before its one rounding, so correctly rounded but in hard cases:
 * Python's 10 ** y (libm's pow) where km_pow(10, y) can miss by an ulp. */
double km_exp10(double y) {
    if (isnan(y))
        return y;
    const Pair log2_10 = {0x1.a934f0979a371p+1, 0x1.7f2495fb7fa6dp-53};
    const Pair ln2 = {0x1.62e42fefa39efp-1, 0x1.abc9e3b39803fp-56};
    Pair t = dd_mul((Pair){y, 0.0}, log2_10);
    if (t.hi > 1024.0)
        return INFINITY;
    if (t.hi < -1080.0)
        return 0.0;
    double k = nearbyint(t.hi);
    Pair r = dd_mul(fast_two_sum(t.hi - k, t.lo), ln2);
    /* exp(r) = 1 + r (1 + r/2 (1 + r/3 (...))), |r| <= ln2 / 2: 27 terms reach 2^-120. */
    Pair e = {1.0, 0.0};
    for (int n = 27; n >= 1; n--)
        e = dd_plus_one(dd_div_small(dd_mul(r, e), (double)n));
    return ldexp(e.hi + e.lo, (int)k);
}

static double pow_integer_base(double x, double y) {
    Pair l = log_pair(x);
    double hi = y * l.hi;
    double lo = fma(y, l.hi, -hi) + y * l.lo;
    Pair z = two_sum(hi, lo);
    if (z.hi > 709.782712893383973096)
        return INFINITY;
    if (z.hi < -745.13321910194110842)
        return 0.0;
    return exp_core(z.hi, z.lo);
}

double km_pow(double x, double y) {
    if (y == 0.0)
        return 1.0;
    if (isnan(x) || isnan(y))
        return NAN;
    if (y == 1.0)
        return x;
    if (x == 1.0)
        return 1.0;
    if (x == 0.0)
        return y > 0 ? 0.0 : INFINITY;
    if (x < 0.0) {
        if (y != floor(y))
            return NAN;
        double magnitude = pow_integer_base(-x, y);
        return fmod(y, 2.0) == 0.0 ? magnitude : -magnitude;
    }
    if (isinf(x))
        return y > 0 ? INFINITY : 0.0;
    return pow_integer_base(x, y);
}

static const double S1 = -1.66666666666666324348e-01, S2 = 8.33333333332248946124e-03,
                    S3 = -1.98412698298579493134e-04, S4 = 2.75573137070700676789e-06,
                    S5 = -2.50507602534068634195e-08, S6 = 1.58969099521155010221e-10;
static const double C1 = 4.16666666666666019037e-02, C2 = -1.38888888888741095749e-03,
                    C3 = 2.48015872894767294178e-05, C4 = -2.75573143513906633035e-07,
                    C5 = 2.08757232129817482790e-09, C6 = -1.13596475577881948265e-11;

static double kernel_sin(double x, double y) {
    double z = x * x, v = z * x;
    double r = S2 + z * (S3 + z * (S4 + z * (S5 + z * S6)));
    return x - ((z * (0.5 * y - v * r) - y) - v * S1);
}

static double kernel_cos(double x, double y) {
    if (fabs(x) < 0x1p-27)
        return 1.0;
    double z = x * x;
    double r = z * (C1 + z * (C2 + z * (C3 + z * (C4 + z * (C5 + z * C6)))));
    if (fabs(x) < 0.3)
        return 1.0 - (0.5 * z - (z * r - x * y));
    double qx = fabs(x) > 0.78125 ? 0.28125 : from_high_word(high_word(fabs(x)) - 0x00200000);
    double hz = 0.5 * z - qx;
    return (1.0 - qx) - (hz - (z * r - x * y));
}

static int reduce(double x, double *y0, double *y1) {
    const double pio2_1 = 1.57079632673412561417e+00, pio2_1t = 6.07710050650619224932e-11;
    const double pio2_2 = 6.07710050630396597660e-11, pio2_2t = 2.02226624879595063154e-21;
    const double pio2_3 = 2.02226624871116645580e-21, pio2_3t = 8.47842766036889956997e-32;
    const double invpio2 = 6.36619772367581382433e-01;
    double fn = floor(x * invpio2 + 0.5);
    int n = (int)fn;
    double r = x - fn * pio2_1;
    double w = fn * pio2_1t;
    *y0 = r - w;
    int j = exponent_of(x);
    if (j - exponent_of(*y0) > 16) {
        double t = r;
        w = fn * pio2_2;
        r = t - w;
        w = fn * pio2_2t - ((t - r) - w);
        *y0 = r - w;
        if (j - exponent_of(*y0) > 49) {
            t = r;
            w = fn * pio2_3;
            r = t - w;
            w = fn * pio2_3t - ((t - r) - w);
            *y0 = r - w;
        }
    }
    *y1 = (r - *y0) - w;
    return n;
}

static double sin_or_cos(double x, int shift) {
    if (isnan(x) || isinf(x))
        return NAN;
    double y0 = x, y1 = 0.0;
    int n = 0;
    if (fabs(x) > 7.85398163397448278999e-01)
        n = reduce(x, &y0, &y1);
    switch ((n + shift) & 3) {
    case 0: return kernel_sin(y0, y1);
    case 1: return kernel_cos(y0, y1);
    case 2: return -kernel_sin(y0, y1);
    default: return -kernel_cos(y0, y1);
    }
}

double km_sin(double x) {
    if (fabs(x) < 0x1p-27)
        return x;
    return sin_or_cos(x, 0);
}

double km_cos(double x) { return sin_or_cos(x, 1); }

static const double ATAN_HI[] = {4.63647609000806093515e-01, 7.85398163397448278999e-01,
    9.82793723247329054082e-01, 1.57079632679489655800e+00};
static const double ATAN_LO[] = {2.26987774529616870924e-17, 3.06161699786838301793e-17,
    1.39033110312309984516e-17, 6.12323399573676603587e-17};
static const double AT[] = {3.33333333333329318027e-01, -1.99999999998764832476e-01,
    1.42857142725034663711e-01, -1.11111104054623557880e-01, 9.09088713343650656196e-02,
    -7.69187620504482999495e-02, 6.66107313738753120669e-02, -5.83357013379057348645e-02,
    4.97687799461593236017e-02, -3.65315727442169155270e-02, 1.62858201153657823623e-02};

static int atan_reduce(double *x) {
    double a = fabs(*x);
    if (a < 0.4375)
        return -1;
    if (a < 0.6875) {
        *x = (2.0 * a - 1.0) / (2.0 + a);
        return 0;
    }
    if (a < 1.1875) {
        *x = (a - 1.0) / (a + 1.0);
        return 1;
    }
    if (a < 2.4375) {
        *x = (a - 1.5) / (1.0 + 1.5 * a);
        return 2;
    }
    *x = -1.0 / a;
    return 3;
}

double km_atan(double x) {
    if (isnan(x))
        return x;
    if (fabs(x) >= 0x1p66)
        return x > 0 ? ATAN_HI[3] + ATAN_LO[3] : -ATAN_HI[3] - ATAN_LO[3];
    if (fabs(x) < 0x1p-27)
        return x;
    double sign = x < 0 ? -1.0 : 1.0;
    int id = atan_reduce(&x);
    double z = x * x, w = z * z;
    double s1 = z * (AT[0] + w * (AT[2] + w * (AT[4] + w * (AT[6] + w * (AT[8] + w * AT[10])))));
    double s2 = w * (AT[1] + w * (AT[3] + w * (AT[5] + w * (AT[7] + w * AT[9]))));
    if (id < 0)
        return x - x * (s1 + s2);
    double r = ATAN_HI[id] - ((x * (s1 + s2) - ATAN_LO[id]) - x);
    return sign * r;
}

static const double PIO2_HI = 1.57079632679489655800e+00, PIO2_LO = 6.12323399573676603587e-17,
                    PIO4_HI = 7.85398163397448278999e-01;

static double asin_ratio(double t) {
    double p = t *
        (1.66666666666666657415e-01 +
            t *
                (-3.25565818622400915405e-01 +
                    t *
                        (2.01212532134862925881e-01 +
                            t *
                                (-4.00555345006794114027e-02 +
                                    t *
                                        (7.91534994289814532176e-04 +
                                            t * 3.47933107596021167570e-05)))));
    double q = 1.0 +
        t *
            (-2.40339491173441421878e+00 +
                t *
                    (2.02094576023350569471e+00 +
                        t * (-6.88283971605453293030e-01 + t * 7.70381505559019352791e-02)));
    return p / q;
}

double km_asin(double x) {
    double a = fabs(x);
    if (isnan(x) || a > 1.0)
        return NAN;
    if (a == 1.0)
        return x * PIO2_HI + x * PIO2_LO;
    if (a < 0.5) {
        if (a < 0x1p-27)
            return x;
        return x + x * asin_ratio(x * x);
    }
    double t = (1.0 - a) * 0.5;
    double r = asin_ratio(t);
    double s = sqrt(t);
    double result;
    if (a >= 0.975) {
        result = PIO2_HI - (2.0 * (s + s * r) - PIO2_LO);
    } else {
        double w = with_low_cleared(s);
        double c = (t - w * w) / (s + w);
        double p = 2.0 * s * r - (PIO2_LO - 2.0 * c);
        double q = PIO4_HI - 2.0 * w;
        result = PIO4_HI - (p - q);
    }
    return x > 0 ? result : -result;
}

double km_acos(double x) {
    const double pi = 3.14159265358979311600e+00;
    double a = fabs(x);
    if (isnan(x) || a > 1.0)
        return NAN;
    if (a == 1.0)
        return x > 0 ? 0.0 : pi + 2.0 * PIO2_LO;
    if (a < 0.5) {
        if (a <= 0x1p-57)
            return PIO2_HI + PIO2_LO;
        return PIO2_HI - (x - (PIO2_LO - x * asin_ratio(x * x)));
    }
    if (x < 0) {
        double z = (1.0 + x) * 0.5;
        double s = sqrt(z);
        double w = asin_ratio(z) * s - PIO2_LO;
        return pi - 2.0 * (s + w);
    }
    double z = (1.0 - x) * 0.5;
    double s = sqrt(z);
    double df = with_low_cleared(s);
    double c = (z - df * df) / (s + df);
    double w = asin_ratio(z) * s + c;
    return 2.0 * (df + w);
}

double km_acosh(double x) {
    if (isnan(x) || x < 1.0)
        return NAN;
    return km_log(x + sqrt((x - 1.0) * (x + 1.0)));
}

double km_hypot(double x, double y) {
    x = fabs(x);
    y = fabs(y);
    if (isinf(x) || isinf(y))
        return INFINITY;
    if (isnan(x) || isnan(y))
        return NAN;
    double big = x > y ? x : y, small = x > y ? y : x;
    if (big == 0.0)
        return 0.0;
    int e;
    frexp(big, &e);
    double a = ldexp(big, -e), b = ldexp(small, -e);
    Pair aa = {a * a, fma(a, a, -(a * a))};
    Pair bb = {b * b, fma(b, b, -(b * b))};
    Pair sum = two_sum(aa.hi, bb.hi);
    double total = sum.hi + (sum.lo + aa.lo + bb.lo);
    double root = sqrt(total);
    double correction = (total - root * root - fma(root, root, -(root * root))) / (2.0 * root);
    return ldexp(root + correction, e);
}

double km_lgamma(double x) {
    static const double p[] = {0.99999999999980993, 676.5203681218851, -1259.1392167224028,
        771.32342877765313, -176.61502916214059, 12.507343278686905, -0.13857109526572012,
        9.9843695780195716e-6, 1.5056327351493116e-7};
    if (x < 0.5)
        return km_log(KM_PI / fabs(km_sin(KM_PI * x))) - km_lgamma(1.0 - x);
    x -= 1.0;
    double a = p[0];
    double t = x + 7.5;
    for (int i = 1; i < 9; i++)
        a += p[i] / (x + (double)i);
    return 0.91893853320467274178 + (x + 0.5) * km_log(t) - t + km_log(a);
}

static double rational(const double *num, const double *den, double r) {
    double top = num[7], bottom = den[7];
    for (int i = 6; i >= 0; i--) {
        top = top * r + num[i];
        bottom = bottom * r + den[i];
    }
    return top / bottom;
}

double km_normal_ppf(double p) {
    static const double a[] = {3.3871328727963666080e0, 1.3314166789178437745e+2,
        1.9715909503065514427e+3, 1.3731693765509461125e+4, 4.5921953931549871457e+4,
        6.7265770927008700853e+4, 3.3430575583588128105e+4, 2.5090809287301226727e+3};
    static const double b[] = {1.0, 4.2313330701600911252e+1, 6.8718700749205790830e+2,
        5.3941960214247511077e+3, 2.1213794301586595867e+4, 3.9307895800092710610e+4,
        2.8729085735721942674e+4, 5.2264952788528545610e+3};
    static const double c[] = {1.42343711074968357734e0, 4.63033784615654529590e0,
        5.76949722146069140550e0, 3.64784832476320460504e0, 1.27045825245236838258e0,
        2.41780725177450611770e-1, 2.27238449892691845833e-2, 7.74545014278341407640e-4};
    static const double d[] = {1.0, 2.05319162663775882187e0, 1.67638483018380384940e0,
        6.89767334985100004550e-1, 1.48103976427480074590e-1, 1.51986665636164571966e-2,
        5.47593808499534494600e-4, 1.05075007164441684324e-9};
    static const double e[] = {6.65790464350110377720e0, 5.46378491116411436990e0,
        1.78482653991729133580e0, 2.96560571828504891230e-1, 2.65321895265761230930e-2,
        1.24266094738807843860e-3, 2.71155556874348757815e-5, 2.01033439929228813265e-7};
    static const double f[] = {1.0, 5.99832206555887937690e-1, 1.36929880922735805310e-1,
        1.48753612908506148525e-2, 7.86869131145613259100e-4, 1.84631831751005468180e-5,
        1.42151175831644588870e-7, 2.04426310338993978564e-15};
    if (isnan(p) || p < 0.0 || p > 1.0)
        return NAN;
    if (p == 0.0)
        return -INFINITY;
    if (p == 1.0)
        return INFINITY;
    double q = p - 0.5;
    if (fabs(q) <= 0.425)
        return q * rational(a, b, 0.180625 - q * q);
    double r = sqrt(-km_log(q < 0 ? p : 1.0 - p));
    double value = r <= 5.0 ? rational(c, d, r - 1.6) : rational(e, f, r - 5.0);
    return q < 0 ? -value : value;
}

double km_normal_isf(double p) { return -km_normal_ppf(p); }

static double beta_fraction(double a, double b, double x) {
    const double tiny = 1e-300;
    double qab = a + b, qap = a + 1.0, qam = a - 1.0;
    double c = 1.0, d = 1.0 - qab * x / qap;
    if (fabs(d) < tiny)
        d = tiny;
    d = 1.0 / d;
    double h = d;
    for (int m = 1; m <= 300; m++) {
        double m2 = 2.0 * m;
        double aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        d = fabs(d) < tiny ? 1.0 / tiny : 1.0 / d;
        c = 1.0 + aa / c;
        if (fabs(c) < tiny)
            c = tiny;
        h *= d * c;
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        d = fabs(d) < tiny ? 1.0 / tiny : 1.0 / d;
        c = 1.0 + aa / c;
        if (fabs(c) < tiny)
            c = tiny;
        double delta = d * c;
        h *= delta;
        if (fabs(delta - 1.0) < 1e-16)
            break;
    }
    return h;
}

static double incomplete_beta(double a, double b, double x) {
    if (x <= 0.0)
        return 0.0;
    if (x >= 1.0)
        return 1.0;
    double front = km_exp(
        km_lgamma(a + b) - km_lgamma(a) - km_lgamma(b) + a * km_log(x) + b * km_log(1.0 - x));
    if (x < (a + 1.0) / (a + b + 2.0))
        return front * beta_fraction(a, b, x) / a;
    return 1.0 - front * beta_fraction(b, a, 1.0 - x) / b;
}

double km_student_sf(double t, double dof) {
    if (isnan(t))
        return NAN;
    double x = dof / (dof + t * t);
    double tail = 0.5 * incomplete_beta(0.5 * dof, 0.5, x);
    return t >= 0 ? tail : 1.0 - tail;
}
