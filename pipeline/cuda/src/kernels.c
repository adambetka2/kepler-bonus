#include "kernels.h"

#include "kmath.h"
#include "parallel.h"

#include <math.h>

static double expit(double x) {
    if (x >= 37.0)
        return 1.0;
    if (x <= -710.0)
        return 0.0;
    return 1.0 / (1.0 + km_exp(-x));
}

static double one_minus_exp(double x) { return x <= -38.0 ? 1.0 : 1.0 - km_exp(x); }

static double jump(double t, double a, double b, double t0) { return a * expit(b * (t - t0)); }

static double box(double t, double a, double b, double tdur, double t0) {
    double half = tdur / 2.0;
    return jump(t - half, a, b, t0) - jump(t + half, a, b, t0);
}

static double poly_box(double t, double pl, double a, double b, double tdur, double t0) {
    double half = tdur / 2.0;
    if (b * ((t - half) - t0) <= -40.0 && b * ((t + half) - t0) <= -40.0 && fabs(a) <= 1.0 &&
        fabs(pl) >= 0.5 && isfinite(pl))
        return pl;
    return pl + box(t, a, b, tdur, t0);
}

static double spsd(double t, double a, double b, double t0, double d, double tdur) {
    double half = tdur / 2.0;
    return jump(t, a, b, t0) * one_minus_exp((-d) * (t - half));
}

static double sine_term(double t, double a, double tdur, double t0) {
    return (-a) * km_cos((t - t0) / (2.0 * tdur));
}

static double poly(double x, double c0, double c1, double c2) {
    return ((c1 * x) + (c2 * (x * x))) + c0;
}

static double model_at(KernelKind kind, double t, const double *p) {
    switch (kind) {
    case KERNEL_TRAP: return poly_box(t, poly(t, p[4], p[5], p[6]), p[0], p[1], p[2], p[3]);
    case KERNEL_BOX: return poly_box(t, poly(t, p[3], p[4], p[5]), p[0], 5e3, p[1], p[2]);
    case KERNEL_SPSD: return poly(t, p[4], p[5], p[6]) + spsd(t, p[0], 9999.0, p[2], p[1], p[3]);
    default: return poly(t, p[3], p[4], p[5]) + sine_term(t, p[0], p[1], p[2]);
    }
}

typedef struct {
    const KernelFit *fit;
    const double *p;
    double *out;
} ResidualJob;

enum { RESIDUAL_CHUNK = 4096 };

static void residual_chunk(void *context, int64_t chunk, int worker) {
    (void)worker;
    const ResidualJob *job = context;
    const KernelFit *k = job->fit;
    int64_t end = (chunk + 1) * RESIDUAL_CHUNK < k->n ? (chunk + 1) * RESIDUAL_CHUNK : k->n;
    for (int64_t i = chunk * RESIDUAL_CHUNK; i < end; i++) {
        double model = model_at(k->kind, k->x[i], job->p);
        double error = k->kind == KERNEL_SINE ? k->err[i] * k->err[i] : k->err[i];
        job->out[i] = (k->data[i] - model) / error;
    }
}

int kernel_residual(void *context, const double *values, double *out) {
    const KernelFit *k = context;
    double p[KERNEL_PARAMS] = {0};
    for (int j = 0; j < k->count; j++)
        p[j] = values[k->map[j]];
    ResidualJob job = {k, p, out};
    int64_t chunks = (k->n + RESIDUAL_CHUNK - 1) / RESIDUAL_CHUNK;
    parallel_run((int)(chunks - 1), chunks, residual_chunk, &job);
    return 0;
}
