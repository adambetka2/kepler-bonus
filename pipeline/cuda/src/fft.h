#ifndef KX_FFT_H
#define KX_FFT_H

#include "kx.h"

typedef struct {
    int64_t size;
    int64_t half;
    double *cos_table;
    double *sin_table;
    int64_t *reverse;
    double *stage_cos;
    double *stage_forward;
    double *stage_inverse;
    double *work_re;
    double *work_im;
} FftPlan;

FftPlan fft_plan(int64_t size);
FftPlan fft_plan_copy(const FftPlan *plan);
void rfft(const FftPlan *plan, const double *x, int64_t count, double *re, double *im);
void irfft(const FftPlan *plan, const double *re, const double *im, double *x);

#endif
