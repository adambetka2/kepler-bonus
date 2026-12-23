#ifndef KX_SVD_H
#define KX_SVD_H

#include <stdint.h>

#define SVD_MAX_COLUMNS 8

typedef struct {
    int n;
    double s[SVD_MAX_COLUMNS];
    double v[SVD_MAX_COLUMNS * SVD_MAX_COLUMNS];
    double uf[SVD_MAX_COLUMNS];
} SvdProjection;

double lsq_dot(const double *a, const double *b, int64_t n);
void svd_project(double *a, int64_t rows, int n, double *rhs, SvdProjection *out);

#endif
