#ifndef KX_WAVELET_H
#define KX_WAVELET_H

#include "kx.h"

enum { MAD_WINDOW = 15001 };

typedef struct {
    int64_t rows;
    int64_t n;
    double *v;
} Matrix;

typedef struct {
    int64_t n;
    int32_t *rank;
    double *sorted;
} Ranking;

Matrix matrix_new(int64_t rows, int64_t n);
double *matrix_row(Matrix m, int64_t row);
Matrix ocwt(const double *x, int64_t n);
Matrix ocwt_levels(const double *x, int64_t n, int64_t most);
Matrix ocwt_sparse(const double *x, int64_t n, int64_t most);
int64_t mad_window_key(int64_t n, int64_t window);
Ranking ranking_new(const double *x, int64_t n);
Ranking magnitude_ranking(const double *x, int64_t n);
void running_median_ranked(const Ranking *r, int64_t window, double *out);
void running_median(const double *x, int64_t n, int64_t window, double *out);
void mad_weights(
    const double *x, int64_t n, int64_t window, const Ranking *magnitude, double *sig2);

#endif
