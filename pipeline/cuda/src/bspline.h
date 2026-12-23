#ifndef KX_BSPLINE_H
#define KX_BSPLINE_H

#include "kx.h"

Vec linspace(double start, double stop, int64_t count);
int64_t bspline_interval(const double *knots, int64_t knot_count, double x);
void bspline_basis(const double *knots, int64_t interval, double x, double basis[4]);
Vec spline_trend(Vec time, Vec flux, double spacing);
Vec spline_fit_knots(Vec time, Vec flux, const bool *use, Vec knots, double ridge);
void solve_banded_spd(double *band, int64_t n, int width, double *rhs);

#endif
