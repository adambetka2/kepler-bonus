#ifndef KMATH_H
#define KMATH_H

double km_exp(double x);
double km_log(double x);
double km_log10(double x);
double km_pow(double x, double y);
double km_exp10(double y);
double km_sin(double x);
double km_cos(double x);
double km_atan(double x);
double km_asin(double x);
double km_acos(double x);
double km_acosh(double x);
double km_hypot(double x, double y);
double km_lgamma(double x);
double km_normal_ppf(double p);
double km_normal_isf(double p);
double km_student_sf(double t, double dof);

#define KM_PI 3.141592653589793

#endif
