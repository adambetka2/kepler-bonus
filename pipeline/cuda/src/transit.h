#ifndef KX_TRANSIT_H
#define KX_TRANSIT_H

#include "kx.h"

typedef struct {
    double t0;
    double per;
    double rp;
    double a;
    double inc_deg;
    double u[4];
} TransitParams;

void limb_darkening_load(const char *path);
void limb_darkening_nearest(double teff, double logg, double u[4]);
void occulted_flux(const double *d, int64_t n, double p, const double u[4], double *flux);
typedef struct LdCache LdCache;

LdCache *ld_cache_new(void);
void occulted_flux_fast(
    LdCache *cache, const double *d, int64_t n, double p, const double u[4], double *flux);
double batman_separation(const TransitParams *params, double t);
void batman_separations_runs(const TransitParams *params, const double *ts, const int64_t *order,
    const int64_t *runs, int64_t count, int factor, double *ds);
Vec transit_template(
    double width, double depth, const double u[4], double exposure, int64_t pad, double b);

#endif
