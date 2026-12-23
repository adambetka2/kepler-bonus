#ifndef KX_PREPARE_H
#define KX_PREPARE_H

#include "json.h"
#include "kx.h"

enum { MAX_QUARTERS = 32 };

typedef enum { VIEW_PSF_FLAT, VIEW_SAP_FLAT } View;

typedef struct {
    double teff;
    double logg;
    double density;
} Stellar;

typedef struct {
    int64_t n;
    Vec time;
    Vec flux;
    Vec error;
    Vec native_flux;
    Vec native_error;
    IVec cadence;
    IVec quarter;
    IVec quality;
    IVec flatten_mask;
    IVec native_index;
    Vec star_share;
    unsigned char *bits;
    Mask mask;
    double normalization[MAX_QUARTERS];
    double share_by_quarter[MAX_QUARTERS];
    double exposure_days;
    View view;
    Stellar stellar;
} Lightcurve;

typedef struct {
    int64_t retained_bits;
    double outlier_sigma;
    Vec window_start;
    Vec window_end;
} PrepareConfig;

PrepareConfig prepare_config(const Json *config, const char *root);
void prepare_lightcurve(Lightcurve *lc, const PrepareConfig *config);
void lightcurve_allocate(Lightcurve *lc, int64_t n);
int64_t lightcurve_usable(const Lightcurve *lc);

#endif
