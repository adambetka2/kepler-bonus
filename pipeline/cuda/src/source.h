#ifndef KX_SOURCE_H
#define KX_SOURCE_H

#include "fits.h"
#include "json.h"
#include "prepare.h"

typedef struct {
    char source_id[32];
    int64_t kic;
    int64_t parent_kic;
    double ra_deg;
    double dec_deg;
    double epoch_year;
} Identity;

void load_packet(Lightcurve *lc, Identity *identity, const char *directory);
void load_fits(Lightcurve *lc, Identity *identity, const unsigned char *buffer, size_t length);
void load_fits_open(Lightcurve *lc, Identity *identity, const Fits *fits);
void read_stellar(Stellar *stellar, const Json *object);

#endif
