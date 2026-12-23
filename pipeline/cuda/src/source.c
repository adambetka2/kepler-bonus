#include "source.h"

#include "fits.h"
#include "kmath.h"
#include "npz.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const double FLUX_AT_KP12 = 2.16e5;
static const double COLOUR_KNOT = 1.75;
static const double COLOUR_SLOPE = 0.148;
/* SAP share model's scale on PSF Flat's ruler (photometry/star_share.py SHARE_SCALE). */
static const double SHARE_SCALE = 1.05;

void read_stellar(Stellar *stellar, const Json *object) {
    stellar->teff = json_number(object, "teff");
    stellar->logg = json_number(object, "logg");
    stellar->density = json_number(object, "density_solar");
    kx_require(stellar->density > 0, "Stellar density must be positive");
}

static void copy_identity(Identity *identity, const Json *packet) {
    memset(identity, 0, sizeof(*identity));
    snprintf(
        identity->source_id, sizeof(identity->source_id), "%s", json_string(packet, "source_id"));
    identity->kic = (int64_t)json_number_or(packet, "kic", 0);
    identity->parent_kic = (int64_t)json_number_or(packet, "parent_kic", 0);
    identity->ra_deg = json_number_or(packet, "ra_deg", NAN);
    identity->dec_deg = json_number_or(packet, "dec_deg", NAN);
    identity->epoch_year = 2016.0;
}

void load_packet(Lightcurve *lc, Identity *identity, const char *directory) {
    size_t length = 0;
    char *text = (char *)read_file(kx_format("%s/packet.json", directory), &length);
    Json *packet = json_parse(text, length);
    copy_identity(identity, packet);
    Npz npz = npz_read(kx_format("%s/photometry.npz", directory));
    memset(lc, 0, sizeof(*lc));
    lightcurve_allocate(lc, npz_doubles(&npz, "time").n);
    lc->view = strcmp(json_string(packet, "view"), "sap_flat") == 0 ? VIEW_SAP_FLAT : VIEW_PSF_FLAT;
    lc->exposure_days = json_number(packet, "exposure_days");
    read_stellar(&lc->stellar, json_get(packet, "stellar"));
    lc->time = npz_doubles(&npz, "time");
    lc->flux = npz_doubles(&npz, "flux");
    lc->error = npz_doubles(&npz, "error");
    lc->native_flux = npz_doubles(&npz, "native_flux");
    lc->native_error = npz_doubles(&npz, "native_error");
    lc->cadence = npz_ints(&npz, "cadence");
    lc->quarter = npz_ints(&npz, "quarter");
    lc->quality = npz_ints(&npz, "quality");
    lc->flatten_mask = npz_ints(&npz, "flatten_mask");
    lc->native_index = npz_ints(&npz, "native_index");
    lc->mask = npz_bools(&npz, "mask");
    IVec bits = npz_ints(&npz, "exclusion_bits");
    lc->bits = kx_alloc((size_t)lc->n);
    for (int64_t i = 0; i < lc->n; i++)
        lc->bits[i] = (unsigned char)bits.v[i];
    if (npz_has(&npz, "star_share"))
        lc->star_share = npz_doubles(&npz, "star_share");
}

static double header_or_nan(const FitsHdu *hdu, const char *key) {
    double value = NAN;
    return fits_key_double(hdu, key, &value) ? value : NAN;
}

static int64_t header_or_zero(const FitsHdu *hdu, const char *key) {
    double value = NAN;
    return fits_key_double(hdu, key, &value) && isfinite(value) ? (int64_t)value : 0;
}

static double expected_flux(const FitsHdu *primary) {
    double g = header_or_nan(primary, "GMAG");
    double bp_rp = header_or_nan(primary, "BPMAG") - header_or_nan(primary, "RPMAG");
    if (!isfinite(g))
        return NAN;
    double kp = isfinite(bp_rp) ? g + COLOUR_SLOPE * fmax(0.0, bp_rp - COLOUR_KNOT) : g;
    return FLUX_AT_KP12 * km_exp10(-0.4 * (kp - 12));
}

static double quarter_share(const FitsHdu *hdu, double expected) {
    Vec sap = fits_column(hdu, "SAP_FLUX");
    int64_t m = 0;
    for (int64_t i = 0; i < sap.n; i++)
        if (isfinite(sap.v[i]))
            sap.v[m++] = sap.v[i];
    sap.n = m;
    double level = m ? vec_median(sap) : NAN;
    double capture = header_or_nan(hdu, "FLFRCSAP"), inside = header_or_nan(hdu, "PSFFRAC");
    bool known = isfinite(level) && isfinite(capture) && isfinite(inside);
    if (!isfinite(expected) || !known || level <= 0)
        return 1.0;
    return fmin(1.0, SHARE_SCALE * capture * inside * expected / level);
}

static void star_shares(Lightcurve *lc, const Fits *fits) {
    double share[MAX_QUARTERS];
    for (int q = 0; q < MAX_QUARTERS; q++)
        share[q] = 1.0;
    double expected = expected_flux(&fits->hdu[0]);
    for (int h = 1; h < fits->count; h++) {
        const FitsHdu *hdu = &fits->hdu[h];
        if (strncmp(hdu->extname, "LIGHTCURVE_Q", 12) != 0)
            continue;
        int q = (int)strtol(hdu->extname + 12, NULL, 10);
        if (q >= 0 && q < MAX_QUARTERS)
            share[q] = quarter_share(hdu, expected);
    }
    for (int64_t i = 0; i < lc->n; i++) {
        int64_t q = lc->quarter.v[i];
        lc->star_share.v[i] = q >= 0 && q < MAX_QUARTERS ? share[q] : 1.0;
    }
}

static void fits_identity(Identity *identity, const FitsHdu *primary) {
    char text[80];
    memset(identity, 0, sizeof(*identity));
    kx_require(fits_key_string(primary, "GAIAID", text, sizeof(text)), "fits: no GAIAID");
    const char *prefix = "Gaia DR3 ";
    const char *id = strncmp(text, prefix, strlen(prefix)) == 0 ? text + strlen(prefix) : text;
    size_t length = strnlen(id, sizeof(identity->source_id) - 1);
    memcpy(identity->source_id, id, length);
    identity->source_id[length] = 0;
    identity->kic = header_or_zero(primary, "KEPLERID");
    identity->parent_kic = header_or_zero(primary, "TPFORG");
    identity->ra_deg = header_or_nan(primary, "RA_OBJ");
    identity->dec_deg = header_or_nan(primary, "DEC_OBJ");
    identity->epoch_year = header_or_nan(primary, "EQUINOX");
}

void load_fits_open(Lightcurve *lc, Identity *identity, const Fits *fits) {
    const FitsHdu *primary = &fits->hdu[0];
    char timesys[16], timeunit[32];
    kx_require(fits_key_string(primary, "TIMESYS", timesys, sizeof(timesys)) &&
            strcmp(timesys, "TDB") == 0,
        "Unexpected KBonus time scale");
    const FitsHdu *table = fits_find(fits, "LIGHTCURVE_STITCHED");
    kx_require(table != NULL, "No LIGHTCURVE_STITCHED");
    kx_require(fits_column_unit(table, "TIME", timeunit, sizeof(timeunit)) &&
            strcmp(timeunit, "BJD - 2454833") == 0,
        "Unexpected KBonus time origin");
    fits_identity(identity, primary);
    View view = lc->view;
    Stellar stellar = lc->stellar;
    memset(lc, 0, sizeof(*lc));
    lightcurve_allocate(lc, table->rows);
    lc->view = view;
    lc->stellar = stellar;
    lc->exposure_days = header_or_nan(primary, "XPOSURE") / 86400.0;
    bool sap = view == VIEW_SAP_FLAT;
    lc->time = fits_column(table, "TIME");
    lc->flux = fits_column(table, sap ? "SAP_FLUX" : "PSF_FLAT_FLUX");
    lc->error = fits_column(table, sap ? "SAP_FLUX_ERR" : "PSF_FLAT_FLUX_ERR");
    lc->cadence = fits_column_ints(table, "CADENCENO");
    lc->quarter = fits_column_ints(table, "QUARTER");
    lc->quality = fits_column_ints(table, "SAP_QUALITY");
    lc->flatten_mask = fits_column_ints(table, "FLATTEN_MASK");
    if (sap)
        star_shares(lc, fits);
}

void load_fits(Lightcurve *lc, Identity *identity, const unsigned char *buffer, size_t length) {
    Fits *fits = kx_alloc(sizeof(Fits));
    fits_open(fits, buffer, length);
    load_fits_open(lc, identity, fits);
}
