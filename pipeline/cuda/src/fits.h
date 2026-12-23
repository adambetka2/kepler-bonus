#ifndef KX_FITS_H
#define KX_FITS_H

#include "kx.h"

enum { FITS_MAX_HDUS = 96, FITS_MAX_COLUMNS = 64 };

typedef struct {
    char name[24];
    char type;
    int repeat;
    int offset;
} FitsColumn;

typedef struct {
    const char *header;
    int64_t cards;
    const unsigned char *data;
    int64_t rows;
    int64_t row_bytes;
    int columns;
    FitsColumn column[FITS_MAX_COLUMNS];
    char extname[32];
} FitsHdu;

typedef struct {
    int count;
    FitsHdu hdu[FITS_MAX_HDUS];
} Fits;

void fits_open(Fits *fits, const unsigned char *buffer, size_t length);
const FitsHdu *fits_find(const Fits *fits, const char *extname);
bool fits_key_double(const FitsHdu *hdu, const char *key, double *value);
bool fits_key_string(const FitsHdu *hdu, const char *key, char *value, size_t size);
Vec fits_column(const FitsHdu *hdu, const char *name);
IVec fits_column_ints(const FitsHdu *hdu, const char *name);
bool fits_column_unit(const FitsHdu *hdu, const char *name, char *value, size_t size);
bool fits_has_column(const FitsHdu *hdu, const char *name);

#endif
