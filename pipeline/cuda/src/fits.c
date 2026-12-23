#include "fits.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { BLOCK = 2880, CARD = 80 };

static bool card_is(const char *card, const char *key) {
    size_t n = strlen(key);
    if (strncmp(card, key, n) != 0)
        return false;
    for (size_t i = n; i < 8; i++)
        if (card[i] != ' ')
            return false;
    return card[8] == '=' && card[9] == ' ';
}

static const char *find_card(const FitsHdu *hdu, const char *key) {
    for (int64_t i = 0; i < hdu->cards; i++) {
        const char *card = hdu->header + i * CARD;
        if (card_is(card, key))
            return card;
    }
    return NULL;
}

bool fits_key_string(const FitsHdu *hdu, const char *key, char *value, size_t size) {
    const char *card = find_card(hdu, key);
    if (!card)
        return false;
    const char *start = memchr(card + 10, '\'', CARD - 10);
    if (!start)
        return false;
    size_t n = 0;
    for (const char *p = start + 1; p < card + CARD && *p != '\'' && n + 1 < size; p++)
        value[n++] = *p;
    while (n > 0 && value[n - 1] == ' ')
        n--;
    value[n] = 0;
    return true;
}

bool fits_key_double(const FitsHdu *hdu, const char *key, double *value) {
    const char *card = find_card(hdu, key);
    if (!card)
        return false;
    char text[72];
    memcpy(text, card + 10, 70);
    text[70] = 0;
    char *slash = strchr(text, '/');
    if (slash)
        *slash = 0;
    char *stop = NULL;
    double parsed = strtod(text, &stop);
    if (stop == text)
        return false;
    *value = parsed;
    return true;
}

static int64_t key_int(const FitsHdu *hdu, const char *key, int64_t fallback) {
    double value = 0;
    return fits_key_double(hdu, key, &value) ? (int64_t)value : fallback;
}

static int type_width(char type) {
    switch (type) {
    case 'D':
    case 'K': return 8;
    case 'E':
    case 'J': return 4;
    case 'I': return 2;
    default: return 1;
    }
}

static void read_columns(FitsHdu *hdu) {
    int64_t fields = key_int(hdu, "TFIELDS", 0);
    kx_require(fields <= FITS_MAX_COLUMNS, "fits: too many columns");
    int offset = 0;
    for (int i = 0; i < fields; i++) {
        char key[16], form[24];
        FitsColumn *column = &hdu->column[i];
        snprintf(key, sizeof(key), "TTYPE%d", i + 1);
        if (!fits_key_string(hdu, key, column->name, sizeof(column->name)))
            column->name[0] = 0;
        snprintf(key, sizeof(key), "TFORM%d", i + 1);
        kx_require(fits_key_string(hdu, key, form, sizeof(form)), "fits: missing %s", key);
        char *letter = form;
        column->repeat = isdigit((unsigned char)form[0]) ? (int)strtol(form, &letter, 10) : 1;
        column->type = *letter;
        column->offset = offset;
        offset += column->repeat * type_width(column->type);
    }
    hdu->columns = (int)fields;
}

static int64_t header_cards(const unsigned char *at, const unsigned char *end) {
    for (int64_t i = 0; at + (i + 1) * CARD <= end; i++)
        if (strncmp((const char *)at + i * CARD, "END     ", 8) == 0)
            return i + 1;
    kx_fail("fits: header without END");
}

static int64_t data_bytes(const FitsHdu *hdu) {
    int64_t bitpix = key_int(hdu, "BITPIX", 8);
    int64_t axes = key_int(hdu, "NAXIS", 0);
    if (axes == 0)
        return 0;
    int64_t count = 1;
    for (int64_t a = 1; a <= axes; a++) {
        char key[32];
        snprintf(key, sizeof(key), "NAXIS%lld", (long long)a);
        count *= key_int(hdu, key, 0);
    }
    int64_t bytes = (bitpix < 0 ? -bitpix : bitpix) / 8;
    return bytes * (count + key_int(hdu, "PCOUNT", 0)) * key_int(hdu, "GCOUNT", 1);
}

void fits_open(Fits *fits, const unsigned char *buffer, size_t length) {
    memset(fits, 0, sizeof(*fits));
    const unsigned char *at = buffer, *end = buffer + length;
    kx_require(length >= BLOCK && strncmp((const char *)buffer, "SIMPLE  =", 9) == 0,
        "fits: not a FITS file");
    while (at + BLOCK <= end && fits->count < FITS_MAX_HDUS) {
        FitsHdu *hdu = &fits->hdu[fits->count++];
        hdu->header = (const char *)at;
        hdu->cards = header_cards(at, end);
        at += (hdu->cards * CARD + BLOCK - 1) / BLOCK * BLOCK;
        hdu->data = at;
        hdu->rows = key_int(hdu, "NAXIS2", 0);
        hdu->row_bytes = key_int(hdu, "NAXIS1", 0);
        if (!fits_key_string(hdu, "EXTNAME", hdu->extname, sizeof(hdu->extname)))
            hdu->extname[0] = 0;
        if (find_card(hdu, "XTENSION") && find_card(hdu, "TFIELDS"))
            read_columns(hdu);
        int64_t bytes = data_bytes(hdu);
        kx_require(at + bytes <= end, "fits: truncated data in %s", hdu->extname);
        at += (bytes + BLOCK - 1) / BLOCK * BLOCK;
    }
}

const FitsHdu *fits_find(const Fits *fits, const char *extname) {
    for (int i = 0; i < fits->count; i++)
        if (strcmp(fits->hdu[i].extname, extname) == 0)
            return &fits->hdu[i];
    return NULL;
}

static const FitsColumn *column_named(const FitsHdu *hdu, const char *name) {
    for (int i = 0; i < hdu->columns; i++)
        if (strcmp(hdu->column[i].name, name) == 0)
            return &hdu->column[i];
    return NULL;
}

bool fits_has_column(const FitsHdu *hdu, const char *name) {
    return column_named(hdu, name) != NULL;
}

static uint64_t big_endian(const unsigned char *p, int width) {
    if (width == 8) {
        uint64_t v;
        memcpy(&v, p, 8);
        return __builtin_bswap64(v);
    }
    if (width == 4) {
        uint32_t v;
        memcpy(&v, p, 4);
        return __builtin_bswap32(v);
    }
    if (width == 2) {
        uint16_t v;
        memcpy(&v, p, 2);
        return __builtin_bswap16(v);
    }
    return p[0];
}

static double cell(const unsigned char *p, char type) {
    uint64_t bits = big_endian(p, type_width(type));
    double d;
    float f;
    uint32_t u32 = (uint32_t)bits;
    switch (type) {
    case 'D': memcpy(&d, &bits, 8); return d;
    case 'E': memcpy(&f, &u32, 4); return f;
    case 'K': return (double)(int64_t)bits;
    case 'J': return (int32_t)u32;
    case 'I': return (int16_t)(uint16_t)bits;
    case 'L': return p[0] == 'T';
    default: return p[0];
    }
}

static int64_t int_cell(const unsigned char *p, char type) {
    uint64_t bits = big_endian(p, type_width(type));
    uint32_t u32 = (uint32_t)bits;
    switch (type) {
    case 'K': return (int64_t)bits;
    case 'J': return (int32_t)u32;
    case 'I': return (int16_t)(uint16_t)bits;
    case 'L': return p[0] == 'T';
    case 'D':
    case 'E': return (int64_t)cell(p, type);
    default: return p[0];
    }
}

bool fits_column_unit(const FitsHdu *hdu, const char *name, char *value, size_t size) {
    const FitsColumn *column = column_named(hdu, name);
    if (!column)
        return false;
    char key[24];
    snprintf(key, sizeof(key), "TUNIT%d", (int)(column - hdu->column) + 1);
    return fits_key_string(hdu, key, value, size);
}

Vec fits_column(const FitsHdu *hdu, const char *name) {
    const FitsColumn *column = column_named(hdu, name);
    kx_require(
        column && column->repeat == 1, "fits: no scalar column %s in %s", name, hdu->extname);
    Vec x = vec_new(hdu->rows);
    for (int64_t r = 0; r < hdu->rows; r++)
        x.v[r] = cell(hdu->data + r * hdu->row_bytes + column->offset, column->type);
    return x;
}

IVec fits_column_ints(const FitsHdu *hdu, const char *name) {
    const FitsColumn *column = column_named(hdu, name);
    kx_require(
        column && column->repeat == 1, "fits: no scalar column %s in %s", name, hdu->extname);
    IVec x = ivec_new(hdu->rows);
    for (int64_t r = 0; r < hdu->rows; r++)
        x.v[r] = int_cell(hdu->data + r * hdu->row_bytes + column->offset, column->type);
    return x;
}
