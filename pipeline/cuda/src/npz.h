#ifndef KX_NPZ_H
#define KX_NPZ_H

#include "kx.h"

typedef struct {
    char name[64];
    char kind;
    bool big;
    int size;
    int64_t n;
    unsigned char *data;
} NpyArray;

typedef struct {
    int count;
    NpyArray arrays[32];
} Npz;

Npz npz_read(const char *path);
Vec npz_doubles(const Npz *npz, const char *name);
IVec npz_ints(const Npz *npz, const char *name);
Mask npz_bools(const Npz *npz, const char *name);
bool npz_has(const Npz *npz, const char *name);

unsigned char *read_file(const char *path, size_t *length);

#endif
