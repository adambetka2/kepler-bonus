#include "npz.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zlib.h>

unsigned char *read_file(const char *path, size_t *length) {
    FILE *file = fopen(path, "rb");
    kx_require(file != NULL, "cannot open %s", path);
    fseek(file, 0, SEEK_END);
    long size = ftell(file);
    fseek(file, 0, SEEK_SET);
    unsigned char *data = kx_alloc((size_t)size + 1);
    size_t got = fread(data, 1, (size_t)size, file);
    fclose(file);
    kx_require(got == (size_t)size, "short read %s", path);
    data[size] = 0;
    *length = (size_t)size;
    return data;
}

static uint32_t le32(const unsigned char *p) {
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

static uint16_t le16(const unsigned char *p) { return (uint16_t)(p[0] | p[1] << 8); }

static unsigned char *inflate_member(const unsigned char *source, size_t packed, size_t size) {
    unsigned char *out = kx_alloc(size + 1);
    z_stream stream;
    memset(&stream, 0, sizeof(stream));
    kx_require(inflateInit2(&stream, -15) == Z_OK, "npz: inflate init");
    stream.next_in = (unsigned char *)source;
    stream.avail_in = (uInt)packed;
    stream.next_out = out;
    stream.avail_out = (uInt)size;
    int status = inflate(&stream, Z_FINISH);
    inflateEnd(&stream);
    kx_require(status == Z_STREAM_END && stream.total_out == size, "npz: inflate failed");
    return out;
}

static void parse_shape(const char *header, NpyArray *array) {
    const char *descr = strstr(header, "'descr': '");
    kx_require(descr != NULL, "npz: no descr");
    descr += 10;
    array->big = descr[0] == '>';
    array->kind = descr[1];
    array->size = (int)strtol(descr + 2, NULL, 10);
    kx_require(strstr(header, "'fortran_order': False") != NULL, "npz: fortran order");
    const char *shape = strstr(header, "'shape': (");
    kx_require(shape != NULL, "npz: no shape");
    array->n = strtoll(shape + 10, NULL, 10);
}

static void parse_npy(unsigned char *data, size_t size, NpyArray *array) {
    kx_require(size > 10 && memcmp(data, "\x93NUMPY", 6) == 0, "npz: not npy");
    size_t header_length = data[6] == 1 ? le16(data + 8) : le32(data + 8);
    size_t offset = data[6] == 1 ? 10 : 12;
    char *header = kx_alloc(header_length + 1);
    memcpy(header, data + offset, header_length);
    header[header_length] = 0;
    parse_shape(header, array);
    array->data = data + offset + header_length;
    kx_require((size_t)array->n * (size_t)array->size + offset + header_length <= size,
        "npz: truncated %s", array->name);
}

static size_t find_directory(const unsigned char *file, size_t length) {
    for (size_t i = length - 22;; i--) {
        if (le32(file + i) == 0x06054b50)
            return i;
        kx_require(i > 0, "npz: no zip directory");
    }
}

static size_t read_member(const unsigned char *file, size_t entry, NpyArray *array) {
    uint16_t method = le16(file + entry + 10);
    uint32_t packed = le32(file + entry + 20);
    uint32_t size = le32(file + entry + 24);
    uint16_t name_length = le16(file + entry + 28);
    uint16_t extra = le16(file + entry + 30);
    uint16_t comment = le16(file + entry + 32);
    uint32_t local = le32(file + entry + 42);
    kx_require(packed != 0xffffffffU && size != 0xffffffffU, "npz: zip64 unsupported");
    size_t keep = name_length < 63 ? name_length : 63;
    memcpy(array->name, file + entry + 46, keep);
    array->name[keep] = 0;
    char *dot = strstr(array->name, ".npy");
    if (dot)
        *dot = 0;
    size_t start = local + 30 + le16(file + local + 26) + le16(file + local + 28);
    unsigned char *member =
        method == 0 ? (unsigned char *)file + start : inflate_member(file + start, packed, size);
    parse_npy(member, size, array);
    return entry + 46 + name_length + extra + comment;
}

Npz npz_read(const char *path) {
    size_t length = 0;
    unsigned char *file = read_file(path, &length);
    kx_require(length > 22, "npz: too short %s", path);
    size_t end = find_directory(file, length);
    Npz npz;
    memset(&npz, 0, sizeof(npz));
    npz.count = le16(file + end + 10);
    kx_require(npz.count <= 32, "npz: too many arrays");
    size_t entry = le32(file + end + 16);
    for (int i = 0; i < npz.count; i++) {
        kx_require(le32(file + entry) == 0x02014b50, "npz: bad directory");
        entry = read_member(file, entry, &npz.arrays[i]);
    }
    return npz;
}

static const NpyArray *find(const Npz *npz, const char *name) {
    for (int i = 0; i < npz->count; i++)
        if (strcmp(npz->arrays[i].name, name) == 0)
            return &npz->arrays[i];
    kx_fail("npz: no array %s", name);
}

bool npz_has(const Npz *npz, const char *name) {
    for (int i = 0; i < npz->count; i++)
        if (strcmp(npz->arrays[i].name, name) == 0)
            return true;
    return false;
}

static const unsigned char *native_order(
    const unsigned char *p, int size, bool big, unsigned char *scratch) {
    if (!big)
        return p;
    for (int i = 0; i < size; i++)
        scratch[i] = p[size - 1 - i];
    return scratch;
}

static int64_t signed_at(const unsigned char *p, int size) {
    int16_t s16;
    int32_t s32;
    int64_t s64;
    switch (size) {
    case 1: return (int8_t)p[0];
    case 2: memcpy(&s16, p, 2); return s16;
    case 4: memcpy(&s32, p, 4); return s32;
    default: memcpy(&s64, p, 8); return s64;
    }
}

static int64_t unsigned_at(const unsigned char *p, int size) {
    uint16_t u16;
    uint32_t u32;
    uint64_t u64;
    switch (size) {
    case 1: return p[0];
    case 2: memcpy(&u16, p, 2); return u16;
    case 4: memcpy(&u32, p, 4); return u32;
    default: memcpy(&u64, p, 8); return (int64_t)u64;
    }
}

static int64_t integer_at(const NpyArray *a, int64_t i) {
    unsigned char scratch[8];
    const unsigned char *p = native_order(a->data + i * a->size, a->size, a->big, scratch);
    if (a->kind == 'i')
        return signed_at(p, a->size);
    return unsigned_at(p, a->size);
}

static double double_at(const NpyArray *a, int64_t i) {
    unsigned char scratch[8];
    const unsigned char *p = native_order(a->data + i * a->size, a->size, a->big, scratch);
    if (a->kind == 'f' && a->size == 8) {
        double d;
        memcpy(&d, p, 8);
        return d;
    }
    if (a->kind == 'f' && a->size == 4) {
        float f;
        memcpy(&f, p, 4);
        return f;
    }
    return (double)integer_at(a, i);
}

Vec npz_doubles(const Npz *npz, const char *name) {
    const NpyArray *a = find(npz, name);
    Vec x = vec_new(a->n);
    for (int64_t i = 0; i < a->n; i++)
        x.v[i] = double_at(a, i);
    return x;
}

IVec npz_ints(const Npz *npz, const char *name) {
    const NpyArray *a = find(npz, name);
    kx_require(a->kind != 'f', "npz: %s is not integer", name);
    IVec x = ivec_new(a->n);
    for (int64_t i = 0; i < a->n; i++)
        x.v[i] = integer_at(a, i);
    return x;
}

Mask npz_bools(const Npz *npz, const char *name) {
    const NpyArray *a = find(npz, name);
    Mask m = mask_new(a->n, false);
    for (int64_t i = 0; i < a->n; i++)
        m.v[i] = integer_at(a, i) != 0;
    return m;
}
