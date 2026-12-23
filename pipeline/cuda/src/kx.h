#ifndef KX_H
#define KX_H

#include <setjmp.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct Block Block;

typedef struct {
    Block *head;
    size_t used;
    size_t total;
} Arena;

typedef struct {
    Arena arena;
    jmp_buf *fail;
    char message[512];
} Scope;

typedef struct {
    double *v;
    int64_t n;
} Vec;

typedef struct {
    int64_t *v;
    int64_t n;
} IVec;

typedef struct {
    bool *v;
    int64_t n;
} Mask;

typedef struct {
    Block *head;
    Block *next;
    size_t used;
    size_t total;
} ArenaMark;

Scope *kx_scope(void);
ArenaMark kx_mark(void);
void kx_release(ArenaMark mark);
void kx_scope_begin(Scope *scope, jmp_buf *fail);
void kx_scope_end(Scope *scope);
_Noreturn void kx_fail(const char *format, ...);
#define kx_require(condition, ...)                                                                 \
    do {                                                                                           \
        if (!(condition))                                                                          \
            kx_fail(__VA_ARGS__);                                                                  \
    } while (0)

void *kx_alloc(size_t bytes);
void *kx_zalloc(size_t bytes);
void *kx_grow(void *old, size_t old_bytes, size_t new_bytes);
void *kx_heap(size_t bytes);
char *kx_strdup(const char *text);
char *kx_format(const char *format, ...);

Vec vec_new(int64_t n);
Vec vec_zero(int64_t n);
Vec vec_fill(int64_t n, double value);
Vec vec_copy(Vec x);
Vec vec_take(Vec x, Mask keep);
Vec vec_slice(Vec x, int64_t begin, int64_t end);
IVec ivec_new(int64_t n);
IVec ivec_zero(int64_t n);
Mask mask_new(int64_t n, bool value);
Mask mask_copy(Mask m);
int64_t mask_count(Mask m);

double vec_sum(Vec x);
double vec_mean(Vec x);
double vec_min(Vec x);
double vec_max(Vec x);
double median_of(const double *x, int64_t n);
double vec_median(Vec x);
void sort_doubles(double *x, int64_t n);
void argsort_stable(const double *x, int64_t n, int64_t *order);
void argsort_descending_stable(const double *x, int64_t n, int64_t *order);
int64_t search_left(const double *x, int64_t n, double value);
int64_t search_right(const double *x, int64_t n, double value);
double pymod(double a, double b);
double phase_offset(double time, double period, double epoch);

#endif
