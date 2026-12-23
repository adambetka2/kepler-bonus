#include "kx.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

struct Block {
    Block *next;
    size_t size;
    size_t used;
    max_align_t data[];
};

static _Thread_local Scope *current;
static _Thread_local Block *spare_head;
static _Thread_local size_t spare_bytes;

enum { BLOCK_BYTES = 1 << 22 };
static const size_t MAX_BLOCK_BYTES = (size_t)1 << 28;
static const size_t MAX_SPARE_BYTES = (size_t)1 << 27;

Scope *kx_scope(void) { return current; }

void kx_scope_begin(Scope *scope, jmp_buf *fail) {
    memset(scope, 0, sizeof(*scope));
    scope->fail = fail;
    current = scope;
}

static void release_block(Block *block) {
    if (block->size <= MAX_SPARE_BYTES && spare_bytes + block->size <= MAX_SPARE_BYTES) {
        block->next = spare_head;
        spare_head = block;
        spare_bytes += block->size;
        return;
    }
    munmap(block, sizeof(Block) + block->size);
}

void kx_scope_end(Scope *scope) {
    Block *block = scope->arena.head;
    while (block) {
        Block *next = block->next;
        release_block(block);
        block = next;
    }
    scope->arena.head = NULL;
    if (current == scope)
        current = NULL;
}

ArenaMark kx_mark(void) {
    ArenaMark mark = {NULL, NULL, 0, 0};
    if (!current)
        return mark;
    Block *head = current->arena.head;
    mark = (ArenaMark){head, head ? head->next : NULL, head ? head->used : 0, current->arena.total};
    return mark;
}

static Block *release_until(Block *block, const Block *stop) {
    while (block && block != stop) {
        Block *next = block->next;
        release_block(block);
        block = next;
    }
    return block;
}

void kx_release(ArenaMark mark) {
    if (!current)
        return;
    Arena *arena = &current->arena;
    arena->head = release_until(arena->head, mark.head);
    if (arena->head) {
        arena->head->next = release_until(arena->head->next, mark.next);
        arena->head->used = mark.used;
    }
    arena->total = mark.total;
}

static void report(const char *format, va_list args) {
    if (!current) {
        vfprintf(stderr, format, args);
        fputc('\n', stderr);
        exit(1);
    }
    vsnprintf(current->message, sizeof(current->message), format, args);
}

_Noreturn void kx_fail(const char *format, ...) {
    va_list args;
    va_start(args, format);
    report(format, args);
    va_end(args);
    longjmp(*current->fail, 1);
}

void *kx_heap(size_t bytes) {
    void *memory = malloc(bytes ? bytes : 1);
    if (!memory) {
        fprintf(stderr, "out of memory\n");
        exit(1);
    }
    return memory;
}

static Block *reuse_spare(size_t size) {
    Block **best_link = NULL;
    for (Block **link = &spare_head; *link; link = &(*link)->next) {
        if ((*link)->size < size)
            continue;
        if (!best_link || (*link)->size < (*best_link)->size)
            best_link = link;
    }
    if (!best_link)
        return NULL;
    Block *block = *best_link;
    *best_link = block->next;
    spare_bytes -= block->size;
    block->next = NULL;
    block->used = 0;
    return block;
}

static Block *new_block(size_t size) {
    Block *reused = reuse_spare(size);
    if (reused)
        return reused;
    void *memory =
        mmap(NULL, sizeof(Block) + size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (memory == MAP_FAILED) {
        fprintf(stderr, "out of memory\n");
        exit(1);
    }
    Block *block = memory;
    block->next = NULL;
    block->size = size;
    block->used = 0;
    return block;
}

static Block *grow_arena(Arena *arena, size_t aligned) {
    size_t step = arena->total < BLOCK_BYTES ? BLOCK_BYTES : arena->total;
    step = step < MAX_BLOCK_BYTES ? step : MAX_BLOCK_BYTES;
    Block *fresh = new_block(aligned > step ? aligned : step);
    Block *head = arena->head;
    if (head && aligned > step) {
        fresh->next = head->next;
        head->next = fresh;
        return fresh;
    }
    fresh->next = head;
    arena->head = fresh;
    return fresh;
}

void *kx_alloc(size_t bytes) {
    if (!current)
        return kx_heap(bytes);
    size_t aligned = (bytes + sizeof(max_align_t) - 1) / sizeof(max_align_t) * sizeof(max_align_t);
    Arena *arena = &current->arena;
    Block *block = arena->head;
    if (!block || block->size - block->used < aligned)
        block = grow_arena(arena, aligned);
    void *memory = (char *)block->data + block->used;
    block->used += aligned;
    arena->total += aligned;
    return memory;
}

void *kx_zalloc(size_t bytes) {
    void *memory = kx_alloc(bytes);
    memset(memory, 0, bytes);
    return memory;
}

void *kx_grow(void *old, size_t old_bytes, size_t new_bytes) {
    void *memory = kx_alloc(new_bytes);
    if (old && old_bytes)
        memcpy(memory, old, old_bytes < new_bytes ? old_bytes : new_bytes);
    return memory;
}

char *kx_strdup(const char *text) {
    size_t n = strlen(text) + 1;
    char *copy = kx_alloc(n);
    memcpy(copy, text, n);
    return copy;
}

char *kx_format(const char *format, ...) {
    va_list args;
    va_start(args, format);
    va_list again;
    va_copy(again, args);
    int n = vsnprintf(NULL, 0, format, args);
    va_end(args);
    char *text = kx_alloc((size_t)n + 1);
    vsnprintf(text, (size_t)n + 1, format, again);
    va_end(again);
    return text;
}

Vec vec_new(int64_t n) { return (Vec){kx_alloc(sizeof(double) * (size_t)(n > 0 ? n : 1)), n}; }

Vec vec_zero(int64_t n) { return (Vec){kx_zalloc(sizeof(double) * (size_t)(n > 0 ? n : 1)), n}; }

Vec vec_fill(int64_t n, double value) {
    Vec x = vec_new(n);
    for (int64_t i = 0; i < n; i++)
        x.v[i] = value;
    return x;
}

Vec vec_copy(Vec x) {
    Vec y = vec_new(x.n);
    if (x.n)
        memcpy(y.v, x.v, sizeof(double) * (size_t)x.n);
    return y;
}

Vec vec_take(Vec x, Mask keep) {
    Vec y = vec_new(mask_count(keep));
    int64_t k = 0;
    for (int64_t i = 0; i < x.n; i++)
        if (keep.v[i])
            y.v[k++] = x.v[i];
    return y;
}

Vec vec_slice(Vec x, int64_t begin, int64_t end) { return (Vec){x.v + begin, end - begin}; }

IVec ivec_new(int64_t n) { return (IVec){kx_alloc(sizeof(int64_t) * (size_t)(n > 0 ? n : 1)), n}; }

IVec ivec_zero(int64_t n) {
    return (IVec){kx_zalloc(sizeof(int64_t) * (size_t)(n > 0 ? n : 1)), n};
}

Mask mask_new(int64_t n, bool value) {
    Mask m = {kx_alloc((size_t)(n > 0 ? n : 1)), n};
    memset(m.v, value, (size_t)(n > 0 ? n : 1));
    return m;
}

Mask mask_copy(Mask m) {
    Mask c = {kx_alloc((size_t)(m.n > 0 ? m.n : 1)), m.n};
    if (m.n)
        memcpy(c.v, m.v, (size_t)m.n);
    return c;
}

int64_t mask_count(Mask m) {
    int64_t count = 0;
    for (int64_t i = 0; i < m.n; i++)
        count += m.v[i];
    return count;
}

static double pairwise(const double *a, int64_t n) {
    if (n < 8) {
        double sum = 0.0;
        for (int64_t i = 0; i < n; i++)
            sum += a[i];
        return sum;
    }
    if (n <= 128) {
        double r[8];
        for (int j = 0; j < 8; j++)
            r[j] = a[j];
        int64_t i = 8;
        for (; i < n - (n % 8); i += 8)
            for (int j = 0; j < 8; j++)
                r[j] += a[i + j];
        double sum = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++)
            sum += a[i];
        return sum;
    }
    int64_t half = n / 2;
    half -= half % 8;
    return pairwise(a, half) + pairwise(a + half, n - half);
}

double vec_sum(Vec x) {
    double sum = 0.0;
    for (int64_t start = 0; start < x.n; start += 8192) {
        int64_t count = x.n - start < 8192 ? x.n - start : 8192;
        sum += pairwise(x.v + start, count);
    }
    return sum;
}

double vec_mean(Vec x) { return vec_sum(x) / (double)x.n; }

double vec_min(Vec x) {
    double best = x.v[0];
    for (int64_t i = 1; i < x.n; i++)
        if (x.v[i] < best || isnan(x.v[i]))
            best = x.v[i];
    return best;
}

double vec_max(Vec x) {
    double best = x.v[0];
    for (int64_t i = 1; i < x.n; i++)
        if (x.v[i] > best || isnan(x.v[i]))
            best = x.v[i];
    return best;
}

enum { RADIX_BITS = 8, RADIX = 1 << RADIX_BITS, INSERT_CUTOFF = 48 };

typedef struct {
    uint64_t *key;
    int64_t *index;
} Keyed;

typedef struct {
    size_t cap;
    uint64_t *k0;
    uint64_t *k1;
    int64_t *idx;
    size_t med_cap;
    double *med;
} SortScratch;

static _Thread_local SortScratch sort_scratch;

static void ensure_sort_scratch(size_t need) {
    if (sort_scratch.cap >= need)
        return;
    size_t cap = sort_scratch.cap ? sort_scratch.cap : 1024;
    while (cap < need)
        cap *= 2;
    free(sort_scratch.k0);
    free(sort_scratch.k1);
    free(sort_scratch.idx);
    sort_scratch.k0 = kx_heap(sizeof(uint64_t) * cap);
    sort_scratch.k1 = kx_heap(sizeof(uint64_t) * cap);
    sort_scratch.idx = kx_heap(sizeof(int64_t) * cap);
    sort_scratch.cap = cap;
}

static double *ensure_med_scratch(size_t need) {
    if (sort_scratch.med_cap < need) {
        size_t cap = sort_scratch.med_cap ? sort_scratch.med_cap : 1024;
        while (cap < need)
            cap *= 2;
        free(sort_scratch.med);
        sort_scratch.med = kx_heap(sizeof(double) * cap);
        sort_scratch.med_cap = cap;
    }
    return sort_scratch.med;
}

static inline uint64_t ascending_key(double v) {
    if (isnan(v))
        return UINT64_MAX;
    double canonical = v == 0.0 ? 0.0 : v;
    uint64_t bits;
    memcpy(&bits, &canonical, sizeof(bits));
    return bits >> 63 ? ~bits : bits | (UINT64_C(1) << 63);
}

static void insert_argsort(const double *x, int64_t n, int64_t *order, bool descending) {
    uint64_t keys[INSERT_CUTOFF];
    for (int64_t i = 0; i < n; i++) {
        uint64_t k = ascending_key(x[i]);
        if (descending)
            k = ~k;
        int64_t j = i;
        while (j > 0 && keys[j - 1] > k) {
            keys[j] = keys[j - 1];
            order[j] = order[j - 1];
            j--;
        }
        keys[j] = k;
        order[j] = i;
    }
}

static void scatter_pass(const Keyed *from, Keyed *to, int64_t n, int shift, int64_t *start) {
    const uint64_t *restrict fk = from->key;
    const int64_t *restrict fi = from->index;
    uint64_t *restrict tk = to->key;
    int64_t *restrict ti = to->index;
    for (int64_t i = 0; i < n; i++) {
        uint64_t k = fk[i];
        int64_t at = start[(k >> shift) & (RADIX - 1)]++;
        tk[at] = k;
        ti[at] = fi[i];
    }
}

static void radix_argsort(const double *x, int64_t n, int64_t *order, bool descending) {
    if (n <= 1) {
        if (n == 1)
            order[0] = 0;
        return;
    }
    if (n <= INSERT_CUTOFF) {
        insert_argsort(x, n, order, descending);
        return;
    }
    ensure_sort_scratch((size_t)n);
    Keyed a = {sort_scratch.k0, order};
    Keyed b = {sort_scratch.k1, sort_scratch.idx};
    int64_t counts[8][RADIX];
    memset(counts, 0, sizeof(counts));
    for (int64_t i = 0; i < n; i++) {
        uint64_t key = ascending_key(x[i]);
        if (descending)
            key = ~key;
        a.key[i] = key;
        a.index[i] = i;
        counts[0][key & 255]++;
        counts[1][(key >> 8) & 255]++;
        counts[2][(key >> 16) & 255]++;
        counts[3][(key >> 24) & 255]++;
        counts[4][(key >> 32) & 255]++;
        counts[5][(key >> 40) & 255]++;
        counts[6][(key >> 48) & 255]++;
        counts[7][(key >> 56) & 255]++;
    }
    Keyed *from = &a, *to = &b;
    for (int p = 0; p < 8; p++) {
        int64_t start[RADIX];
        int64_t sum = 0;
        bool trivial = false;
        for (int c = 0; c < RADIX; c++) {
            if (counts[p][c] == n) {
                trivial = true;
                break;
            }
            start[c] = sum;
            sum += counts[p][c];
        }
        if (trivial)
            continue;
        scatter_pass(from, to, n, p * RADIX_BITS, start);
        Keyed *swap = from;
        from = to;
        to = swap;
    }
    if (from->index != order)
        memcpy(order, from->index, sizeof(int64_t) * (size_t)n);
}

void argsort_stable(const double *x, int64_t n, int64_t *order) {
    radix_argsort(x, n, order, false);
}

void argsort_descending_stable(const double *x, int64_t n, int64_t *order) {
    radix_argsort(x, n, order, true);
}

static void insert_doubles(double *x, int64_t lo, int64_t hi) {
    for (int64_t i = lo + 1; i <= hi; i++) {
        double v = x[i];
        int64_t j = i;
        while (j > lo && x[j - 1] > v) {
            x[j] = x[j - 1];
            j--;
        }
        x[j] = v;
    }
}

static int64_t partition_doubles(double *x, int64_t lo, int64_t hi) {
    int64_t mid = lo + ((hi - lo) >> 1);
    if (x[mid] < x[lo]) {
        double t = x[mid];
        x[mid] = x[lo];
        x[lo] = t;
    }
    if (x[hi] < x[lo]) {
        double t = x[hi];
        x[hi] = x[lo];
        x[lo] = t;
    }
    if (x[hi] < x[mid]) {
        double t = x[hi];
        x[hi] = x[mid];
        x[mid] = t;
    }
    double pivot = x[mid];
    int64_t i = lo, j = hi;
    for (;;) {
        while (x[i] < pivot)
            i++;
        while (x[j] > pivot)
            j--;
        if (i >= j)
            return j;
        double t = x[i];
        x[i++] = x[j];
        x[j--] = t;
    }
}

void sort_doubles(double *x, int64_t n) {
    if (n <= 1)
        return;
    int64_t end = n;
    for (int64_t i = 0; i < end;) {
        if (isnan(x[i])) {
            double t = x[i];
            x[i] = x[--end];
            x[end] = t;
        } else {
            i++;
        }
    }
    if (end <= 1)
        return;
    int64_t stack_lo[64], stack_hi[64];
    int top = 0;
    stack_lo[top] = 0;
    stack_hi[top++] = end - 1;
    while (top > 0) {
        top--;
        int64_t lo = stack_lo[top], hi = stack_hi[top];
        while (hi - lo > 24) {
            int64_t j = partition_doubles(x, lo, hi);
            if (j - lo < hi - j) {
                stack_lo[top] = j + 1;
                stack_hi[top++] = hi;
                hi = j;
            } else {
                stack_lo[top] = lo;
                stack_hi[top++] = j;
                lo = j + 1;
            }
        }
        if (hi > lo)
            insert_doubles(x, lo, hi);
    }
}

static void swap_doubles(double *a, double *b) {
    double t = *a;
    *a = *b;
    *b = t;
}

static double middle_pivot(double *x, int64_t lo, int64_t hi) {
    int64_t mid = lo + (hi - lo) / 2;
    if (x[mid] < x[lo])
        swap_doubles(&x[mid], &x[lo]);
    if (x[hi] < x[lo])
        swap_doubles(&x[hi], &x[lo]);
    if (x[hi] < x[mid])
        swap_doubles(&x[hi], &x[mid]);
    return x[mid];
}

static double select_kth(double *x, int64_t n, int64_t k) {
    int64_t lo = 0, hi = n - 1;
    while (hi > lo) {
        double pivot = middle_pivot(x, lo, hi);
        int64_t i = lo, j = hi;
        while (i <= j) {
            while (x[i] < pivot)
                i++;
            while (x[j] > pivot)
                j--;
            if (i <= j)
                swap_doubles(&x[i++], &x[j--]);
        }
        if (k <= j)
            hi = j;
        else if (k >= i)
            lo = i;
        else
            return x[k];
    }
    return x[k];
}

static double largest_below(const double *x, int64_t k) {
    double best = x[0];
    for (int64_t i = 1; i < k; i++)
        if (x[i] > best)
            best = x[i];
    return best;
}

static bool any_nan(const double *x, int64_t n) {
    for (int64_t i = 0; i < n; i++)
        if (isnan(x[i]))
            return true;
    return false;
}

double median_of(const double *x, int64_t n) {
    if (n <= 0 || any_nan(x, n))
        return NAN;
    double *copy = ensure_med_scratch((size_t)n);
    memcpy(copy, x, sizeof(double) * (size_t)n);
    double upper = select_kth(copy, n, n / 2);
    return n % 2 ? upper : (largest_below(copy, n / 2) + upper) / 2.0;
}

double vec_median(Vec x) { return median_of(x.v, x.n); }

int64_t search_left(const double *x, int64_t n, double value) {
    int64_t lo = 0, hi = n;
    while (lo < hi) {
        int64_t mid = lo + (hi - lo) / 2;
        if (x[mid] < value)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

int64_t search_right(const double *x, int64_t n, double value) {
    int64_t lo = 0, hi = n;
    while (lo < hi) {
        int64_t mid = lo + (hi - lo) / 2;
        if (x[mid] <= value)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

double pymod(double a, double b) {
    double mod = fmod(a, b);
    if (mod != 0.0) {
        if ((b < 0.0) != (mod < 0.0))
            mod += b;
    } else {
        mod = copysign(0.0, b);
    }
    return mod;
}

double phase_offset(double time, double period, double epoch) {
    return pymod(time - epoch + period / 2.0, period) - period / 2.0;
}
