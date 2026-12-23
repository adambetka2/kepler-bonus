#ifndef KX_FOLD_H
#define KX_FOLD_H

#include "grid.h"
#include "kx.h"

typedef struct {
    int64_t n;
    const double *t;
    int64_t rows;
    const double *num;
    const double *den;
} FoldInput;

typedef struct {
    double *mes;
    int32_t *dur;
    int32_t *bin;
} FoldResult;

typedef bool (*FoldBackend)(const FoldInput *input, const SearchGrid *grid, double n_trans,
    double threshold, FoldResult *out);

void fold_set_backend(FoldBackend backend);
FoldResult fold_search(
    const FoldInput *input, const SearchGrid *grid, double n_trans, double threshold);
void fold_search_cpu(const FoldInput *input, const SearchGrid *grid, int64_t first, int64_t last,
    double n_trans, double threshold, FoldResult *out);
bool fold_rows_plain(const FoldInput *input, int32_t lo, int32_t m);
void fold_evaluate(int32_t m, int32_t width, int32_t nb, const double *sums, int32_t lo,
    double n_trans, double threshold, bool plain, double *out_mes, int32_t *out_dur,
    int32_t *out_bin);

#endif
