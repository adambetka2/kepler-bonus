#ifndef KX_SCREEN_H
#define KX_SCREEN_H

#include "fold.h"
#include "gpu.h"

bool screen_search(const FoldInput *input, const SearchGrid *grid, double n_trans, double threshold,
    FoldResult *out);

#endif
