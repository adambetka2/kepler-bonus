#ifndef KX_WINDOW_H
#define KX_WINDOW_H

#include "transit.h"

typedef struct {
    int64_t n;
    int factor;
    double *ts;
    double spread;
    int64_t *order;
    double *sorted;
    double start;
    double width;
    int64_t *bucket;
    int64_t crowd;
    LdCache *cache;
    int64_t *runs;
    double *ds;
    double *flux;
} TransitWindow;

TransitWindow transit_window(const double *t, int64_t n, double exposure, int factor);
void transit_window_curve(TransitWindow *w, const TransitParams *params, double *lc);
int64_t transit_window_sparse(TransitWindow *w, const TransitParams *params, double *lc);

#endif
