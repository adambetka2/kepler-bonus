#ifndef KX_GRID_H
#define KX_GRID_H

#include "kx.h"

typedef struct {
    int64_t count;
    double *period;
    int32_t *nbins;
    int32_t *lo;
    int32_t *hi;
} SearchGrid;

double floor_divide(double a, double b);
Vec template_bank(Vec time, double exposure, double density, double min_transits);
Vec period_sampling(Vec time, double density, double min_transits, double low, double high);
SearchGrid search_grid(Vec periods, Vec tdurs, double exposure, double density);
void active_rows(const SearchGrid *grid, int64_t durations, bool *active);

#endif
