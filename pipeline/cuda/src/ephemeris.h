#ifndef KX_EPHEMERIS_H
#define KX_EPHEMERIS_H

#include "fold.h"
#include "kx.h"

typedef struct {
    double star, period, mes, t0, tdur;
} Tce;

typedef struct {
    double mes;
    double period;
    double epoch;
    int64_t row;
    int64_t transits;
} Refined;

typedef struct {
    int64_t size;
    int64_t *index;
} TimeTable;

typedef struct {
    Vec period, mes, t0, tdur;
    double t_mid, baseline;
    const FoldInput *series;
    const TimeTable *table;
    const int32_t *nbins, *rows, *bins;
    Vec expected;
    double threshold;
} CleanInput;

TimeTable time_table_new(const double *t, int64_t n);
Mask vetted_clean(const CleanInput *in);
Vec expected_maxima(int64_t count);
Refined refine(const FoldInput *s, const TimeTable *table, const bool *use, double period,
    double step, int n_period, double centre, double texp, int n_epoch, int64_t lo, int64_t hi,
    int64_t min_transits);
Refined strongest_alias(const FoldInput *s, const TimeTable *table, const bool *use,
    const SearchGrid *g, double texp, int64_t min_transits, Refined found);
int64_t carrying_events(const FoldInput *s, const bool *use, const Refined *r, double texp,
    double threshold, int64_t min_transits, double *centres);
double mid_epoch(const double *t, int64_t n, double period, double phase);
double first_epoch(double period, double epoch);
int64_t check_others(
    Tce *tces, int64_t count, Vec time, const FoldInput *s, Vec tdurs, double threshold);

#endif
