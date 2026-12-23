#ifndef KX_DETECT_H
#define KX_DETECT_H

#include "ephemeris.h"
#include "prepare.h"
#include "whiten.h"

typedef struct {
    double period_min;
    double period_max;
    double min_transits;
    double mes_threshold;
    int max_passes;
} DetectConfig;

typedef struct {
    Vec time;
    Vec flux;
    Vec error;
    Vec tdurs;
    int64_t period_trials;
    const char *unsearchable;
    int64_t count;
    Tce *candidates;
    int64_t searched_count;
    Tce *searched;
    bool *is_candidate;
    Mask final_mask;
    double u[4];
    const WhitenContext *whiten;
} Detection;

Detection detect(const Lightcurve *lc, const DetectConfig *config);

#endif
