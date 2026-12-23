#ifndef KX_TRANSITS_H
#define KX_TRANSITS_H

#include "ephemeris.h"
#include "json.h"
#include "prepare.h"
#include "whiten.h"

/* Every transit of a signal as the search measured it: the whitened numerator and denominator at
   the cadence nearest its centre, so that sum(num) / sqrt(sum(den)) is the search's MES. */
typedef struct {
    int64_t n;
    double *centre;
    double *num;
    double *den;
    double *coverage; /* cadences within one duration of the centre, over those expected */
    double *rival;    /* largest |SES| beyond 1.5 durations, within a tenth of the period */
    double *chases;   /* distance to the nearest |SES| of 0.6 of the transit's, over that span */
} Transits;

/* `keep` marks the cadences the search still used: earlier signals' transits masked. */
Transits transits_measure(
    WhitenContext *context, Vec time, Vec flux, const bool *keep, const Tce *clock);
/* A row's "transits" signals ([{"signal_id", "period", "t0", "tdur", "earlier": [[P, t0, T]]}]). */
void transits_emit(JsonOut *out, const Lightcurve *lc, const Json *signals);

#endif
