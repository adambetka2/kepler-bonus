#include "kmath.h"
#include "npz.h"
#include "transits.h"
#include "vet.h"

#include <math.h>

/* The transit gate's metrics (vetter/single_transits.py): the search's transits without those on
   glitch days, their MES, and what of it is left. */

static const double BAD_SHARE = 0.25;

static void read_ranges(const Json *ranges, bool *bad, int64_t count) {
    for (int64_t i = 0; i < ranges->count; i++) {
        const Json *range = json_at(ranges, i);
        int64_t first = (int64_t)json_at(range, 0)->number,
                last = (int64_t)json_at(range, 1)->number;
        kx_require(first >= 0 && last < count, "A glitch day lies outside the mission");
        for (int64_t b = first; b <= last; b++)
            bad[b] = true;
    }
}

static GlitchLane read_lane(const Json *record, const char *lane, int64_t count) {
    GlitchLane out = {
        kx_zalloc(sizeof(bool) * (size_t)count), kx_alloc(sizeof(double) * (size_t)count)};
    read_ranges(json_get(json_get(record, "bad"), lane), out.bad, count);
    const Json *excess = json_get(json_get(record, "excess"), lane);
    kx_require(excess->count == count, "glitch days: %s has another length", lane);
    for (int64_t b = 0; b < count; b++)
        out.excess[b] = json_at(excess, b)->number;
    return out;
}

GlitchDays glitch_days_load(const char *path) {
    size_t length = 0;
    char *text = (char *)read_file(path, &length);
    const Json *record = json_parse(text, length);
    GlitchDays days = {json_number(record, "first_bkjd"), json_number(record, "bin_days"),
        (int64_t)json_number(record, "count"), {NULL, NULL}, {NULL, NULL}};
    days.psf_flat = read_lane(record, "psf_flat", days.count);
    days.sap_flat = read_lane(record, "sap_flat", days.count);
    return days;
}

static int64_t bin_of(const GlitchDays *days, double t) {
    double b = floor((t - days->first) / days->width);
    return (int64_t)fmin(fmax(b, 0.0), (double)(days->count - 1));
}

/* Whether a transit is dropped, and the largest excess of detections in its bins. */
static bool on_glitch(
    const GlitchDays *days, const GlitchLane *lane, double centre, double tdur, double *excess) {
    int64_t first = bin_of(days, centre - tdur / 2), last = bin_of(days, centre + tdur / 2),
            hit = 0;
    *excess = 0.0;
    for (int64_t b = first; b <= last; b++) {
        hit += lane->bad[b];
        *excess = fmax(*excess, lane->excess[b]);
    }
    return (double)hit / (double)(last - first + 1) >= BAD_SHARE;
}

typedef struct {
    Vec num, den, chases;
    double power, exposed;
    int64_t covered, brighter, strongest;
    double top;
} Left;

static Left without_glitches(const Vetter *v, const Transits *x, double tdur) {
    const GlitchLane *lane = v->view == VIEW_SAP_FLAT ? &v->days->sap_flat : &v->days->psf_flat;
    Left out = {vec_new(x->n), vec_new(x->n), vec_new(x->n), 0.0, 0.0, 0, 0, -1, -INFINITY};
    Vec power = vec_new(x->n), exposed = vec_new(x->n);
    int64_t m = 0;
    for (int64_t i = 0; i < x->n; i++) {
        double excess = 0.0, ses = x->num[i] / sqrt(x->den[i]), p = fmax(ses, 0.0);
        bool dropped = on_glitch(v->days, lane, x->centre[i], tdur, &excess);
        power.v[i] = p * p;
        exposed.v[i] = p * p * excess;
        if (dropped)
            continue;
        out.num.v[m] = x->num[i];
        out.den.v[m] = x->den[i];
        out.chases.v[m] = x->chases[i];
        out.covered += x->coverage[i] >= 0.5;
        out.brighter += ses < 0;
        if (ses > out.top) {
            out.top = ses;
            out.strongest = m;
        }
        m++;
    }
    out.num.n = out.den.n = out.chases.n = m;
    out.power = vec_sum(power);
    out.exposed = vec_sum(exposed);
    return out;
}

static void left_metrics(const Transits *x, const Left *left, Metrics *out) {
    int64_t m = left->num.n;
    double top = vec_sum(left->num), bottom = vec_sum(left->den), mes = top / sqrt(bottom);
    double whole = vec_sum((Vec){x->num, x->n}) / sqrt(vec_sum((Vec){x->den, x->n}));
    double ratio = NAN;
    if (m > 1) {
        double rest = top - left->num.v[left->strongest],
               den = bottom - left->den.v[left->strongest];
        ratio = rest / sqrt(den) / (mes * sqrt(den / bottom));
    }
    metric_number(out, "transits_mes", mes);
    metric_number(out, "transits_share_left", mes / whole);
    metric_number(out, "transits_rest_ratio", ratio);
    metric_number(out, "transits_brightening", (double)left->brighter / (double)m);
    metric_number(out, "transits_chases", vec_sum(left->chases) / (double)m);
    metric_number(out, "transits_glitch_excess", left->exposed / fmax(left->power, 1e-9));
}

void single_transits(const Vetter *v, int64_t index, const bool *previous, Metrics *out) {
    WhitenContext context = {v->exposure, {v->u[0], v->u[1], v->u[2], v->u[3]}, vec_new(1), NULL,
        NULL, NULL, v->whiten, NULL};
    Transits x = transits_measure(&context, v->time, v->flux, previous, &v->tces[index]);
    Left left = without_glitches(v, &x, v->tces[index].tdur);
    metric_number(out, "transits_search_mes", v->tces[index].mes);
    metric_integer(out, "transits", x.n);
    metric_integer(out, "transits_good", left.num.n ? left.covered : 0);
    if (left.num.n) {
        left_metrics(&x, &left, out);
        return;
    }
    static const char *const NAMES[] = {"transits_mes", "transits_share_left",
        "transits_rest_ratio", "transits_brightening", "transits_chases", "transits_glitch_excess"};
    for (size_t k = 0; k < sizeof(NAMES) / sizeof(NAMES[0]); k++)
        metric_number(out, NAMES[k], NAN);
}
