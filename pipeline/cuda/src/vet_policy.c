#include "kmath.h"
#include "vet.h"

#include <math.h>

static const double FLOOR = 0.01;
static const double CEILING = 10.0;
typedef enum {
    DEPTH_SCATTER,
    CHANNEL_SCATTER,
    SECONDARY_RATIO,
    NEGATIVE_RATIO,
    MODEL_MISFIT,
    LOG_PERIOD,
    NOISE_MAD,
    MAX_MES,
    CROSS_RATIO,
    FEATURE_COUNT
} Feature;

/* A score uses its first `used` features (vetter.policy's weights). */
typedef struct {
    const char *lane;
    double intercept;
    double weights[FEATURE_COUNT];
    int used;
    double cut;
    const char *cut_text;
} Score;

static const Score PSF_FLAT = {"psf_flat", 2.0026,
    {-0.5990, -0.5070, -4.4821, -0.9225, -0.4311, -1.2773, -5.7609, 0.0000, 0.0000}, CROSS_RATIO,
    -2.1603, "< -2.1603"};
static const Score SAP_FLAT = {"sap_flat", 2.2684,
    {-0.6261, -0.6846, -4.4423, -1.5441, 0.1455, -1.2342, -5.1976, 0.0000, 0.0000}, CROSS_RATIO,
    -2.6568, "< -2.6568"};
static const Score SAP_WITH_PSF_FLAT = {"sap_flat_with_psf_flat", 3.5076,
    {-0.4504, -0.4691, -3.6148, -1.3446, -0.1230, -1.5312, -5.4148, 0.0000, 3.3188}, FEATURE_COUNT,
    -2.7703, "< -2.7703"};

typedef struct {
    double value[FEATURE_COUNT];
    bool known[FEATURE_COUNT];
} Features;

static const char *const REASON_SCORE = "The vetting score is below its cut";
static const char *const REASON_SECONDARY =
    "A unique secondary eclipse deeper than a planet's occultation";
static const char *const REASON_ODD_EVEN = "Odd and even transits differ in depth";
static const char *const REASON_ELLIPSOIDAL = "Ellipsoidal variation of a stellar companion";
static const char *const REASON_PRIMARY =
    "A primary eclipse deeper or more grazing than a planet's usually is";

static const char *const REASON_TRANSITS = "Fewer than two transits outside the glitch days";
static const char *const REASON_TRANSIT_SCORE = "Its transits look like glitches or noise";
static const char *const REASON_SHAPE = "An eclipse too deep and V-shaped for a planet";

/* The transit gate's scores (vetter.policy.TRANSIT_SCORES): the intercept, then the weights of
   glitch excess, log MES, share left, log transits, rest ratio, brightening, Chases, log noise. */
enum { TRANSIT_FEATURES = 8 };
typedef struct {
    double few[TRANSIT_FEATURES + 1];
    double many[TRANSIT_FEATURES + 1];
    double cut;
    const char *cut_text;
} TransitScore;

static const TransitScore TRANSITS_PSF_FLAT = {
    {-13.3484, -0.7486, 2.5915, 0.0000, 5.3638, 7.0047, -14.2453, 4.2182, -5.7325},
    {-10.9451, -0.4950, 0.0000, 4.3320, 2.5567, 6.9854, -8.5198, 0.0000, -7.3098}, -0.7302,
    "< -0.7302"};
static const TransitScore TRANSITS_SAP_FLAT = {
    {-8.4156, -1.5972, 0.0000, 0.0000, 6.5814, 2.9839, -17.5244, 4.7579, -9.4267},
    {-15.0394, -0.4774, 0.3069, 1.8060, 2.5272, 13.0837, -7.3059, 0.0000, -7.5498}, -1.1362,
    "< -1.1362"};

static bool number(const Metrics *m, const char *name, double *out) {
    const Metric *metric = metric_find(m, name);
    if (!metric || (metric->kind != METRIC_NUMBER && metric->kind != METRIC_INTEGER) ||
        !isfinite(metric->value))
        return false;
    *out = metric->value;
    return true;
}

static bool flag(const Metrics *m, const char *name) {
    const Metric *metric = metric_find(m, name);
    return metric && metric->kind != METRIC_NULL && metric->value != 0.0;
}

static double count_or_zero(const Metrics *m, const char *name) {
    double value = 0.0;
    return number(m, name, &value) ? value : 0.0;
}

static void set(Features *f, Feature k, double value) {
    f->value[k] = value;
    f->known[k] = true;
}

static double clipped_log(double value) { return km_log10(fmin(value, CEILING) + FLOOR); }

static void scatter(Features *f, Feature k, const Metrics *m, const char *stat_name,
    const char *red_name, double dof) {
    double stat = 0.0, red = 0.0;
    if (!number(m, stat_name, &stat) || !number(m, red_name, &red) || dof == 0.0 || red <= 0.0 ||
        dof < 1.0)
        return;
    double z = stat * sqrt(red);
    set(f, k, z <= 0.0 ? clipped_log(CEILING) : clipped_log(sqrt(fmax(red - 1.0, 0.0) * dof) / z));
}

static void ratios(Features *f, const Metrics *m, double primary) {
    double sec = 0.0, neg = 0.0, misfit = 0.0, max_mes = 0.0;
    if (number(m, "max_sec_mes", &sec))
        set(f, SECONDARY_RATIO, sec / primary);
    if (number(m, "min_sec_mes", &neg))
        set(f, NEGATIVE_RATIO, -neg / primary);
    if (number(m, "global_tran_red_chi2", &misfit))
        set(f, MODEL_MISFIT, clipped_log(sqrt(fmax(misfit - 1.0, 0.0)) / primary));
    max_mes = fmax(primary, 1.0);
    set(f, MAX_MES, km_log10(max_mes));
}

/* The other lane's MES over the MES expected at its events, log10 of it clipped to [0.05, 3]. */
static void cross_ratio(Features *f, const Metrics *m, double primary) {
    double cross = 0.0, seen = 0.0, transits = 0.0;
    if (!number(m, "cross_lane_mes", &cross) || !number(m, "cross_lane_events", &seen) ||
        seen == 0.0 || !(primary > 0.0))
        return;
    if (!number(m, "num_transits", &transits) || transits == 0.0)
        transits = 1.0;
    double expected = primary * sqrt(seen / fmax(transits, 1.0));
    set(f, CROSS_RATIO, km_log10(fmin(fmax(cross / expected, 0.05), 3.0)));
}

static Features features(const Metrics *m) {
    Features f = {{0}, {false}};
    double cadences = 0.0, period = 0.0, noise = 0.0, primary = 0.0;
    bool have_cadences = number(m, "temporal_chi2_cadences", &cadences) && cadences != 0.0;
    if (have_cadences) {
        scatter(&f, DEPTH_SCATTER, m, "temporal_chi2_stat", "temporal_red_chi2", cadences - 1.0);
        scatter(&f, CHANNEL_SCATTER, m, "channel_chi2_stat", "channel_red_chi2", cadences);
    }
    if (number(m, "max_mes", &primary) && primary > 0.0) {
        ratios(&f, m, primary);
        cross_ratio(&f, m, primary);
    }
    if (number(m, "period", &period) && period > 0.0)
        set(&f, LOG_PERIOD, km_log10(period));
    if (number(m, "mad_sec_mes", &noise) && noise > 0.0)
        set(&f, NOISE_MAD, km_log10(noise));
    return f;
}

static bool score(const Features *f, const Score *s, double *total) {
    *total = s->intercept;
    for (int k = 0; k < s->used; k++) {
        if (!f->known[k])
            return false;
        *total += s->weights[k] * f->value[k];
    }
    return true;
}

static void add_rule(
    Rules *rules, const char *feature, double value, const char *cut, const char *reason) {
    if (!rules || rules->count >= 16)
        return;
    rules->items[rules->count++] = (Rule){feature, value, cut, reason};
}

static bool at_least(const Metrics *m, const char *name, double cut) {
    double value = 0.0;
    return number(m, name, &value) && value >= cut;
}

static bool secondary_unique(const Metrics *m, double sec, double noise, double rival) {
    return sec / noise >= 5.0 && (sec - rival) / noise >= 2.0 &&
        !flag(m, "binary_secondary_is_half_period") &&
        !flag(m, "binary_secondary_is_own_transit") &&
        at_least(m, "binary_secondary_event_sigma", 3.0) &&
        at_least(m, "binary_secondary_halves_sigma", 2.0);
}

static bool secondary_piece(const Metrics *m, Rules *pieces) {
    double sec = 0.0, noise = 0.0, next = 0.0, bright = 0.0, albedo = 0.0;
    if (!number(m, "binary_secondary_mes", &sec) || !number(m, "binary_secondary_noise", &noise) ||
        !number(m, "binary_occultation_albedo", &albedo) ||
        !number(m, "binary_next_dip_mes", &next) || !number(m, "binary_brightening_mes", &bright))
        return false;
    noise = fmax(noise, 1.0);
    if (!secondary_unique(m, sec, noise, fmax(next, bright)) || !(albedo > 1.0))
        return false;
    add_rule(pieces, "binary_occultation_albedo", albedo, "> 1.0", REASON_SECONDARY);
    return true;
}

static bool odd_even_piece(const Metrics *m, Rules *pieces, bool *decisive) {
    double sigma = 0.0;
    double transits =
        fmin(count_or_zero(m, "binary_odd_transits"), count_or_zero(m, "binary_even_transits"));
    *decisive = false;
    if (!number(m, "binary_odd_even_sigma", &sigma) || transits < 3.0)
        return false;
    sigma = km_normal_isf(km_student_sf(fabs(sigma), transits - 1.0));
    *decisive = sigma >= 5.0;
    if (sigma < (*decisive ? 5.0 : 3.0))
        return false;
    add_rule(
        pieces, "binary_odd_even_sigma", sigma, *decisive ? ">= 5.0" : ">= 3.0", REASON_ODD_EVEN);
    return true;
}

static bool ellipsoidal_piece(const Metrics *m, Rules *pieces) {
    double ratio = 0.0, strength = 0.0;
    if (!number(m, "binary_ellipsoidal_mass_ratio", &ratio) ||
        !number(m, "binary_ellipsoidal_sigma", &strength) ||
        !flag(m, "binary_ellipsoidal_halves_agree") || strength < 7.0 || !(ratio > 0.05))
        return false;
    add_rule(pieces, "binary_ellipsoidal_mass_ratio", ratio, "> 0.05", REASON_ELLIPSOIDAL);
    return true;
}

static bool primary_piece(const Metrics *m, Rules *pieces) {
    double depth = 0.0, impact = 0.0;
    if (!number(m, "depth_ppt", &depth))
        return false;
    bool grazing = number(m, "b", &impact) && impact >= 0.8;
    if (!(depth >= 30.0 || (grazing && depth >= 10.0)))
        return false;
    add_rule(pieces, "depth_ppt", depth, ">= 30.0, or >= 10.0 at b >= 0.8", REASON_PRIMARY);
    return true;
}

static bool binary_pieces(const Metrics *m, bool secondary_alone, Rules *pieces) {
    bool decisive = false;
    Rules odd = {0, {{0}}};
    bool odd_even = odd_even_piece(m, &odd, &decisive);
    bool secondary = secondary_piece(m, pieces);
    if (odd_even)
        add_rule(pieces, odd.items[0].feature, odd.items[0].value, odd.items[0].cut,
            odd.items[0].reason);
    bool ellipsoidal = ellipsoidal_piece(m, pieces);
    bool primary = primary_piece(m, pieces);
    int measured = (int)secondary + (int)odd_even + (int)ellipsoidal;
    return decisive || measured >= 2 || (primary && (secondary || ellipsoidal)) ||
        (secondary && secondary_alone);
}

static double clamp(double x, double low, double high) { return fmin(fmax(x, low), high); }

/* vetter.policy.transit_features; false where the transits were not measured. */
static bool transit_features(const Metrics *m, double x[TRANSIT_FEATURES]) {
    double mes = 0.0, noise = 0.0, rest = -0.5;
    if (!number(m, "transits_mes", &mes) || !number(m, "mad_sec_mes", &noise))
        return false;
    if (!number(m, "transits_rest_ratio", &rest))
        rest = -0.5;
    x[0] = count_or_zero(m, "transits_glitch_excess");
    x[1] = km_log10(clamp(mes, 1.0, 50.0));
    x[2] = clamp(count_or_zero(m, "transits_share_left"), 0.0, 1.2);
    x[3] = km_log10(clamp(count_or_zero(m, "transits_good"), 0.5, 60.0));
    x[4] = clamp(rest, -0.5, 1.3);
    x[5] = count_or_zero(m, "transits_brightening");
    x[6] = count_or_zero(m, "transits_chases");
    x[7] = km_log10(clamp(noise, 0.3, 5.0));
    return true;
}

/* vetter.policy.transit_pieces: nothing where the transits were not measured. */
static void transit_pieces(const Metrics *m, View view, Rules *failed) {
    double good = 0.0, x[TRANSIT_FEATURES];
    if (!number(m, "transits_good", &good))
        return;
    if (good < 2.0) {
        add_rule(failed, "transits_good", good, "< 2", REASON_TRANSITS);
        return;
    }
    if (!transit_features(m, x))
        return;
    const TransitScore *s = view == VIEW_SAP_FLAT ? &TRANSITS_SAP_FLAT : &TRANSITS_PSF_FLAT;
    double low = km_log10(5.0), high = km_log10(30.0);
    double w =
        clamp((km_log10(fmax(count_or_zero(m, "transits"), 1.0)) - low) / (high - low), 0.0, 1.0);
    double few = s->few[0], many = s->many[0];
    for (int k = 0; k < TRANSIT_FEATURES; k++) {
        few += s->few[k + 1] * x[k];
        many += s->many[k + 1] * x[k];
    }
    double value = (1.0 - w) * few + w * many;
    if (value < s->cut)
        add_rule(failed, "transit_score", value, s->cut_text, REASON_TRANSIT_SCORE);
}

/* vetter.policy.SHAPE_SCORE: the intercept, then radius ratio, its excess over 0.12, impact
   parameter, r + b over 0.9, impact by strength, radius ratio by strength. */
static const double SHAPE[7] = {-3.2061, 8.1227, -3.2442, -1.4683, -0.3311, 2.5719, 2.6156};
static const double SHAPE_CUT = -0.1513;

static void shape_piece(const Metrics *m, Rules *failed) {
    double depth = 0.0, b = 0.0, mes = 0.0;
    if (!number(m, "depth_ppt", &depth) || !number(m, "b", &b) ||
        !number(m, "transits_search_mes", &mes))
        return;
    double ratio = sqrt(fmax(depth, 0.0) / 1000.0);
    double strength = km_log10(clamp(mes, 7.0, 100.0) / 7.0);
    double x[6] = {fmin(ratio, 0.6), fmax(ratio - 0.12, 0.0), b, fmax(ratio + b - 0.9, 0.0),
        b * strength, fmin(ratio, 0.6) * strength};
    double sum = 0.0;
    for (int k = 0; k < 6; k++)
        sum += SHAPE[k + 1] * x[k];
    double value = SHAPE[0] + sum;
    if (value > SHAPE_CUT)
        add_rule(failed, "shape_score", value, "> -0.1513", REASON_SHAPE);
}

/* vetter.policy.score_lane: SAP Flat with PSF Flat where the other lane was measured. */
static const Score *lane_score(View view, const Features *f) {
    if (view != VIEW_SAP_FLAT)
        return &PSF_FLAT;
    return f->known[CROSS_RATIO] ? &SAP_WITH_PSF_FLAT : &SAP_FLAT;
}

bool assess_policy(const Metrics *m, View view, bool all_gates, Rules *fired, Rules *evidence,
    const char **score_lane) {
    Features f = features(m);
    const Score *s = lane_score(view, &f);
    if (score_lane)
        *score_lane = s->lane;
    double total = 0.0;
    Rules failed = {0, {{0}}}, pieces = {0, {{0}}};
    if (score(&f, s, &total) && total < s->cut)
        add_rule(&failed, "score", total, s->cut_text, REASON_SCORE);
    bool binary = binary_pieces(m, all_gates, &pieces);
    for (int64_t k = 0; binary && k < pieces.count; k++)
        add_rule(&failed, pieces.items[k].feature, pieces.items[k].value, pieces.items[k].cut,
            pieces.items[k].reason);
    if (all_gates) {
        transit_pieces(m, view, &failed);
        shape_piece(m, &failed);
    }
    bool dismissed = failed.count > 0;
    if (fired)
        *fired = failed;
    if (evidence)
        *evidence = dismissed ? (Rules){0, {{0}}} : pieces;
    return dismissed;
}
