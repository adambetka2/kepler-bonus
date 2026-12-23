#ifndef KX_VET_H
#define KX_VET_H

#include "detect.h"
#include "fit.h"
#include "json.h"

typedef enum { METRIC_NUMBER, METRIC_INTEGER, METRIC_BOOL, METRIC_NULL } MetricKind;

typedef struct {
    const char *name;
    MetricKind kind;
    double value;
} Metric;

typedef struct {
    int64_t count;
    int64_t capacity;
    Metric *items;
} Metrics;

typedef struct VetCache VetCache;

/* Glitch days: mission bins of `width` days from `first`; per lane the bad ones, and the log excess
   of the survey's detections in each. */
typedef struct {
    bool *bad;
    double *excess;
} GlitchLane;

typedef struct {
    double first;
    double width;
    int64_t count;
    GlitchLane psf_flat;
    GlitchLane sap_flat;
} GlitchDays;

typedef struct {
    Vec time;
    Vec flux;
    Vec error;
    double exposure;
    double u[4];
    double density;
    double span[2];
    View view;
    int64_t groups;
    int64_t count;
    const Tce *tces;
    Tce *refined;
    const WhitenContext *whiten;
    VetCache *cache;
    const GlitchDays *days;
} Vetter;

typedef struct {
    int64_t bins;
    double *edges;
    double *mes;
} Folded;

typedef struct {
    const char *feature;
    double value;
    const char *cut;
    const char *reason;
} Rule;

typedef struct {
    int64_t count;
    Rule items[16];
} Rules;

typedef struct {
    const char *signal_id;
    Tce clock;
    Metrics metrics;
    int64_t error_count;
    const char *errors[16];
    const char *messages[16];
    const char *state;
    Rules fired;
    Rules evidence;
    bool skipped;
} VetSignal;

typedef struct {
    bool local_morphology;
    bool skip_dismissed;
    int64_t groups;
    const char *policy;
    bool all_gates;
    GlitchDays days;
} VetConfig;

void metric_number(Metrics *m, const char *name, double value);
void metric_integer(Metrics *m, const char *name, int64_t value);
void metric_bool(Metrics *m, const char *name, bool value);
void metric_put(Metrics *m, const char *name, MetricKind kind, double value);
const Metric *metric_find(const Metrics *m, const char *name);
double metric_value(const Metrics *m, const char *name);

VetCache *vet_cache_new(void);
void vet_cache_free(VetCache *cache);
bool vet_cache_get_fold(VetCache *cache, double tdur, double period, double t0, const bool *mask,
    int64_t n, Folded *out);
void vet_cache_put_fold(VetCache *cache, double tdur, double period, double t0, const bool *mask,
    int64_t n, const Folded *f);
typedef struct Chi2Base Chi2Base;
const Chi2Base *vet_cache_chi2(
    VetCache *cache, const Vetter *v, Chi2Base *(*build)(const Vetter *v));
void vet_chi2_base_free(Chi2Base *base);

bool *previous_masks(const Vetter *v, int64_t index);
double py_floordiv(double a, double b);
double nan_median(const double *x, int64_t n);
double scaled_mad(const double *x, int64_t n);
Folded fold_mes(const Vetter *v, const bool *keep, const Tce *t, bool mask_own);
double vec_mean_of(const double *x, int64_t n);
double vec_var_of(const double *x, int64_t n, int64_t ddof);
/* `all_gates`: a secondary eclipse alone, the transit gate and the shape gate may dismiss too. */
bool assess_policy(const Metrics *m, View view, bool all_gates, Rules *fired, Rules *evidence,
    const char **score_lane);

void mes_metrics(const Vetter *v, int64_t index, const bool *previous, Metrics *out);
void secondary_metrics(const Vetter *v, int64_t index, const bool *previous, Metrics *out);
void chi2_metrics(const Vetter *v, int64_t index, const bool *previous, Metrics *out);
void transit_cadences(const Vetter *v, int64_t index, const bool *previous, Metrics *out);
void odd_even_box(const Vetter *v, int64_t index, const bool *previous, Metrics *out);
void binary_evidence(const Vetter *v, int64_t index, const bool *previous, Metrics *out);
void refine_transit(const Vetter *v, int64_t index, Metrics *out);
void odd_even_depths(const Vetter *v, int64_t index, const bool *previous, Metrics *out);
void cosine_vs_transit(const Vetter *v, int64_t index, const bool *previous, Metrics *out);
void local_morphology(const Vetter *v, int64_t index, const bool *previous, Metrics *out);
void single_transits(const Vetter *v, int64_t index, const bool *previous, Metrics *out);
GlitchDays glitch_days_load(const char *path);
int64_t local_morphology_transits(const Vetter *v, int64_t index);

void fit_require(const FitResult *result);

VetConfig vet_config(const Json *config, const char *data_dir);
/* The source's other lane at a candidate's ephemeris (vetter.cross_lane); mes NAN if none. */
typedef struct {
    double mes;
    int64_t events;
} CrossLane;
CrossLane *cross_lane_measure(
    const char *directory, const char *source_id, const Detection *d, double min_transits);
CrossLane *cross_lane_measure_lc(const Lightcurve *lc, const char *other_source_id,
    const char *source_id, const Detection *d, double min_transits);
typedef struct {
    int64_t count;
    View view;
    char **json;
    const char **state;
    const char *policy;
} Vetting;
Vetting vet_signals(const Detection *d, const Lightcurve *lc, const char *source_id,
    const VetConfig *config, const CrossLane *cross);
void emit_bois(JsonOut *out, const Vetting *vetting, const char *source_id);

#endif
