#include "vet.h"

#include "parallel.h"

#include <math.h>
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef void (*Component)(const Vetter *v, int64_t index, const bool *previous, Metrics *out);

typedef struct {
    const char *name;
    Component run;
    bool policy;
    bool costly;
    bool morphology;
    bool transits;
} Step;

static const Step STEPS[] = {
    {"mes", mes_metrics, true, false, false, false},
    {"chi2", chi2_metrics, true, false, false, false},
    {"transit_cadences", transit_cadences, true, false, false, false},
    {"secondary", secondary_metrics, true, false, false, false},
    {"odd_even", odd_even_depths, false, true, false, false},
    {"cosine_vs_transit", cosine_vs_transit, true, false, false, false},
    {"odd_even_box", odd_even_box, false, false, false, false},
    {"local_morphology", local_morphology, false, true, true, false},
    {"single_transits", single_transits, false, true, false, true},
    {"binary_evidence", binary_evidence, false, false, false, false},
};

enum {
    STEP_COUNT = sizeof(STEPS) / sizeof(STEPS[0]),
    MAX_ERRORS = 16,
    STEP_METRICS = 128,
    METRIC_NAME = 48
};

static const char *const BASIS = "Vetting policy %s, %s score (not a validation)";
static const char *const SEALED = "linear-score-binary-gate";
static const char *const ALL_GATES = "linear-score-binary-transit-shape-gates";
static const char *const RECONSTRUCTION =
    "NOT_AVAILABLE; upstream trend=1 represents the prepared lane as supplied";

typedef struct {
    const char *signal_id;
    Tce clock;
    Metrics metrics;
    int64_t error_count;
    const char *errors[MAX_ERRORS];
    const char *messages[MAX_ERRORS];
    bool dismissed;
    const char *skipped[3];
    int64_t skipped_count;
    Rules fired;
    Rules evidence;
    const char *score_lane;
    const char *policy;
} Signal;

typedef struct {
    const Detection *d;
    Vetter v;
    const VetConfig *config;
    const char *source_id;
    const CrossLane *cross;
    Vetting *out;
} VetJob;

static void record_error(Signal *s, const char *component, const char *message) {
    if (s->error_count >= MAX_ERRORS)
        return;
    s->errors[s->error_count] = component;
    s->messages[s->error_count] = kx_strdup(message);
    s->error_count++;
}

static bool guarded(Signal *s, const char *name, Component run, const Vetter *v, int64_t index,
    const bool *previous) {
    Scope *scope = kx_scope();
    jmp_buf here;
    jmp_buf *saved = scope->fail;
    volatile int64_t mark = s->metrics.count;
    volatile bool ok = true;
    scope->fail = &here;
    if (setjmp(here) == 0) {
        run(v, index, previous, &s->metrics);
    } else {
        s->metrics.count = mark;
        record_error(s, name, scope->message);
        ok = false;
    }
    scope->fail = saved;
    return ok;
}

static void refine_step(const Vetter *v, int64_t index, const bool *previous, Metrics *out) {
    (void)previous;
    refine_transit(v, index, out);
}

static bool wanted(const Step *step, const VetConfig *config, bool policy_steps) {
    return step->policy == policy_steps && (!step->morphology || config->local_morphology) &&
        (!step->transits || config->all_gates);
}

typedef struct {
    char name[METRIC_NAME];
    MetricKind kind;
    double value;
} SavedMetric;

typedef struct {
    const Step *step;
    SavedMetric *items;
    int64_t count;
    bool failed;
    char message[512];
} StepOutcome;

typedef struct {
    const VetJob *job;
    int64_t index;
    const bool *previous;
    const Metrics *seed;
    StepOutcome *outcomes;
} StepBatch;

static Metrics metrics_copy(const Metrics *m) {
    Metrics copy = {m->count, m->count, NULL};
    copy.items = kx_alloc(sizeof(Metric) * (size_t)(m->count + 1));
    memcpy(copy.items, m->items, sizeof(Metric) * (size_t)m->count);
    return copy;
}

static void save_metrics(StepOutcome *o, const Metrics *m) {
    kx_require(m->count <= STEP_METRICS, "too many metrics in %s", o->step->name);
    for (int64_t i = 0; i < m->count; i++) {
        SavedMetric *saved = &o->items[i];
        kx_require(strlen(m->items[i].name) < METRIC_NAME, "metric name too long");
        snprintf(saved->name, sizeof(saved->name), "%s", m->items[i].name);
        saved->kind = m->items[i].kind;
        saved->value = m->items[i].value;
    }
    o->count = m->count;
}

static void step_task(void *context, int64_t k, int worker) {
    (void)worker;
    StepBatch *batch = context;
    StepOutcome *o = &batch->outcomes[k];
    ArenaMark mark = kx_mark();
    Signal local;
    memset(&local, 0, sizeof(local));
    local.metrics = metrics_copy(batch->seed);
    if (guarded(&local, o->step->name, o->step->run, &batch->job->v, batch->index, batch->previous))
        save_metrics(o, &local.metrics);
    else
        snprintf(o->message, sizeof(o->message), "%s", local.messages[0]);
    o->failed = local.error_count > 0;
    kx_release(mark);
}

static void merge_outcome(Signal *s, const StepOutcome *o) {
    if (o->failed) {
        record_error(s, o->step->name, o->message);
        return;
    }
    for (int64_t i = 0; i < o->count; i++)
        metric_put(&s->metrics, o->items[i].name, o->items[i].kind, o->items[i].value);
}

static void run_steps(Signal *s, const VetJob *job, int64_t index, const bool *previous,
    bool policy_steps, bool skip_costly) {
    StepOutcome *outcomes = kx_zalloc(sizeof(StepOutcome) * STEP_COUNT);
    int64_t count = 0;
    for (int k = 0; k < STEP_COUNT; k++) {
        const Step *step = &STEPS[k];
        if (!wanted(step, job->config, policy_steps))
            continue;
        if (skip_costly && step->costly) {
            s->skipped[s->skipped_count++] = step->name;
            continue;
        }
        outcomes[count].step = step;
        outcomes[count++].items = kx_alloc(sizeof(SavedMetric) * STEP_METRICS);
    }
    StepBatch batch = {job, index, previous, &s->metrics, outcomes};
    parallel_run((int)(count > 1 ? count - 1 : 0), count, step_task, &batch);
    for (int64_t k = 0; k < count; k++)
        merge_outcome(s, &outcomes[k]);
}

/* The other lane's metrics follow the signal's own, as vetter.program adds them. */
static void add_cross_lane(Signal *s, const CrossLane *cross) {
    if (!cross)
        return;
    metric_number(&s->metrics, "cross_lane_mes", cross->mes);
    metric_integer(&s->metrics, "cross_lane_events", cross->events);
}

static bool should_skip(
    const Signal *s, const VetJob *job, int64_t index, const CrossLane *cross, int64_t *transits) {
    if (!job->config->skip_dismissed || s->error_count != 0)
        return false;
    if (job->v.view != VIEW_SAP_FLAT)
        return assess_policy(&s->metrics, VIEW_PSF_FLAT, job->config->all_gates, NULL, NULL, NULL);
    Metrics probe = metrics_copy(&s->metrics);
    if (cross) {
        *transits = local_morphology_transits(&job->v, index);
        if (*transits > 0)
            metric_integer(&probe, "num_transits", *transits);
        metric_number(&probe, "cross_lane_mes", cross->mes);
        metric_integer(&probe, "cross_lane_events", cross->events);
    }
    return assess_policy(&probe, VIEW_SAP_FLAT, job->config->all_gates, NULL, NULL, NULL);
}

static void measure(Signal *s, const VetJob *job, int64_t index, int64_t k) {
    const CrossLane *cross = job->cross ? &job->cross[k] : NULL;
    if (!guarded(s, "transit_refinement", refine_step, &job->v, index, NULL)) {
        s->metrics.count = 0;
        add_cross_lane(s, cross);
        return;
    }
    bool *previous = previous_masks(&job->v, index);
    run_steps(s, job, index, previous, true, false);
    int64_t transits = 0;
    bool skip = should_skip(s, job, index, cross, &transits);
    run_steps(s, job, index, previous, false, skip);
    if (skip && job->v.view == VIEW_SAP_FLAT && cross && transits > 0 &&
        !metric_find(&s->metrics, "num_transits"))
        metric_integer(&s->metrics, "num_transits", transits);
    add_cross_lane(s, cross);
    if (s->error_count == 0)
        s->dismissed = assess_policy(&s->metrics, job->v.view, job->config->all_gates, &s->fired,
            &s->evidence, &s->score_lane);
}

static void emit_metrics(JsonOut *out, const Metrics *m) {
    jo_key(out, "metrics");
    jo_begin_object(out);
    for (int64_t k = 0; k < m->count; k++) {
        const Metric *metric = &m->items[k];
        jo_key(out, metric->name);
        if (metric->kind == METRIC_BOOL)
            jo_bool(out, metric->value != 0.0);
        else if (metric->kind == METRIC_INTEGER)
            jo_int(out, (int64_t)metric->value);
        else
            jo_double(out, metric->kind == METRIC_NULL ? NAN : metric->value);
    }
    jo_end_object(out);
    jo_key(out, "unavailable_metrics");
    jo_begin_array(out);
    for (int64_t k = 0; k < m->count; k++)
        if (m->items[k].kind == METRIC_NULL)
            jo_string(out, m->items[k].name);
    jo_end_array(out);
}

static void emit_rules(JsonOut *out, const char *key, const Rules *rules) {
    jo_key(out, key);
    jo_begin_array(out);
    for (int64_t k = 0; k < rules->count; k++) {
        const Rule *r = &rules->items[k];
        jo_begin_object(out);
        jo_field_string(out, "feature", r->feature);
        jo_field_double(out, "value", r->value);
        jo_field_string(out, "cut", r->cut);
        jo_field_string(out, "reason", r->reason);
        jo_end_object(out);
    }
    jo_end_array(out);
}

static void emit_strings(JsonOut *out, const char *key, const char *const *items, int64_t count) {
    jo_key(out, key);
    jo_begin_array(out);
    for (int64_t k = 0; k < count; k++)
        jo_string(out, items[k]);
    jo_end_array(out);
}

static void emit_errors(JsonOut *out, const Signal *s) {
    jo_key(out, "metric_errors");
    jo_begin_array(out);
    for (int64_t k = 0; k < s->error_count; k++) {
        jo_begin_object(out);
        jo_field_string(out, "component", s->errors[k]);
        jo_field_string(out, "state", "UNRESOLVED");
        jo_field_string(out, "error", s->messages[k]);
        jo_end_object(out);
    }
    jo_end_array(out);
}

static const char *lane_name(View view) { return view == VIEW_SAP_FLAT ? "sap_flat" : "psf_flat"; }

static void emit_disposition(JsonOut *out, const Signal *s) {
    jo_key(out, "disposition");
    jo_begin_object(out);
    if (s->error_count) {
        jo_field_string(out, "state", "UNRESOLVED");
        jo_field_string(out, "basis", "Numerical metric failure");
        emit_strings(out, "failed_components", s->errors, s->error_count);
        jo_end_object(out);
        return;
    }
    jo_field_string(out, "state", s->dismissed ? "DISMISSED" : "KEPT");
    jo_field_string(out, "basis", kx_format(BASIS, s->policy, s->score_lane));
    emit_strings(out, "failed_components", NULL, 0);
    emit_rules(out, "policy_rules_fired", &s->fired);
    if (s->evidence.count && !s->dismissed)
        emit_rules(out, "binary_evidence", &s->evidence);
    if (s->skipped_count)
        emit_strings(out, "skipped_components", s->skipped, s->skipped_count);
    jo_end_object(out);
}

static void emit_clock(JsonOut *out, const Signal *s, const char *source_id) {
    jo_key(out, "detector_clock");
    jo_begin_object(out);
    jo_field_string(out, "signal_id", s->signal_id);
    jo_field_string(out, "source_id", source_id);
    jo_field_double(out, "star_id", s->clock.star);
    jo_field_double(out, "period", s->clock.period);
    jo_field_double(out, "mes", s->clock.mes);
    jo_field_double(out, "t0", s->clock.t0);
    jo_field_double(out, "tdur", s->clock.tdur);
    jo_end_object(out);
}

static char *signal_json(const Signal *s, const char *source_id, View view) {
    JsonOut out;
    jo_init(&out);
    jo_begin_object(&out);
    jo_field_string(&out, "signal_id", s->signal_id);
    emit_clock(&out, s, source_id);
    emit_metrics(&out, &s->metrics);
    emit_errors(&out, s);
    emit_disposition(&out, s);
    jo_field_string(&out, "view", lane_name(view));
    jo_field_string(&out, "raw_flux_reconstruction", RECONSTRUCTION);
    jo_end_object(&out);
    return out.data;
}

static int64_t candidate_row(const Detection *d, int64_t k) {
    int64_t seen = 0;
    for (int64_t i = 0; i < d->searched_count; i++)
        if (d->is_candidate[i] && seen++ == k)
            return i;
    return k;
}

static void vet_task(void *argument, int64_t k, int worker) {
    (void)worker;
    VetJob *job = argument;
    ArenaMark mark = kx_mark();
    Signal s;
    memset(&s, 0, sizeof(s));
    s.signal_id = kx_format("%s:%02lld", job->source_id, (long long)(k + 1));
    s.policy = job->config->policy;
    s.clock = job->d->candidates[k];
    measure(&s, job, job->d->searched_count ? candidate_row(job->d, k) : k, k);
    Vetting *out = job->out;
    out->state[k] = s.error_count ? "UNRESOLVED" : s.dismissed ? "DISMISSED" : "KEPT";
    out->json[k] = signal_json(&s, job->source_id, job->v.view);
    kx_release(mark);
}

static Vetter vetter_of(const Detection *d, const Lightcurve *lc, const VetConfig *config) {
    Vetter v = {d->time, d->flux, d->error, lc->exposure_days, {d->u[0], d->u[1], d->u[2], d->u[3]},
        lc->stellar.density, {vec_min(lc->time), vec_max(lc->time)}, lc->view, config->groups,
        d->searched_count, d->searched, NULL, d->whiten, vet_cache_new(), &config->days};
    if (d->searched_count == 0) {
        v.count = d->count;
        v.tces = d->candidates;
    }
    v.refined = kx_alloc(sizeof(Tce) * (size_t)(v.count + 1));
    memcpy(v.refined, v.tces, sizeof(Tce) * (size_t)v.count);
    return v;
}

VetConfig vet_config(const Json *config, const char *data_dir) {
    const Json *vetting = json_get(config, "vetting");
    const Json *policy = json_get(vetting, "policy");
    const char *name = policy && policy->kind == JSON_STRING ? policy->text : "";
    bool gates = strcmp(name, ALL_GATES) == 0;
    kx_require(gates || strcmp(name, SEALED) == 0, "Unsupported vetting policy");
    const Json *morphology = json_get(vetting, "local_morphology");
    const Json *mode = json_get(vetting, "dismissed_metrics");
    VetConfig c = {morphology && morphology->boolean,
        mode && mode->kind == JSON_STRING && strcmp(mode->text, "policy") == 0,
        (int64_t)json_number_or(vetting, "morphology_groups", 0.0), gates ? ALL_GATES : SEALED,
        gates, {0, 0, 0, {NULL, NULL}, {NULL, NULL}}};
    if (gates)
        c.days = glitch_days_load(kx_format("%s/glitch-days.json", data_dir));
    return c;
}

static void emit_boi(JsonOut *out, const char *source_id, int64_t k, const Vetting *vetting) {
    jo_begin_object(out);
    jo_field_string(out, "boi_id", kx_format("BOI-%s-%lld", source_id, (long long)(k + 1)));
    jo_field_string(out, "signal_id", kx_format("%s:%02lld", source_id, (long long)(k + 1)));
    bool dismissed = strcmp(vetting->state[k], "DISMISSED") == 0;
    jo_field_string(out, "state", dismissed ? "DISMISSED" : "UNRESOLVED");
    jo_key(out, "vetting");
    jo_raw(out, vetting->json[k]);
    out->fresh[out->depth] = false;
    jo_key(out, "localization");
    jo_raw(out, "{\"state\":\"NOT_RUN\"}");
    out->fresh[out->depth] = false;
    jo_end_object(out);
}

/* Vets every signal; a failure frees the vet cache (heap memory) before it reaches the case. */
static void vet_all(VetJob *job, int64_t count) {
    Scope *scope = kx_scope();
    if (!scope) {
        parallel_run((int)(count > 1 ? count - 1 : 0), count, vet_task, job);
        return;
    }
    jmp_buf here;
    jmp_buf *saved = scope->fail;
    scope->fail = &here;
    if (setjmp(here) == 0) {
        parallel_run((int)(count > 1 ? count - 1 : 0), count, vet_task, job);
        scope->fail = saved;
        return;
    }
    scope->fail = saved;
    if (job->v.cache)
        vet_cache_free(job->v.cache);
    job->v.cache = NULL;
    char message[sizeof(scope->message)];
    snprintf(message, sizeof(message), "%s", scope->message);
    kx_fail("%s", message);
}

Vetting vet_signals(const Detection *d, const Lightcurve *lc, const char *source_id,
    const VetConfig *config, const CrossLane *cross) {
    Vetting vetting = {d->count, lc->view, kx_zalloc(sizeof(char *) * (size_t)(d->count + 1)),
        kx_zalloc(sizeof(char *) * (size_t)(d->count + 1)),
        config->policy};
    VetJob job;
    memset(&job, 0, sizeof(job));
    job.d = d;
    job.config = config;
    job.source_id = source_id;
    job.cross = cross;
    job.out = &vetting;
    if (d->count)
        job.v = vetter_of(d, lc, config);
    vet_all(&job, d->count);
    if (job.v.cache)
        vet_cache_free(job.v.cache);
    return vetting;
}

void emit_bois(JsonOut *out, const Vetting *vetting, const char *source_id) {
    jo_key(out, "bois");
    jo_begin_object(out);
    jo_field_string(out, "source_id", source_id);
    jo_field_bool(out, "decision_policy_applied", true);
    jo_field_string(out, "scope",
        "Provisional BOI evidence; no calibrated acceptance decision or statistical validation");
    jo_key(out, "localization");
    jo_null(out);
    jo_field_string(out, "policy", vetting->policy);
    jo_field_string(out, "lane", lane_name(vetting->view));
    jo_key(out, "results");
    jo_begin_array(out);
    for (int64_t k = 0; k < vetting->count; k++) {
        emit_boi(out, source_id, k, vetting);
        free(vetting->json[k]);
    }
    jo_end_array(out);
    jo_end_object(out);
}
