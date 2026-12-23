#include "vet.h"

#include <math.h>
#include <string.h>

static Metric *metric_slot(Metrics *m, const char *name) {
    for (int64_t i = 0; i < m->count; i++)
        if (strcmp(m->items[i].name, name) == 0)
            return &m->items[i];
    if (m->count == m->capacity) {
        int64_t grown = m->capacity ? 2 * m->capacity : 64;
        m->items =
            kx_grow(m->items, sizeof(Metric) * (size_t)m->capacity, sizeof(Metric) * (size_t)grown);
        m->capacity = grown;
    }
    Metric *slot = &m->items[m->count++];
    slot->name = name;
    return slot;
}

void metric_number(Metrics *m, const char *name, double value) {
    Metric *slot = metric_slot(m, name);
    slot->kind = isfinite(value) ? METRIC_NUMBER : METRIC_NULL;
    slot->value = value;
}

void metric_integer(Metrics *m, const char *name, int64_t value) {
    Metric *slot = metric_slot(m, name);
    slot->kind = METRIC_INTEGER;
    slot->value = (double)value;
}

void metric_bool(Metrics *m, const char *name, bool value) {
    Metric *slot = metric_slot(m, name);
    slot->kind = METRIC_BOOL;
    slot->value = value ? 1.0 : 0.0;
}

void metric_put(Metrics *m, const char *name, MetricKind kind, double value) {
    Metric *slot = metric_slot(m, name);
    slot->kind = kind;
    slot->value = value;
}

const Metric *metric_find(const Metrics *m, const char *name) {
    for (int64_t i = 0; i < m->count; i++)
        if (strcmp(m->items[i].name, name) == 0)
            return &m->items[i];
    return NULL;
}

double metric_value(const Metrics *m, const char *name) {
    const Metric *metric = metric_find(m, name);
    return metric && metric->kind != METRIC_NULL ? metric->value : NAN;
}

double vec_mean_of(const double *x, int64_t n) {
    return vec_sum((Vec){(double *)x, n}) / (double)n;
}

double vec_var_of(const double *x, int64_t n, int64_t ddof) {
    double mean = vec_mean_of(x, n);
    Vec squares = vec_new(n);
    for (int64_t i = 0; i < n; i++)
        squares.v[i] = (x[i] - mean) * (x[i] - mean);
    return vec_sum(squares) / (double)(n - ddof);
}
