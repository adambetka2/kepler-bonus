#include "../pipeline/cuda/src/json.h"
#include "../pipeline/cuda/src/kx.h"
#include "../pipeline/cuda/src/npz.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *const FIELDS[] = {"period", "mes", "t0", "tdur"};
static const char *const LISTS[] = {"candidates", "search_detections"};

typedef struct {
    Json **rows;
    int64_t count;
} Lines;

typedef struct {
    int64_t exact;
    int64_t close;
    int64_t different;
    int64_t missing;
    int64_t trials;
    double worst;
    int64_t signals;
    int64_t states;
    int64_t exact_signals;
    double metric_worst;
    const char *metric_name;
    int64_t metric_kinds;
} Tally;

static Lines read_lines(const char *path) {
    size_t length = 0;
    char *text = (char *)read_file(path, &length);
    Lines lines = {kx_alloc(sizeof(Json *) * (length / 2 + 1)), 0};
    for (char *line = strtok(text, "\n"); line; line = strtok(NULL, "\n"))
        if (strspn(line, " \t\r") != strlen(line))
            lines.rows[lines.count++] = json_parse(line, strlen(line));
    return lines;
}

static char *base_case(const char *case_id) {
    char *base = kx_strdup(case_id);
    char *mark = strrchr(base, '-');
    if (!mark || mark[1] != 'r' || mark[2] == 0)
        return base;
    for (const char *p = mark + 2; *p; p++)
        if (!isdigit((unsigned char)*p))
            return base;
    *mark = 0;
    return base;
}

static const Json *detect_of(const Json *row) {
    const Json *detect = json_get(row, "detect");
    return detect ? detect : json_get(json_get(row, "stages"), "detect");
}

static const Json *bois_of(const Json *row) {
    const Json *bois = json_get(row, "bois");
    return bois ? bois : json_get(json_get(row, "stages"), "bois");
}

static const Json *find_case(const Lines *lines, const char *case_id) {
    for (int64_t i = 0; i < lines->count; i++)
        if (strcmp(json_string(lines->rows[i], "case_id"), case_id) == 0)
            return lines->rows[i];
    return NULL;
}

static int64_t list_size(const Json *list) {
    return list && list->kind == JSON_ARRAY ? list->count : 0;
}

static double relative(double x, double y) { return fabs(x - y) / fmax(fabs(x), 1e-300); }

static bool compare_rows(const Json *a, const Json *b, double *worst) {
    bool same = true;
    for (int f = 0; f < 4; f++) {
        double x = json_number(a, FIELDS[f]);
        double y = json_number(b, FIELDS[f]);
        same = same && x == y;
        *worst = fmax(*worst, relative(x, y));
    }
    return same;
}

static void compare_list(
    const Json *a, const Json *b, const char *case_id, const char *key, Tally *tally) {
    int64_t n = list_size(a);
    if (n != list_size(b)) {
        fprintf(
            stderr, "COUNT %s %s %lld %lld\n", case_id, key, (long long)n, (long long)list_size(b));
        tally->different++;
        return;
    }
    bool same = true;
    double worst = 0.0;
    for (int64_t i = 0; i < n; i++)
        same = compare_rows(json_at(a, i), json_at(b, i), &worst) && same;
    tally->exact += same;
    tally->close += !same;
    tally->worst = fmax(tally->worst, worst);
}

static double value_gap(const Json *a, const Json *b) {
    if (!a || !b || a->kind != b->kind)
        return INFINITY;
    if (a->kind == JSON_NUMBER)
        return a->number == b->number ? 0.0 : relative(a->number, b->number);
    if (a->kind == JSON_BOOL)
        return a->boolean == b->boolean ? 0.0 : INFINITY;
    return 0.0;
}

static bool compare_metrics(const Json *theirs, const Json *mine, Tally *tally) {
    bool same = true;
    for (int64_t i = 0; theirs && i < theirs->count; i++) {
        double gap = value_gap(theirs->items[i], json_get(mine, theirs->keys[i]));
        same = same && gap == 0.0;
        if (isinf(gap)) {
            tally->metric_kinds++;
            continue;
        }
        if (gap > tally->metric_worst) {
            tally->metric_worst = gap;
            tally->metric_name = theirs->keys[i];
        }
    }
    return same;
}

static const char *disposition_state(const Json *vetting) {
    return json_string(json_get(vetting, "disposition"), "state");
}

static void compare_signal(
    const Json *theirs, const Json *mine, const char *case_id, Tally *tally) {
    const Json *a = json_get(theirs, "vetting");
    const Json *b = json_get(mine, "vetting");
    tally->signals++;
    bool states = strcmp(json_string(theirs, "state"), json_string(mine, "state")) == 0 &&
        strcmp(disposition_state(a), disposition_state(b)) == 0;
    if (!states) {
        fprintf(stderr, "STATE %s %s %s %s\n", case_id, json_string(mine, "signal_id"),
            disposition_state(a), disposition_state(b));
        tally->states++;
    }
    tally->exact_signals += compare_metrics(json_get(a, "metrics"), json_get(b, "metrics"), tally);
}

static void compare_bois(
    const Json *reference, const Json *row, const char *case_id, Tally *tally) {
    const Json *theirs = json_get(bois_of(reference), "results");
    const Json *mine = json_get(bois_of(row), "results");
    if (list_size(theirs) != list_size(mine)) {
        fprintf(stderr, "BOIS %s %lld %lld\n", case_id, (long long)list_size(theirs),
            (long long)list_size(mine));
        tally->states++;
        return;
    }
    for (int64_t i = 0; i < list_size(mine); i++)
        compare_signal(json_at(theirs, i), json_at(mine, i), case_id, tally);
}

static void compare_case(const Json *reference, const Json *row, Tally *tally) {
    const char *case_id = json_string(row, "case_id");
    const Json *state = json_get(row, "state");
    const Json *mine = detect_of(row);
    const Json *theirs = detect_of(reference);
    if ((state && strcmp(state->text, "COMPLETE") != 0) || !mine || !theirs) {
        fprintf(stderr, "NOT COMPLETE %s\n", case_id);
        tally->different++;
        return;
    }
    for (int k = 0; k < 2; k++)
        compare_list(
            json_get(theirs, LISTS[k]), json_get(mine, LISTS[k]), case_id, LISTS[k], tally);
    if (json_number(theirs, "period_trial_count") != json_number(mine, "period_trial_count")) {
        fprintf(stderr, "TRIALS %s\n", case_id);
        tally->trials++;
    }
    compare_bois(reference, row, case_id, tally);
}

static void print_tally(const Tally *tally) {
    JsonOut out;
    jo_init(&out);
    jo_begin_object(&out);
    jo_field_int(&out, "exact_lists", tally->exact);
    jo_field_int(&out, "close_lists", tally->close);
    jo_field_int(&out, "different", tally->different);
    jo_field_int(&out, "missing", tally->missing);
    jo_field_int(&out, "trial_mismatches", tally->trials);
    jo_field_double(&out, "worst_relative", tally->worst);
    jo_field_int(&out, "signals", tally->signals);
    jo_field_int(&out, "state_mismatches", tally->states);
    jo_field_int(&out, "exact_metric_signals", tally->exact_signals);
    jo_field_double(&out, "metric_worst_relative", tally->metric_worst);
    jo_field_string(&out, "metric_worst_name", tally->metric_name);
    jo_field_int(&out, "metric_kind_mismatches", tally->metric_kinds);
    jo_end_object(&out);
    printf("%s\n", out.data);
    jo_free(&out);
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: compare REFERENCE.jsonl RUN.jsonl\n");
        return 2;
    }
    Lines reference = read_lines(argv[1]);
    Lines run = read_lines(argv[2]);
    Tally tally = {0, 0, 0, 0, 0, 0.0, 0, 0, 0, 0.0, "", 0};
    for (int64_t i = 0; i < run.count; i++) {
        const Json *match = find_case(&reference, base_case(json_string(run.rows[i], "case_id")));
        if (match)
            compare_case(match, run.rows[i], &tally);
        else
            tally.missing++;
    }
    print_tally(&tally);
    return tally.different || tally.missing || tally.trials || tally.states ? 1 : 0;
}
