#include "pipeline.h"
#include "profile.h"

#include "npz.h"
#include "source.h"
#include "transit.h"
#include "transits.h"

#include <setjmp.h>
#include <stdlib.h>
#include <string.h>

Settings settings_load(const char *data_dir) {
    Settings s;
    memset(&s, 0, sizeof(s));
    s.data_dir = data_dir;
    size_t length = 0;
    char *text = (char *)read_file(kx_format("%s/config.json", data_dir), &length);
    s.config = json_parse(text, length);
    s.prepare = prepare_config(s.config, data_dir);
    const Json *detection = json_get(s.config, "detection");
    s.detect = (DetectConfig){json_number(detection, "period_min_days"),
        json_number(detection, "period_max_days"), json_number(detection, "min_observed_transits"),
        json_number(detection, "mes_threshold"), (int)json_number(detection, "max_passes")};
    s.vet = vet_config(s.config, data_dir);
    limb_darkening_load(kx_format("%s/limb-darkening.json", data_dir));
    return s;
}

static View view_named(const Json *row) {
    const Json *view = json_get(row, "view");
    if (!view)
        return VIEW_PSF_FLAT;
    if (strcmp(view->text, "sap_flat") == 0)
        return VIEW_SAP_FLAT;
    kx_require(strcmp(view->text, "psf_flat") == 0, "Unknown photometry view %s", view->text);
    return VIEW_PSF_FLAT;
}

static Fits *load_case(const Settings *settings, const Json *row, const Download *download,
    Lightcurve *lc, Identity *identity) {
    const Json *prepared = json_get(row, "prepared");
    if (prepared) {
        load_packet(lc, identity, prepared->text);
        return NULL;
    }
    const unsigned char *bytes = NULL;
    size_t length = 0;
    const Json *fits_path = json_get(row, "fits");
    if (fits_path && fits_path->kind == JSON_STRING) {
        bytes = read_file(fits_path->text, &length);
    } else {
        kx_require(download && download->bytes, "%s",
            download && download->error ? download->error : "No light curve");
        bytes = download->bytes;
        length = download->length;
    }
    Fits *fits = kx_alloc(sizeof(Fits));
    fits_open(fits, bytes, length);
    lc->view = view_named(row);
    read_stellar(&lc->stellar, json_get(row, "stellar"));
    load_fits_open(lc, identity, fits);
    double start = profile_now();
    prepare_lightcurve(lc, &settings->prepare);
    profile_add(PROFILE_PREPARE, start);
    return fits;
}

static bool has_shares(const Lightcurve *lc) {
    for (int q = 0; q < MAX_QUARTERS; q++)
        if (lc->share_by_quarter[q] == lc->share_by_quarter[q])
            return true;
    return false;
}

static void emit_prepare(JsonOut *out, const Lightcurve *lc) {
    jo_key(out, "prepare");
    jo_begin_object(out);
    jo_field_int(out, "stored_cadences", lc->n);
    jo_field_int(out, "usable_cadences", lightcurve_usable(lc));
    jo_field_double(out, "exposure_days", lc->exposure_days);
    jo_key(out, "normalization_by_quarter");
    jo_begin_object(out);
    for (int q = 0; q < MAX_QUARTERS; q++) {
        if (lc->normalization[q] != lc->normalization[q])
            continue;
        jo_field_double(out, kx_format("%d", q), lc->normalization[q]);
    }
    jo_end_object(out);
    if (lc->view == VIEW_SAP_FLAT && has_shares(lc)) {
        jo_key(out, "star_share_by_quarter");
        jo_begin_object(out);
        for (int q = 0; q < MAX_QUARTERS; q++) {
            if (lc->share_by_quarter[q] != lc->share_by_quarter[q])
                continue;
            jo_field_double(out, kx_format("%d", q), lc->share_by_quarter[q]);
        }
        jo_end_object(out);
    }
    jo_end_object(out);
}

static void emit_tce(JsonOut *out, const Tce *tce, const char *signal_id) {
    jo_begin_object(out);
    if (signal_id)
        jo_field_string(out, "signal_id", signal_id);
    jo_field_double(out, "period", tce->period);
    jo_field_double(out, "mes", tce->mes);
    jo_field_double(out, "t0", tce->t0);
    jo_field_double(out, "tdur", tce->tdur);
    jo_end_object(out);
}

static const char *signal_id(const Identity *identity, int64_t k) {
    return kx_format("%s:%02lld", identity->source_id, (long long)(k + 1));
}

static void emit_searched(JsonOut *out, const Detection *d, const Identity *identity) {
    jo_key(out, "search_detections");
    bool all = true;
    for (int64_t i = 0; i < d->searched_count; i++)
        all &= d->is_candidate[i];
    if (d->searched_count == 0 || all) {
        jo_null(out);
        return;
    }
    jo_begin_array(out);
    int64_t next = 0;
    for (int64_t i = 0; i < d->searched_count; i++)
        emit_tce(out, &d->searched[i], d->is_candidate[i] ? signal_id(identity, next++) : NULL);
    jo_end_array(out);
}

static void emit_detect(JsonOut *out, const Detection *d, const Identity *identity) {
    jo_key(out, "detect");
    jo_begin_object(out);
    jo_key(out, "duration_days");
    jo_doubles(out, d->tdurs.v, d->tdurs.n);
    jo_field_int(out, "period_trial_count", d->period_trials);
    jo_key(out, "unsearchable");
    if (d->unsearchable)
        jo_string(out, d->unsearchable);
    else
        jo_null(out);
    jo_key(out, "candidates");
    jo_begin_array(out);
    for (int64_t k = 0; k < d->count; k++)
        emit_tce(out, &d->candidates[k], signal_id(identity, k));
    jo_end_array(out);
    emit_searched(out, d, identity);
    jo_end_object(out);
}

/* In-memory PSF Flat cross-lane from the same KBonus FITS; NULL with *error set when it fails
   (a SAP-only source has no PSF Flat curve). */
static const CrossLane *cross_lane_from_fits(const Settings *settings, const Fits *fits,
    const Lightcurve *lc, const Identity *identity, const Detection *d, const char **error) {
    Scope *scope = kx_scope();
    jmp_buf here;
    jmp_buf *saved = scope->fail;
    const CrossLane *volatile result = NULL;
    scope->fail = &here;
    if (setjmp(here) == 0) {
        Lightcurve psf;
        Identity psf_id;
        memset(&psf, 0, sizeof(psf));
        psf.view = VIEW_PSF_FLAT;
        psf.stellar = lc->stellar;
        load_fits_open(&psf, &psf_id, fits);
        prepare_lightcurve(&psf, &settings->prepare);
        result = cross_lane_measure_lc(
            &psf, psf_id.source_id, identity->source_id, d, settings->detect.min_transits);
    } else {
        *error = kx_format("%s", scope->message);
    }
    scope->fail = saved;
    return result;
}

/* The other lane's evidence; a SAP row from FITS without "cross_lane" measures PSF Flat from the
   same file and records it in stages.cross_lane, with the error when it could not. */
static const CrossLane *measure_cross_lane(const Settings *settings, const Json *row,
    const Fits *fits, const Lightcurve *lc, const Identity *identity, const Detection *d,
    JsonOut *out) {
    const Json *other = json_get(row, "cross_lane");
    if (other && other->kind == JSON_STRING)
        return cross_lane_measure(
            other->text, identity->source_id, d, settings->detect.min_transits);
    if (other && other->kind == JSON_BOOL && !other->boolean)
        return NULL;
    if (lc->view != VIEW_SAP_FLAT || !fits || d->count == 0)
        return NULL;
    const char *error = NULL;
    const CrossLane *cross = cross_lane_from_fits(settings, fits, lc, identity, d, &error);
    jo_key(out, "cross_lane");
    jo_begin_object(out);
    jo_field_string(out, "from", "fits");
    jo_key(out, "error");
    if (error)
        jo_string(out, error);
    else
        jo_null(out);
    jo_end_object(out);
    return cross;
}

static void run_stages(
    const Settings *settings, const Json *row, const Download *download, JsonOut *out) {
    Lightcurve lc;
    Identity identity;
    memset(&lc, 0, sizeof(lc));
    Fits *fits = load_case(settings, row, download, &lc, &identity);
    jo_field_string(out, "source_id", identity.source_id);
    jo_key(out, "stages");
    jo_begin_object(out);
    emit_prepare(out, &lc);
    const Json *transits = json_get(row, "transits");
    if (transits) {
        transits_emit(out, &lc, transits);
        jo_end_object(out);
        return;
    }
    Detection d = detect(&lc, &settings->detect);
    emit_detect(out, &d, &identity);
    double start = profile_now();
    const CrossLane *cross = measure_cross_lane(settings, row, fits, &lc, &identity, &d, out);
    Vetting vetting = vet_signals(&d, &lc, identity.source_id, &settings->vet, cross);
    profile_add(PROFILE_VET, start);
    emit_bois(out, &vetting, identity.source_id);
    jo_end_object(out);
}

static char *finish(JsonOut *out) {
    char *line = malloc(out->length + 1);
    kx_require(line != NULL, "out of memory");
    memcpy(line, out->data, out->length + 1);
    jo_free(out);
    return line;
}

char *run_case(const Settings *settings, const Json *row, const Download *download) {
    JsonOut out;
    jo_init(&out);
    jo_begin_object(&out);
    jo_field_string(&out, "case_id", json_string(row, "case_id"));
    size_t mark_length = out.length;
    int mark_depth = out.depth;
    bool fresh = out.fresh[out.depth];
    Scope scope;
    jmp_buf fail;
    kx_scope_begin(&scope, &fail);
    if (setjmp(fail) == 0) {
        run_stages(settings, row, download, &out);
        jo_field_string(&out, "state", "COMPLETE");
    } else {
        out.length = mark_length;
        out.data[out.length] = 0;
        out.depth = mark_depth;
        out.fresh[out.depth] = fresh;
        jo_field_string(&out, "state", "ERROR");
        jo_field_string(&out, "error", scope.message);
    }
    kx_scope_end(&scope);
    jo_end_object(&out);
    return finish(&out);
}
