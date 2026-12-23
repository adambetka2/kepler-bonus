#include "prepare.h"

#include "bspline.h"
#include "npz.h"
#include "parallel.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

enum {
    BIT_NONFINITE = 1,
    BIT_ERROR = 2,
    BIT_QUALITY = 4,
    BIT_FLATTEN = 8,
    BIT_NORMALIZATION = 16,
    BIT_OUTLIER = 32,
    BIT_ARTIFACT = 64,
    BIT_SHARE = 128
};

static const double SHARE_FLOOR = 0.01;

PrepareConfig prepare_config(const Json *config, const char *root) {
    const Json *photometry = json_get(config, "photometry");
    PrepareConfig out = {0};
    const Json *bits = json_get(photometry, "retained_quality_bits");
    for (int64_t i = 0; bits && i < bits->count; i++)
        out.retained_bits += (int64_t)json_at(bits, i)->number;
    out.outlier_sigma = json_number_or(photometry, "retained_outlier_sigma", 0.0);
    const Json *epochs = json_get(photometry, "field_artifact_epochs");
    if (!epochs || epochs->kind != JSON_STRING)
        return out;
    const char *name = strrchr(epochs->text, '/');
    size_t length = 0;
    char *text =
        (char *)read_file(kx_format("%s/%s", root, name ? name + 1 : epochs->text), &length);
    const Json *windows = json_get(json_parse(text, length), "windows_bkjd");
    out.window_start = vec_new(windows->count);
    out.window_end = vec_new(windows->count);
    for (int64_t i = 0; i < windows->count; i++) {
        out.window_start.v[i] = json_at(json_at(windows, i), 0)->number;
        out.window_end.v[i] = json_at(json_at(windows, i), 1)->number;
    }
    return out;
}

void lightcurve_allocate(Lightcurve *lc, int64_t n) {
    lc->n = n;
    lc->time = vec_new(n);
    lc->flux = vec_new(n);
    lc->error = vec_new(n);
    lc->cadence = ivec_new(n);
    lc->quarter = ivec_new(n);
    lc->quality = ivec_new(n);
    lc->flatten_mask = ivec_new(n);
    lc->star_share = vec_fill(n, 1.0);
    for (int q = 0; q < MAX_QUARTERS; q++) {
        lc->normalization[q] = NAN;
        lc->share_by_quarter[q] = NAN;
    }
}

int64_t lightcurve_usable(const Lightcurve *lc) { return mask_count(lc->mask); }

static void permute_vec(Vec *x, const int64_t *order) {
    Vec y = vec_new(x->n);
    for (int64_t i = 0; i < x->n; i++)
        y.v[i] = x->v[order[i]];
    *x = y;
}

static void permute_ivec(IVec *x, const int64_t *order) {
    IVec y = ivec_new(x->n);
    for (int64_t i = 0; i < x->n; i++)
        y.v[i] = x->v[order[i]];
    *x = y;
}

static void sort_by_time(Lightcurve *lc) {
    IVec order = ivec_new(lc->n);
    argsort_stable(lc->time.v, lc->n, order.v);
    permute_vec(&lc->time, order.v);
    permute_vec(&lc->flux, order.v);
    permute_vec(&lc->error, order.v);
    permute_vec(&lc->star_share, order.v);
    permute_ivec(&lc->cadence, order.v);
    permute_ivec(&lc->quarter, order.v);
    permute_ivec(&lc->quality, order.v);
    permute_ivec(&lc->flatten_mask, order.v);
    lc->native_index = order;
}

static bool in_artifact(double time, const PrepareConfig *config) {
    for (int64_t w = 0; w < config->window_start.n; w++)
        if (time >= config->window_start.v[w] && time <= config->window_end.v[w])
            return true;
    return false;
}

static unsigned char exclusion(const Lightcurve *lc, int64_t i, const PrepareConfig *config) {
    unsigned char bits = 0;
    if (!isfinite(lc->time.v[i]) || !isfinite(lc->flux.v[i]) || !isfinite(lc->error.v[i]))
        bits |= BIT_NONFINITE;
    if (lc->error.v[i] <= 0)
        bits |= BIT_ERROR;
    if ((lc->quality.v[i] & ~config->retained_bits) != 0)
        bits |= BIT_QUALITY;
    if ((lc->flatten_mask.v[i] & ~config->retained_bits) != 0)
        bits |= BIT_FLATTEN;
    if (config->window_start.n && in_artifact(lc->time.v[i], config))
        bits |= BIT_ARTIFACT;
    return bits;
}

static double median3(double a, double b, double c) {
    double values[3] = {a, b, c};
    sort_doubles(values, 3);
    return values[1];
}

static double noise_scale(const double *flux, const bool *clean, int64_t n) {
    int64_t clean_count = 0;
    for (int64_t i = 0; i < n; i++)
        clean_count += clean[i];
    bool use_clean = clean_count >= 20;
    Vec diffs = vec_new(n);
    int64_t m = 0;
    double previous = NAN;
    bool have = false;
    for (int64_t i = 0; i < n; i++) {
        if (use_clean && !clean[i])
            continue;
        if (have)
            diffs.v[m++] = flux[i] - previous;
        previous = flux[i];
        have = true;
    }
    diffs.n = m;
    double center = vec_median(diffs);
    for (int64_t i = 0; i < m; i++)
        diffs.v[i] = fabs(diffs.v[i] - center);
    return 1.4826 * vec_median(diffs) / sqrt(2.0);
}

static IVec quarter_members(const Lightcurve *lc, const bool *select, int64_t quarter) {
    IVec members = ivec_new(lc->n);
    int64_t m = 0;
    for (int64_t i = 0; i < lc->n; i++)
        if (lc->quarter.v[i] == quarter && select[i])
            members.v[m++] = i;
    members.n = m;
    return members;
}

static void quarter_outliers(
    const Lightcurve *lc, const bool *kept, int64_t quarter, double sigma, bool *outliers) {
    IVec group = quarter_members(lc, lc->mask.v, quarter);
    int64_t n = group.n;
    if (n < 3)
        return;
    Vec flux = vec_new(n);
    bool *clean = kx_alloc((size_t)n);
    for (int64_t i = 0; i < n; i++) {
        flux.v[i] = lc->flux.v[group.v[i]];
        clean[i] = !kept[group.v[i]];
    }
    double scale = noise_scale(flux.v, clean, n);
    if (!isfinite(scale) || scale <= 0)
        return;
    for (int64_t i = 0; i < n; i++) {
        double left = flux.v[i > 0 ? i - 1 : 0], right = flux.v[i + 1 < n ? i + 1 : n - 1];
        double residual = flux.v[i] - median3(left, flux.v[i], right);
        if (kept[group.v[i]] && fabs(residual) > sigma * scale)
            outliers[group.v[i]] = true;
    }
}

static bool quarter_seen(const bool *seen, int64_t quarter) {
    return quarter >= 0 && quarter < MAX_QUARTERS && seen[quarter];
}

static void present_quarters(const Lightcurve *lc, const bool *select, bool *seen) {
    memset(seen, 0, MAX_QUARTERS);
    for (int64_t i = 0; i < lc->n; i++) {
        kx_require(lc->quarter.v[i] >= 0 && lc->quarter.v[i] < MAX_QUARTERS, "bad quarter %lld",
            (long long)lc->quarter.v[i]);
        if (!select || select[i])
            seen[lc->quarter.v[i]] = true;
    }
}

static void reject_retained_outliers(Lightcurve *lc, const PrepareConfig *config) {
    bool *kept = kx_alloc((size_t)lc->n);
    bool *outliers = kx_zalloc((size_t)lc->n);
    for (int64_t i = 0; i < lc->n; i++)
        kept[i] = lc->mask.v[i] &&
            ((lc->quality.v[i] | lc->flatten_mask.v[i]) & config->retained_bits) != 0;
    bool seen[MAX_QUARTERS];
    present_quarters(lc, kept, seen);
    for (int64_t q = 0; q < MAX_QUARTERS; q++)
        if (quarter_seen(seen, q))
            quarter_outliers(lc, kept, q, config->outlier_sigma, outliers);
    for (int64_t i = 0; i < lc->n; i++) {
        if (!outliers[i])
            continue;
        lc->bits[i] |= BIT_OUTLIER;
        lc->mask.v[i] = false;
    }
}

static void drop_quarter(Lightcurve *lc, int64_t quarter, unsigned char bit) {
    for (int64_t i = 0; i < lc->n; i++) {
        if (lc->quarter.v[i] != quarter)
            continue;
        lc->bits[i] |= bit;
        lc->mask.v[i] = false;
    }
}

static void check_valid_times(const Lightcurve *lc) {
    bool any_finite = false;
    for (int64_t i = 0; i < lc->n; i++)
        any_finite |= isfinite(lc->flux.v[i]) != 0;
    kx_require(any_finite, "No flux: every cadence is non-finite");
    int64_t count = 0;
    double previous = -INFINITY;
    for (int64_t i = 0; i < lc->n; i++) {
        if (!lc->mask.v[i])
            continue;
        kx_require(lc->time.v[i] > previous, "Duplicate valid timestamps");
        previous = lc->time.v[i];
        count++;
    }
    kx_require(count >= 3, "Insufficient valid cadences: %lld pass the masks", (long long)count);
}

static void normalize_quarters(Lightcurve *lc) {
    bool seen[MAX_QUARTERS];
    present_quarters(lc, NULL, seen);
    for (int64_t q = 0; q < MAX_QUARTERS; q++) {
        if (!seen[q])
            continue;
        IVec usable = quarter_members(lc, lc->mask.v, q);
        if (usable.n == 0)
            continue;
        Vec flux = vec_new(usable.n);
        for (int64_t i = 0; i < usable.n; i++)
            flux.v[i] = lc->flux.v[usable.v[i]];
        double scale = vec_median(flux);
        if (!(isfinite(scale) && scale > 0)) {
            drop_quarter(lc, q, BIT_NORMALIZATION);
            continue;
        }
        for (int64_t i = 0; i < lc->n; i++) {
            if (lc->quarter.v[i] != q)
                continue;
            lc->flux.v[i] /= scale;
            lc->error.v[i] /= scale;
        }
        lc->normalization[q] = scale;
    }
    kx_require(lightcurve_usable(lc) >= 3,
        "No quarter can be normalized: every usable median is non-positive");
}

static void flatten_quarter(Lightcurve *lc, int64_t q) {
    IVec usable = quarter_members(lc, lc->mask.v, q);
    Vec time = vec_new(usable.n), flux = vec_new(usable.n);
    for (int64_t i = 0; i < usable.n; i++) {
        time.v[i] = lc->time.v[usable.v[i]];
        flux.v[i] = lc->flux.v[usable.v[i]];
    }
    Vec fit = spline_trend(time, flux, 2.0);
    for (int64_t i = 0; i < fit.n; i++) {
        if (fit.v[i] > 0)
            continue;
        drop_quarter(lc, q, BIT_NORMALIZATION);
        lc->normalization[q] = NAN;
        return;
    }
    for (int64_t i = 0; i < usable.n; i++) {
        int64_t k = usable.v[i];
        lc->flux.v[k] /= fit.v[i];
        lc->error.v[k] /= fit.v[i];
        lc->native_flux.v[k] /= fit.v[i];
        lc->native_error.v[k] /= fit.v[i];
    }
}

typedef struct {
    Lightcurve *lc;
    int64_t quarters[MAX_QUARTERS];
} FlattenJob;

static void flatten_task(void *argument, int64_t index, int worker) {
    (void)worker;
    FlattenJob *job = argument;
    ArenaMark mark = kx_mark();
    flatten_quarter(job->lc, job->quarters[index]);
    kx_release(mark);
}

static void flatten_like_kbonus(Lightcurve *lc) {
    bool seen[MAX_QUARTERS];
    present_quarters(lc, lc->mask.v, seen);
    FlattenJob job = {lc, {0}};
    int64_t count = 0;
    for (int64_t q = 0; q < MAX_QUARTERS; q++)
        if (seen[q])
            job.quarters[count++] = q;
    if (count > 0)
        parallel_run((int)(count > 1 ? count - 1 : 0), count, flatten_task, &job);
    kx_require(lightcurve_usable(lc) >= 3, "No quarter can be flattened: every trend reaches zero");
}

static void decrowd_quarter(Lightcurve *lc, int64_t q) {
    IVec usable = quarter_members(lc, lc->mask.v, q);
    double share = lc->star_share.v[usable.v[0]];
    if (!(share >= SHARE_FLOOR)) {
        drop_quarter(lc, q, BIT_SHARE);
        lc->normalization[q] = NAN;
        return;
    }
    if (share >= 1)
        return;
    double level = lc->normalization[q];
    for (int64_t i = 0; i < usable.n; i++) {
        int64_t k = usable.v[i];
        lc->flux.v[k] = 1 + (lc->flux.v[k] - 1) / share;
        lc->error.v[k] /= share;
        lc->native_flux.v[k] = level * lc->flux.v[k];
        lc->native_error.v[k] = level * lc->error.v[k];
    }
}

static void decrowd(Lightcurve *lc) {
    bool seen[MAX_QUARTERS];
    present_quarters(lc, lc->mask.v, seen);
    for (int64_t q = 0; q < MAX_QUARTERS; q++)
        if (seen[q])
            decrowd_quarter(lc, q);
    kx_require(lightcurve_usable(lc) >= 3, "No quarter holds enough of the star's light");
    present_quarters(lc, lc->mask.v, seen);
    for (int64_t q = 0; q < MAX_QUARTERS; q++) {
        if (!seen[q])
            continue;
        IVec members = quarter_members(lc, lc->mask.v, q);
        lc->share_by_quarter[q] = lc->star_share.v[members.v[0]];
    }
}

void prepare_lightcurve(Lightcurve *lc, const PrepareConfig *config) {
    kx_require(lc->n > 0, "Empty or inconsistent native arrays");
    sort_by_time(lc);
    lc->bits = kx_alloc((size_t)lc->n);
    lc->mask = mask_new(lc->n, false);
    for (int64_t i = 0; i < lc->n; i++) {
        lc->bits[i] = exclusion(lc, i, config);
        lc->mask.v[i] = lc->bits[i] == 0;
    }
    if (config->retained_bits && config->outlier_sigma > 0)
        reject_retained_outliers(lc, config);
    check_valid_times(lc);
    lc->native_flux = vec_copy(lc->flux);
    lc->native_error = vec_copy(lc->error);
    normalize_quarters(lc);
    if (lc->view == VIEW_SAP_FLAT) {
        flatten_like_kbonus(lc);
        decrowd(lc);
    }
}
