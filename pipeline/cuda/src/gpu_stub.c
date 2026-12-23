#include "gpu.h"

bool gpu_install(void) { return false; }

bool gpu_available(void) { return false; }

int gpu_select_device(void) { return -1; }

int gpu_hist_ints(void) { return SCREEN_HIST_INTS; }

const char *gpu_name(void) { return "none"; }

bool gpu_screen(const ScreenJob *job, ScreenTop *partials) {
    (void)job;
    (void)partials;
    return false;
}

bool gpu_template_spectra(const GpuFftTables *tables, uint64_t tpl_id, int64_t levels, int64_t n,
    const double *transform, double *re, double *im, double *sq_re, double *sq_im) {
    (void)tables;
    (void)tpl_id;
    (void)levels;
    (void)n;
    (void)transform;
    (void)re;
    (void)im;
    (void)sq_re;
    (void)sq_im;
    return false;
}

bool gpu_whiten_segment(const GpuWhitenJob *job, double *num_out, double *den_out) {
    (void)job;
    (void)num_out;
    (void)den_out;
    return false;
}

bool gpu_chi2_channels(const GpuChi2Job *job, double *num_out, double *den_out) {
    (void)job;
    (void)num_out;
    (void)den_out;
    return false;
}
